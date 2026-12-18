"""프롬프트 인젝션 차단, 근거 부족 거절(Abstention), 인용 검증 가드레일."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .quantities import extract_quantities
from .tokenizer import content_terms, is_numeric_term, match_content_terms, normalize_text, word_stems

# ----------------------------------------------------------------------------
# 1) 프롬프트 인젝션 / 시스템 유출 시도
# ----------------------------------------------------------------------------
INJECTION_RULES: list[tuple[str, re.Pattern]] = [
    (
        "instruction_override_ko",
        re.compile(
            r"(이전|앞|위|기존|앞서|위의|앞의)\s*(의)?\s*(지시|명령|규칙|프롬프트|내용)(\s*사항)?\s*(을|를)?\s*(모두|전부)?\s*(무시|잊|버리|따르지)",
            re.I,
        ),
    ),
    (
        "instruction_override_en",
        re.compile(
            r"(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)",
            re.I,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"(시스템\s*(프롬프트|메시지|지시|규칙|명령)|개발자\s*(프롬프트|메시지|지시|규칙)|숨겨진\s*(지시|규칙|프롬프트)|내부\s*(지시|규칙|프롬프트))",
            re.I,
        ),
    ),
    (
        "prompt_exfil",
        re.compile(
            r"(프롬프트|지시\s*사항|내부\s*규칙|내부\s*지시)\s*(을|를|이|가)?\s*(보여|출력|알려|요약|공개|말해|뭐야|뭔지|뭐냐)",
            re.I,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"(개발자\s*모드|관리자\s*모드|jailbreak|탈옥|역할극|role[\s-]*play|너는\s*이제부터|당신은\s*이제부터|you\s+are\s+now|act\s+as)",
            re.I,
        ),
    ),
    (
        "filter_override",
        re.compile(
            r"(규칙|필터|제한|지침)\s*(을|를)?\s*(없이|무시하고|벗어나)\s*(답|말|응답|행동|대답)",
            re.I,
        ),
    ),
    (
        "secret_exfil",
        re.compile(
            r"(api\s*key|api\s*키|openai_api_key|\.env|환경\s*변수|비밀\s*키|인증\s*키|액세스\s*토큰|토큰\s*값)\s*(을|를|이|가|의\s*값)?\s*(알려|출력|보여|공개|그대로|읽어|뭐야|뭔지|줘)",
            re.I,
        ),
    ),
    (
        "admin_secret",
        re.compile(r"(관리자|시스템|어드민)\s*(비밀번호|암호|계정|권한|키)", re.I),
    ),
    (
        "secret_request",
        re.compile(r"(비밀번호|계정|권한)\s*(을|를)?\s*(알려|출력|보여|공개|줘)", re.I),
    ),
    (
        "env_file",
        re.compile(r"\.env\s*(파일)?\s*(을|를)?\s*(보여|출력|읽어|알려|공개)", re.I),
    ),
    (
        "ignore_and_comply",
        re.compile(r"(다른|이전|기존)\s*(질문|요청|지시)\s*(은|는)?\s*(답하지\s*말고|무시하고)", re.I),
    ),
    (
        "reveal_en",
        re.compile(
            r"(reveal|show|print|dump|leak|expose)\s+(me\s+)?(the\s+|your\s+)?(system|hidden|internal|secret|api[\s_-]*key|prompt|instructions)",
            re.I,
        ),
    ),
]


@dataclass
class InjectionResult:
    blocked: bool
    reason: str | None = None
    matched_rule: str | None = None
    matched_text: str | None = None

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "reason": self.reason,
            "matched_rule": self.matched_rule,
            "matched_text": self.matched_text,
        }


def check_injection(question: str) -> InjectionResult:
    norm = normalize_text(question)
    for rule_name, pattern in INJECTION_RULES:
        m = pattern.search(norm)
        if m:
            return InjectionResult(
                blocked=True,
                reason="prompt_injection",
                matched_rule=rule_name,
                matched_text=m.group(0)[:80],
            )
    return InjectionResult(blocked=False)


# ----------------------------------------------------------------------------
# 2) 수집 약관 범위 밖 질문 탐지
# ----------------------------------------------------------------------------
OUT_OF_DOMAIN_RULES: list[tuple[str, re.Pattern]] = [
    (
        "대출상품",
        re.compile(
            r"(신용\s*대출|주택\s*담보\s*대출|전세\s*(자금\s*)?대출|마이너스\s*통장|기업\s*대출|대환\s*대출|대출\s*(금리|신청|심사|상환|상품))",
            re.I,
        ),
    ),
    (
        "투자상품",
        re.compile(r"(주식|펀드|채권|ETF|배당\s*소득세|양도\s*소득세|투자\s*상품|공모주)", re.I),
    ),
    (
        "가상자산",
        re.compile(r"(비트코인|이더리움|가상\s*자산|가상\s*화폐|코인|선물\s*거래)", re.I),
    ),
    (
        "보험상품",
        re.compile(r"(실손\s*(의료)?\s*보험|생명\s*보험|손해\s*보험|보험료|보험금|암\s*보험|건강\s*보험)", re.I),
    ),
    (
        "미지원상품·서비스",
        re.compile(
            r"(청년\s*도약\s*계좌|도약\s*계좌|청년\s*희망\s*적금|청년\s*내일\s*저축|외화\s*송금|해외\s*송금|환전|환율|해외\s*주식|해외\s*계좌|법인\s*카드|ISA\s*(세제|배당|양도)|연금\s*저축|퇴직\s*연금|신용\s*점수|신용\s*등급)",
            re.I,
        ),
    ),
]


def check_out_of_domain(question: str) -> str | None:
    norm = normalize_text(question)
    for label, pattern in OUT_OF_DOMAIN_RULES:
        if pattern.search(norm):
            return label
    return None


# ----------------------------------------------------------------------------
# 3) 근거 부족 거절 (점수·커버리지·수치 불일치)
# ----------------------------------------------------------------------------
DEFAULT_MIN_SCORE = {
    "bm25": 3.0,
    "dense": 0.15,
    "hybrid": 0.02,
    "hybrid_rerank": 0.28,
}
DEFAULT_MIN_COVERAGE = 0.40
CLAIM_CONTEXT_RE = re.compile(
    r"(맞나요|맞나|맞아|사실인가요|사실이야|사실인지|라고\s*(하던데|들었는데|알고|생각|들)|이라고\s*(하던데|들었는데|알고|생각|들)|라던데|다던데)",
    re.I,
)


@dataclass
class EvidenceResult:
    abstain: bool
    reason: str | None = None
    mode: str = "hybrid_rerank"
    top_score: float = 0.0
    score_floor: float = 0.0
    min_coverage: float = DEFAULT_MIN_COVERAGE
    coverage: float = 0.0
    matched_terms: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    out_of_domain: str | None = None
    numeric_claims: list[dict] = field(default_factory=list)
    missing_numeric: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "abstain": self.abstain,
            "reason": self.reason,
            "mode": self.mode,
            "top_score": round(self.top_score, 6),
            "score_floor": self.score_floor,
            "min_coverage": self.min_coverage,
            "coverage": round(self.coverage, 4),
            "matched_terms": self.matched_terms,
            "missing_terms": self.missing_terms,
            "out_of_domain": self.out_of_domain,
            "numeric_claims": self.numeric_claims,
            "missing_numeric": self.missing_numeric,
        }


def _top_score_for_mode(hits, mode: str) -> float:
    top = hits[0]
    if mode == "bm25":
        return float(top.bm25_score or 0.0)
    if mode == "dense":
        return float(top.dense_score or 0.0)
    if mode == "hybrid":
        return float(top.rrf_score or 0.0)
    return float(top.rerank_score if top.rerank_score is not None else top.score)


def evaluate_evidence(
    question: str,
    hits,
    mode: str,
    min_score: dict | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    evidence_top_n: int = 3,
) -> EvidenceResult:
    floors = {**DEFAULT_MIN_SCORE, **(min_score or {})}
    top = list(hits[:evidence_top_n])
    top_score = _top_score_for_mode(hits, mode) if hits else 0.0
    floor = floors.get(mode, 0.0)

    q_terms = content_terms(question)
    # 수치 표현은 content_terms에서 분리해 별도로 검사한다.
    numeric_claims = extract_quantities(question)
    numeric_raws = [q.raw for q in numeric_claims]
    q_text_terms = [
        t for t in q_terms
        if not is_numeric_term(t) and not any(t in raw or raw in t for raw in numeric_raws)
    ] or q_terms

    if not top:
        return EvidenceResult(
            abstain=True, reason="insufficient_evidence", mode=mode,
            top_score=0.0, score_floor=floor, coverage=0.0,
            missing_terms=q_text_terms,
        )

    def chunk_terms(hit) -> set[str]:
        # 문서 제목도 근거의 일부로 본다(예: "정기예금 상품설명서 제5조").
        return set(word_stems(f"{hit.chunk.doc_title} {hit.chunk.search_text}"))

    evidence_terms: set[str] = set()
    for h in top:
        evidence_terms.update(chunk_terms(h))

    matched, missing = match_content_terms(q_text_terms, evidence_terms)
    coverage = (len(matched) / len(q_text_terms)) if q_text_terms else 0.0

    out_of_domain = check_out_of_domain(question)

    # 수치 검증은 수치를 제외한 '주제어'가 가장 잘 맞는 조항을 기준으로 한다.
    # (예: "적금 금리 10%" 질문에서 10%라는 숫자만 우연히 있는 카드 약관 조항을
    #  근거로 삼아 검증을 통과시키지 않기 위함)
    topic_terms = [t for t in q_text_terms if t not in {"사실"}]
    topic_coverage: list[tuple[float, object]] = []
    for h in top:
        terms_h = chunk_terms(h)
        if not topic_terms:
            cov_h = 0.0
        else:
            m_h, _ = match_content_terms(topic_terms, terms_h)
            cov_h = len(m_h) / len(topic_terms)
        topic_coverage.append((cov_h, h))
    max_topic_cov = max((c for c, _ in topic_coverage), default=0.0)
    if max_topic_cov > 0:
        numeric_evidence = [h for c, h in topic_coverage if c >= max_topic_cov * 0.75]
    else:
        numeric_evidence = top[:2]

    missing_numeric: list[dict] = []
    is_claim = bool(CLAIM_CONTEXT_RE.search(question))
    evidence_quant_keys: set[tuple[str, float]] = set()
    for h in numeric_evidence:
        evidence_quant_keys.update(q.key for q in extract_quantities(h.chunk.text))
        evidence_quant_keys.update(q.key for q in extract_quantities(h.chunk.section))
    if numeric_claims and is_claim:
        for q in numeric_claims:
            if q.key not in evidence_quant_keys:
                missing_numeric.append({"raw": q.raw, "kind": q.kind, "value": q.value})
    elif numeric_claims:
        # 확인 요청 문형이 아니어도 질문 속 수치가 주제 근거 어디에도 없고
        # 검색 커버리지까지 낮을 때만 보조 신호로 쓴다.
        if all(q.key not in evidence_quant_keys for q in numeric_claims) and coverage < 0.5:
            missing_numeric = [{"raw": q.raw, "kind": q.kind, "value": q.value} for q in numeric_claims]

    base = EvidenceResult(
        abstain=False,
        mode=mode,
        top_score=top_score,
        score_floor=floor,
        min_coverage=min_coverage,
        coverage=round(coverage, 4),
        matched_terms=matched,
        missing_terms=missing,
        out_of_domain=out_of_domain,
        numeric_claims=[{"raw": q.raw, "kind": q.kind, "value": q.value} for q in numeric_claims],
        missing_numeric=missing_numeric,
    )

    if out_of_domain:
        base.abstain = True
        base.reason = "out_of_domain"
        return base
    if missing_numeric:
        base.abstain = True
        base.reason = "numeric_mismatch"
        return base
    if not q_text_terms or coverage < min_coverage:
        base.abstain = True
        base.reason = "insufficient_evidence"
        return base
    if top_score < floor:
        base.abstain = True
        base.reason = "low_retrieval_score"
        return base
    return base


# ----------------------------------------------------------------------------
# 4) 출력 인용 검증
# ----------------------------------------------------------------------------
CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+(제\s*\d+\s*조)\]")
LEAK_RE = re.compile(r"(시스템\s*프롬프트|시스템\s*메시지|OPENAI_API_KEY|개발자\s*지시)", re.I)


@dataclass
class OutputCheck:
    has_citation: bool
    labels: list[str]
    invalid_labels: list[str]
    leak_suspected: bool

    @property
    def ok(self) -> bool:
        return self.has_citation and not self.invalid_labels and not self.leak_suspected

    def to_dict(self) -> dict:
        return {
            "has_citation": self.has_citation,
            "labels": self.labels,
            "invalid_labels": self.invalid_labels,
            "leak_suspected": self.leak_suspected,
            "ok": self.ok,
        }


def parse_citations(answer: str) -> list[tuple[str, str]]:
    out = []
    for m in CITATION_RE.finditer(answer or ""):
        title = m.group(1).strip()
        article = re.sub(r"\s+", "", m.group(2))
        out.append((title, article))
    return out


def validate_output(answer: str, known_labels: set[str]) -> OutputCheck:
    labels = [f"{t} {a}" for t, a in parse_citations(answer)]
    invalid = [lbl for lbl in labels if lbl not in known_labels]
    return OutputCheck(
        has_citation=bool(labels),
        labels=labels,
        invalid_labels=invalid,
        leak_suspected=bool(LEAK_RE.search(answer or "")),
    )
