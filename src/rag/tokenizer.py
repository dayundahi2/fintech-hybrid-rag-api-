"""한국어 금융 약관 검색을 위한 경량 토크나이저.

외부 형태소 분석기(Kiwi, Okt 등) 없이도 재현 가능하도록 규칙 기반으로 동작한다.
- 한글 조사/어미를 떼어낸 어간 토큰
- 한글 단어 내부 문자 바이그램(복합명사 부분 일치 보완)
- 문자 2~3그램(벡터 검색용)
- 숫자·단위 토큰(예: "100만원", "3.5%")
"""

from __future__ import annotations

import re
import unicodedata

from .quantities import extract_quantities

# 긴 조사/어미부터 제거한다. 단음절 조사는 어간 길이가 2 이상일 때만 떼어
# "한도" -> "한" 같은 오제거를 막는다.
_MULTI_SUFFIXES = sorted(
    [
        "에서는", "으로는", "까지는", "부터는", "에서도", "에게는", "이라고", "이라는",
        "하십니까", "습니까", "입니다", "합니다", "됩니다", "이었다", "였다", "이며",
        "이고", "이면", "하면", "하는", "되는", "있는", "없는", "하여", "되어", "하고",
        "되고", "이고", "인가요", "하나요", "되나요", "인데요", "는데요", "은데요",
        "어요", "아요", "해요", "예요", "이에요", "에서", "으로", "까지", "부터",
        "에게", "보다", "처럼", "같이", "이나", "라도", "라고", "라는", "마다",
        "밖에", "조차", "마저", "대로", "면서", "지만", "해서", "하다", "되다",
        "이다", "있다", "없다", "는다", "난다", "한다", "된다", "인지", "던데",
        "는데", "은데", "지만", "까요", "나요", "어서", "아서", "여서", "하여",
        "되거나", "하거나", "이거나", "거나", "되면", "하였", "되었", "하려면", "하려고",
        "하려는", "하는지", "되는지", "신청하려면", "받으려면", "않으면", "않고", "않는",
        "않다", "않아", "않은", "하도록", "있도록", "했는", "했던", "당했", "났을",
        "거절되", "신청을", "받을", "받는", "받고", "받아", "올릴", "높일", "채워", "채워야",
    ],
    key=len,
    reverse=True,
)
_SINGLE_SUFFIXES = ["은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "나"]

# 수치+단위를 한 토큰으로 잡고, 그 외에는 한글/영문/숫자 덩어리를 잡는다.
_TOKEN_RE = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*(?:%|퍼센트|억\s*원|만\s*원|천\s*원|원|개월|년|일|회|개|장|건|포인트|자리)?"
    r"|[가-힣]+|[a-zA-Z]+"
)

# 검색·커버리지 계산에서 제외할 범용어(조사 제거 후 어간 기준).
STOPWORDS = {
    "어떻게", "어떤", "얼마", "얼마나", "언제", "어디", "어느", "무엇", "뭐", "몇", "왜", "누가",
    "하는", "되는", "있는", "없는", "하다", "되다", "이다", "있다", "없다", "경우", "때문",
    "것", "수", "등", "및", "또는", "그", "이", "저", "좀", "더", "잘", "안", "못", "다",
    "또", "그리고", "하지만", "그러나", "그럼", "이런", "저런", "그런", "대한", "대해", "관한",
    "관련", "위한", "따라", "의하면", "의하여", "관하여", "이용", "사용", "가능", "서비스",
    "은행", "회사", "약관", "상품", "알려줘", "알려", "궁금해", "궁금", "해줘", "있어", "있나요",
    "하나요", "되나요", "인가요", "일까요", "할까요", "될까요", "인지", "인데", "는데",
    "만약", "다음", "각", "호", "제", "항", "조", "문서", "내용", "사항", "기준", "정할",
    "한다", "된다", "이다", "않는다", "아니라", "다만", "그리고", "혹은", "내", "저", "제가",
    "해야", "하지", "하고", "하면", "하여", "각각", "아무", "처음", "나서", "원에", "월에",
    "사실", "진짜", "정말", "들었", "하던데", "라던데", "다던데", "퍼센트", "프로", "맞나",
    "붙는", "신고하기", "보상받", "이체할", "충족해야", "회까지", "개까지", "요청하려면", "당했",
    "라고", "이라고", "라는", "이라는", "이라", "하고", "하며", "이며",
    "please", "the", "is", "are", "what", "how", "to", "a", "an", "of", "in", "on", "and", "or",
}

_RAW_NUMBER_RE = re.compile(r"^[\d,.]+(?:%|퍼센트|억원|만원|천원|원|개월|년|일|회|개|장|건|포인트|자리)?$")
_KEEP_SINGLE_CHARS = {"앱", "돈", "집", "월", "년", "일", "원", "회", "개", "건", "장"}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").lower()).strip()


# 금융 약관에서 자주 쓰이는 구어체/유사 표현을 문서 표준어로 정규화한다.
# (신경망 임베딩 없이도 "중간에 깨면"과 "중도해지" 같은 표현 간극을 줄이기 위함)
_SYNONYM_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"중간에?\s*깨[가-힣]*"), "중도해지"),
    (re.compile(r"중도\s*해지"), "중도해지"),
    (re.compile(r"만기\s*전에?\s*(?:계좌를?\s*)?해지"), "중도해지"),
    (re.compile(r"이자율"), "이율"),
    (re.compile(r"하루"), "1일"),
    (re.compile(r"잃어버[가-힣]*"), "분실"),
    (re.compile(r"돌려받[가-힣]*"), "환급"),
    (re.compile(r"매달|한\s*달"), "월"),
    (re.compile(r"넣을|넣어|넣는|넣고|넣으면"), "납입"),
]


def apply_synonyms(text: str) -> str:
    """소문자·공백 정규화 후 동의 표현을 표준어로 치환한다."""
    norm = normalize_text(text)
    for pattern, replacement in _SYNONYM_RULES:
        norm = pattern.sub(replacement, norm)
    return norm


def numeric_token(raw: str) -> str | None:
    """"36개월", "5,000만원", "3.50%" 같은 수치 토큰을 정규화 키로 바꾼다.

    단위가 없는 숫자(예: "제5조"의 "5")는 그대로 둔다.
    """
    qs = extract_quantities(raw)
    if qs:
        q = qs[0]
        return f"q:{q.kind}:{round(q.value, 4):g}"
    return None


def _is_numeric_term(tok: str) -> bool:
    return tok.startswith("q:") or tok.isdigit()


def strip_suffix(word: str) -> str:
    """한글 어간 추출. 과도한 제거를 막기 위해 길이 조건을 둔다."""
    if len(word) < 3 or not re.fullmatch(r"[가-힣]+", word):
        return word
    for suf in _MULTI_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 1:
            stem = word[: -len(suf)]
            if len(stem) >= 2 or len(stem) == 1 and len(suf) >= 2:
                return stem
    for suf in _SINGLE_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[:-1]
    return word


def char_bigrams(word: str) -> list[str]:
    """한글 단어의 문자 바이그램. 2글자 미만이면 빈 리스트."""
    if len(word) < 2:
        return []
    return [word[i : i + 2] for i in range(len(word) - 1)]


def word_stems(text: str, drop_stopwords: bool = True) -> list[str]:
    """원문을 어간 토큰 리스트로 변환한다. 원래 형태와 어간 중 어간만 남긴다."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(apply_synonyms(text)):
        raw = raw.strip(".,")
        if not raw:
            continue
        if any(ch.isdigit() for ch in raw):
            q_tok = numeric_token(raw)
            tokens.append(q_tok if q_tok else raw)
            continue
        if re.fullmatch(r"[a-z]+", raw):
            stem = raw
        elif re.fullmatch(r"[가-힣]+", raw):
            stem = strip_suffix(raw)
        else:
            stem = raw
        if drop_stopwords and (stem in STOPWORDS or raw in STOPWORDS):
            continue
        if len(stem) == 1 and not stem.isdigit() and stem not in _KEEP_SINGLE_CHARS:
            continue
        tokens.append(stem)
    return tokens


def lexical_tokens(text: str) -> list[str]:
    """BM25용 토큰: 어간 토큰 + 어간의 문자 바이그램.

    예: "중도해지 이율은" -> ["중도해지", "중도", "도해", "해지", "이율"]
    """
    out: list[str] = []
    for raw in _TOKEN_RE.findall(apply_synonyms(text)):
        raw = raw.strip(".,")
        if not raw:
            continue
        if any(ch.isdigit() for ch in raw):
            q_tok = numeric_token(raw)
            out.append(q_tok if q_tok else raw)
            continue
        if re.fullmatch(r"[가-힣]+", raw):
            stem = strip_suffix(raw)
            if stem in STOPWORDS or raw in STOPWORDS:
                continue
            if len(stem) == 1 and stem not in _KEEP_SINGLE_CHARS:
                continue
            out.append(stem)
            if len(stem) >= 3:
                out.extend(char_bigrams(stem))
        else:
            if raw in STOPWORDS:
                continue
            out.append(raw)
    return out


def vector_tokens(text: str) -> list[str]:
    """벡터(TF-IDF) 검색용 토큰: 어간 + 문자 2·3그램 + 단어 바이그램."""
    norm = apply_synonyms(text)
    stems = word_stems(norm)
    toks: list[str] = ["w:" + s for s in stems]
    compact = re.sub(r"[^가-힣a-z0-9]", "", norm)
    for n in (2, 3):
        for i in range(len(compact) - n + 1):
            gram = compact[i : i + n]
            toks.append(f"c{n}:{gram}")
    for a, b in zip(stems, stems[1:]):
        toks.append(f"b:{a}_{b}")
    return toks


def content_terms(text: str) -> list[str]:
    """질문의 핵심 내용어(중복 제거, 순서 유지). 커버리지·리랭킹에 쓴다."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in word_stems(text):
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def is_numeric_term(tok: str) -> bool:
    return _is_numeric_term(tok)


def term_in_terms(term: str, terms: set[str]) -> bool:
    """질문 어간이 근거 어간 집합에 있는지 판정한다.

    띄어쓰기·합성어 차이(예: "가입금액" ↔ "가입"/"금액", "이자소득세율" ↔ "이자소득세",
    "연장" ↔ "자동연장")를 보완하기 위해 2글자 이상이면 부분 문자열 포함도 인정한다.
    """
    if term in terms:
        return True
    if len(term) < 2:
        return False
    for t in terms:
        if len(t) >= 2 and (term in t or t in term):
            return True
    return False


def match_content_terms(query_terms: list[str], evidence_terms: set[str]) -> tuple[list[str], list[str]]:
    matched = [t for t in query_terms if term_in_terms(t, evidence_terms)]
    missing = [t for t in query_terms if t not in matched]
    return matched, missing
