"""조항·핵심수치·구문 매칭 기반 결정론적 리랭커.

RRF 상위 후보를 받아 다음 특징을 계산하고 가중합으로 재정렬한다.
- rrf_prior: RRF 점수(max 대비 정규화) — 검색 순위 신호
- lexical_coverage: 질문 내용어가 해당 청크에 포함된 비율
- title_match: 질문 내용어가 문서 제목·조항 제목에 포함된 비율
- phrase_match: 질문의 인접 내용어 결합어가 청크 본문에 나타난 비율
- numeric_match: 질문의 수치(%, 원, 개월 등)가 청크에 같은 단위로 존재하는 비율
- article_match: 질문이 "제N조"를 지정한 경우 해당 조항 여부
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .quantities import extract_quantities
from .tokenizer import content_terms, is_numeric_term, match_content_terms, normalize_text, word_stems

_ARTICLE_REF_RE = re.compile(r"제\s*(\d+)\s*조")


def extract_article_refs(text: str) -> list[str]:
    return [f"제{int(m.group(1))}조" for m in _ARTICLE_REF_RE.finditer(text or "")]


# 가중치는 소규모 그리드 탐색으로 정한 고정값이다(조항 제목은 짧아 변별력이
# 낮으므로 낮게, RRF 순위와 질문 내용어 커버리지에 상대적으로 큰 비중을 둔다).
DEFAULT_WEIGHTS = {
    "rrf_prior": 0.55,
    "lexical_coverage": 0.25,
    "title_match": 0.05,
    "phrase_match": 0.05,
    "numeric_match": 0.12,
    "article_match": 0.35,
}


@dataclass
class RerankOutput:
    score: float
    features: dict = field(default_factory=dict)


class Reranker:
    def __init__(self, weights: dict | None = None):
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self._compact_cache: dict[str, str] = {}
        self._term_cache: dict[str, set[str]] = {}

    def _chunk_terms(self, chunk) -> set[str]:
        key = chunk.chunk_id
        if key not in self._term_cache:
            # 문서 제목까지 포함해 "자유적금", "정기예금" 같은 상품명 주제어를 매칭한다.
            self._term_cache[key] = set(word_stems(f"{chunk.doc_title} {chunk.search_text}"))
        return self._term_cache[key]

    def _compact(self, chunk) -> str:
        key = chunk.chunk_id
        if key not in self._compact_cache:
            self._compact_cache[key] = re.sub(r"[^가-힣a-z0-9]", "", normalize_text(chunk.search_text))
        return self._compact_cache[key]

    def score(self, query: str, chunk, rrf_score: float, max_rrf: float) -> RerankOutput:
        # 수치 토큰(q:...)은 numeric_match 특징에서 따로 반영하므로 주제어 커버리지에서는 제외한다.
        q_terms = [t for t in content_terms(query) if not is_numeric_term(t)]
        n_q = len(q_terms) or 1
        chunk_terms = self._chunk_terms(chunk)

        m_cov, _ = match_content_terms(q_terms, chunk_terms)
        coverage = len(m_cov) / n_q if q_terms else 0.0

        # title_match는 문서 제목이 아니라 조항 제목(section) 기준으로 계산한다.
        title_terms = set(word_stems(chunk.section))
        m_title, _ = match_content_terms(q_terms, title_terms)
        title_match = len(m_title) / n_q if q_terms else 0.0

        compact = self._compact(chunk)
        pairs = [a + b for a, b in zip(q_terms, q_terms[1:])]
        phrase_match = (sum(1 for p in pairs if p in compact) / len(pairs)) if pairs else 0.0

        q_quants = extract_quantities(query)
        if q_quants:
            chunk_quants = {q.key for q in extract_quantities(chunk.text)}
            numeric_match = sum(1 for q in q_quants if q.key in chunk_quants) / len(q_quants)
        else:
            numeric_match = 0.0
        # 수치가 맞는 것만으로 주제와 무관한 조항을 끌어올리지 않도록,
        # 주제어 커버리지가 낮으면 수치 가중치를 비례해서 줄인다.
        numeric_effective = numeric_match * min(1.0, coverage / 0.25) if q_quants else 0.0

        refs = extract_article_refs(query)
        article_match = 1.0 if refs and chunk.article_no in refs else 0.0

        rrf_prior = (rrf_score / max_rrf) if max_rrf > 0 else 0.0

        features = {
            "rrf_prior": round(rrf_prior, 4),
            "lexical_coverage": round(coverage, 4),
            "title_match": round(title_match, 4),
            "phrase_match": round(phrase_match, 4),
            "numeric_match": round(numeric_match, 4),
            "numeric_match_effective": round(numeric_effective, 4),
            "article_match": round(article_match, 4),
            "has_numeric_query": bool(q_quants),
            "has_article_ref": bool(refs),
        }
        w = self.weights
        total = (
            w["rrf_prior"] * rrf_prior
            + w["lexical_coverage"] * coverage
            + w["title_match"] * title_match
            + w["phrase_match"] * phrase_match
            + w["numeric_match"] * numeric_effective
            + w["article_match"] * article_match
        )
        return RerankOutput(score=round(total, 6), features=features)
