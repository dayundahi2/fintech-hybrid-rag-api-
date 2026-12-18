from __future__ import annotations

from src.rag.chunker import Chunk
from src.rag.reranker import Reranker, extract_article_refs


def make_chunk(
    chunk_id: str,
    text: str,
    article_no: str = "제3조",
    section: str = "금리",
    doc_title: str = "정기예금 상품설명서",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_x",
        doc_title=doc_title,
        article_no=article_no,
        section=section,
        category="예금상품",
        effective_date="2026-10-01",
        publisher="테스트은행",
        text=text,
    )


def test_extract_article_refs():
    assert extract_article_refs("제5조와 제12조를 비교해줘") == ["제5조", "제12조"]
    assert extract_article_refs("조항 번호 없음") == []


def test_reranker_prefers_higher_coverage_and_numeric_match():
    rr = Reranker()
    q = "정기예금 36개월 최고 금리는 몇 퍼센트인가요?"
    good = make_chunk("good", "36개월 가입 시 최고 금리는 연 3.50%이다.", "제3조", "가입 기간별 기본금리 및 우대금리")
    bad = make_chunk(
        "bad", "계좌의 명의는 변경할 수 없다.", "제10조", "계좌의 이전 및 명의 변경",
        doc_title="체크카드 및 신용카드 이용약관",
    )
    out_good = rr.score(q, good, rrf_score=0.03, max_rrf=0.03)
    out_bad = rr.score(q, bad, rrf_score=0.02, max_rrf=0.03)
    assert out_good.score > out_bad.score
    assert out_good.features["numeric_match"] == 1.0
    assert out_bad.features["lexical_coverage"] == 0.0


def test_numeric_bonus_is_gated_by_topic_coverage():
    rr = Reranker()
    q = "적금 금리가 연 10%라고 하던데 사실인가요?"
    unrelated_with_number = make_chunk(
        "u", "리볼빙을 이용하는 경우 월 결제금액은 이용대금의 10% 이상이다.", "제12조", "할부 및 리볼빙",
        doc_title="체크카드 및 신용카드 이용약관",
    )
    related_without_number = make_chunk(
        "r2", "적금 기본금리는 계약 기간별로 정해진다. 금리는 가입 시점에 확정된다.", "제3조", "기본금리 및 우대금리"
    )
    out_u = rr.score(q, unrelated_with_number, rrf_score=0.03, max_rrf=0.03)
    out_r = rr.score(q, related_without_number, rrf_score=0.03, max_rrf=0.03)
    # 숫자가 있어도 주제어가 전혀 겹치지 않으면 가점이 거의 없어야 한다.
    assert out_u.features["numeric_match"] == 1.0
    assert out_u.features["numeric_match_effective"] == 0.0
    assert out_r.score > out_u.score


def test_article_ref_match_adds_bonus():
    rr = Reranker()
    q = "전자금융거래 이용약관 제8조 내용이 뭐야?"
    target = make_chunk("t", "사고신고와 책임에 관한 내용", "제8조", "사고신고와 책임")
    other = make_chunk("o", "사고신고와 책임에 관한 내용", "제9조", "접근매체의 관리")
    out_t = rr.score(q, target, rrf_score=0.03, max_rrf=0.03)
    out_o = rr.score(q, other, rrf_score=0.03, max_rrf=0.03)
    assert out_t.features["article_match"] == 1.0
    assert out_o.features["article_match"] == 0.0
    assert out_t.score > out_o.score
