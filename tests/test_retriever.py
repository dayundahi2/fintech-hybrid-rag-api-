from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.chunker import load_corpus
from src.rag.retriever import VALID_MODES, HybridRetriever


@pytest.fixture(scope="module")
def retriever(corpus_dir: Path) -> HybridRetriever:
    return HybridRetriever(load_corpus(corpus_dir))


def labels(hits):
    return [h.chunk.citation_label for h in hits]


def test_retrieval_stats_and_vocab(retriever: HybridRetriever):
    stats = retriever.stats
    assert stats["chunk_count"] == 93
    assert stats["bm25_vocab_size"] > 500
    assert stats["vector_vocab_size"] > 5000
    assert stats["rrf_k"] == 60
    assert stats["rerank_weights"]["rrf_prior"] > 0


def test_bm25_finds_exact_article(retriever: HybridRetriever):
    hits = retriever.search("정기예금 중도해지 이율", top_k=5, mode="bm25")
    assert hits[0].chunk.doc_id == "doc_03"
    assert hits[0].chunk.article_no == "제5조"
    assert hits[0].score > 0


def test_dense_finds_article_with_paraphrase(retriever: HybridRetriever):
    hits = retriever.search("정기예금을 중간에 깨면 이자율이 어떻게 되나요?", top_k=5, mode="dense")
    assert hits[0].chunk.doc_id == "doc_03"
    assert hits[0].chunk.article_no == "제5조"
    assert hits[0].dense_score is not None and hits[0].dense_score > 0


def test_hybrid_and_rerank_combine_scores(retriever: HybridRetriever):
    q = "정기예금을 중간에 깨면 이자율이 어떻게 되나요?"
    for mode in ("hybrid", "hybrid_rerank"):
        hits = retriever.search(q, top_k=5, mode=mode)
        assert hits[0].chunk.article_no == "제5조"
        assert hits[0].bm25_score is not None and hits[0].dense_score is not None
        assert hits[0].rrf_score is not None
    # RRF 단독 모드는 RRF 점수 내림차순이어야 한다.
    hybrid_hits = retriever.search(q, top_k=5, mode="hybrid")
    rrf_scores = [h.rrf_score for h in hybrid_hits]
    assert rrf_scores == sorted(rrf_scores, reverse=True)
    rr = retriever.search(q, top_k=5, mode="hybrid_rerank")
    assert [h.score for h in rr] == sorted([h.score for h in rr], reverse=True)
    assert rr[0].rerank_score is not None
    assert rr[0].rerank_features is not None
    for key in ("rrf_prior", "lexical_coverage", "title_match", "phrase_match", "numeric_match", "article_match"):
        assert key in rr[0].rerank_features


def test_article_reference_boosts_matching_article(retriever: HybridRetriever):
    q = "전자금융거래 이용약관 제8조 사고신고 책임은 어떻게 되나요?"
    hits = retriever.search(q, top_k=5, mode="hybrid_rerank")
    assert hits[0].chunk.doc_id == "doc_02"
    assert hits[0].chunk.article_no == "제8조"
    assert hits[0].rerank_features["article_match"] == 1.0


def test_numeric_match_requires_topic_coverage(retriever: HybridRetriever):
    # 수치(10%)가 우연히 들어 있는 카드 약관 조항이 적금 금리 질문의 1위로 오면 안 된다.
    hits = retriever.search("적금 금리가 연 10%라고 하던데 사실인가요?", top_k=5, mode="hybrid_rerank")
    assert hits[0].chunk.doc_id == "doc_04"
    assert hits[0].chunk.article_no in {"제3조", "제6조"}
    # 10% 수치가 우연히 들어 있는 카드 약관(doc_05)이 1위로 오면 안 된다.
    assert all(h.chunk.doc_id != "doc_05" for h in hits[:2])


def test_all_modes_return_top_k_and_are_deterministic(retriever: HybridRetriever):
    q = "체크카드 1일 결제한도"
    for mode in VALID_MODES:
        a = retriever.search(q, top_k=3, mode=mode)
        b = retriever.search(q, top_k=3, mode=mode)
        assert len(a) == 3
        assert [h.chunk.chunk_id for h in a] == [h.chunk.chunk_id for h in b]
        assert [h.rank for h in a] == [1, 2, 3]


def test_invalid_mode_raises(retriever: HybridRetriever):
    with pytest.raises(ValueError):
        retriever.search("질문", top_k=3, mode="unknown")


def test_hit_serialization_contains_evidence_fields(retriever: HybridRetriever):
    hit = retriever.search("간편송금 수수료", top_k=1, mode="hybrid_rerank")[0]
    d = hit.to_dict()
    for key in ("rank", "score", "doc_id", "doc_title", "article_no", "section", "text", "citation_label"):
        assert key in d
    assert d["doc_id"] == "doc_06"
    assert d["article_no"] == "제8조"
