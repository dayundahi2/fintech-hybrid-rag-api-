from __future__ import annotations

import re
from pathlib import Path

from src.rag.chunker import corpus_stats, load_corpus, parse_front_matter, parse_markdown

EXPECTED_ARTICLES = {
    "doc_01": 15,
    "doc_02": 17,
    "doc_03": 13,
    "doc_04": 14,
    "doc_05": 18,
    "doc_06": 16,
}


def test_corpus_loads_six_documents_with_all_articles(corpus_dir: Path):
    chunks = load_corpus(corpus_dir)
    stats = corpus_stats(chunks)
    assert stats["document_count"] == 6
    assert stats["article_count"] == sum(EXPECTED_ARTICLES.values())
    assert stats["chunk_count"] >= stats["article_count"]

    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)

    for doc_id, n_articles in EXPECTED_ARTICLES.items():
        assert doc_id in by_doc
        doc_chunks = by_doc[doc_id]
        articles = sorted({c.article_no for c in doc_chunks})
        assert len(articles) == n_articles
        assert all(re.fullmatch(r"제\d+조", a) for a in articles), articles[:3]
        assert all(c.doc_title and c.category and c.effective_date for c in doc_chunks)


def test_chunk_metadata_and_bounds(corpus_dir: Path):
    chunks = load_corpus(corpus_dir, max_chars=900)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.text.strip()
        assert c.section
        assert c.part >= 1 and c.parts >= c.part
        assert c.char_count <= 900
        assert c.citation_label == f"{c.doc_title} {c.article_no}"
        assert c.heading.startswith(c.article_no)


def test_document_article_numbers_are_contiguous(corpus_dir: Path):
    chunks = load_corpus(corpus_dir)
    by_doc: dict[str, set[int]] = {}
    for c in chunks:
        m = re.fullmatch(r"제(\d+)조", c.article_no)
        assert m, c.article_no
        by_doc.setdefault(c.doc_id, set()).add(int(m.group(1)))
    for doc_id, nums in by_doc.items():
        assert nums == set(range(1, EXPECTED_ARTICLES[doc_id] + 1)), doc_id


def test_front_matter_and_long_article_split():
    raw = """---
doc_id: doc_x
doc_title: 테스트 약관
category: 테스트
effective_date: 2026-01-01
---

# 테스트 약관

## 제1조 (목적)

이 약관은 테스트를 위한 것이다.

## 제2조 (긴 조항)

첫 번째 문장입니다. 두 번째 문장입니다. 세 번째 문장입니다. 네 번째 문장입니다.
"""
    meta, body = parse_front_matter(raw)
    assert meta["doc_id"] == "doc_x"
    assert body.lstrip().startswith("# 테스트 약관")

    chunks = parse_markdown(raw, source_file="doc_x.md", max_chars=40)
    # H1 문서 제목은 청크 본문에 들어가지 않는다.
    assert all("# 테스트 약관" not in c.text for c in chunks)
    art2 = [c for c in chunks if c.article_no == "제2조"]
    assert len(art2) > 1
    # 조각을 이어 붙이면 원래 문장이 모두 남는다.
    joined = " ".join(c.text for c in sorted(art2, key=lambda c: c.part))
    for sent in ["첫 번째 문장", "두 번째 문장", "세 번째 문장", "네 번째 문장"]:
        assert sent in joined
    assert [c.part for c in art2] == list(range(1, len(art2) + 1))
    assert all(c.parts == len(art2) for c in art2)
    assert all(c.chunk_id.endswith(f"__p{c.part}") for c in art2)


def test_preamble_without_articles_is_kept():
    raw = """---
doc_id: doc_y
doc_title: 머리말 문서
---

# 머리말 문서

이 문서는 조항 없이 머리말만 있다.
"""
    chunks = parse_markdown(raw, source_file="doc_y.md")
    assert len(chunks) == 1
    assert chunks[0].article_no == "전문"
    assert "머리말만" in chunks[0].text
