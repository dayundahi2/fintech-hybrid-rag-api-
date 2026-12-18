from __future__ import annotations

from src.rag.tokenizer import (
    apply_synonyms,
    content_terms,
    lexical_tokens,
    strip_suffix,
    term_in_terms,
    vector_tokens,
    word_stems,
)


def test_korean_suffix_stripping_preserves_domain_words():
    assert strip_suffix("중도해지는") == "중도해지"
    assert strip_suffix("이체한도는") == "이체한도"
    assert strip_suffix("가입금액이") == "가입금액"
    assert strip_suffix("약관에서") == "약관"
    assert strip_suffix("거절되거나") == "거절"
    # "한도"의 끝 글자 '도'를 조사로 잘못 떼면 안 된다.
    assert strip_suffix("한도") == "한도"


def test_synonym_normalization_links_colloquial_and_legal_terms():
    assert "중도해지" in apply_synonyms("정기예금을 중간에 깨면 이자율이 어떻게 되나요?")
    assert "이율" in apply_synonyms("이자율이 얼마인가요?")
    assert "1일" in apply_synonyms("하루에 얼마까지 이체")
    assert "분실" in apply_synonyms("카드를 잃어버렸어요")
    assert "납입" in apply_synonyms("한 달에 넣을 수 있는 금액")


def test_lexical_tokens_include_stem_and_bigrams():
    toks = lexical_tokens("중도해지 이율은 연 0.50%")
    assert "중도해지" in toks
    assert "중도" in toks and "해지" in toks
    # 수치는 단위와 함께 정규화 키로 토큰화된다(0.50% -> q:percent:0.5).
    assert "q:percent:0.5" in toks
    # 조사 제거
    assert "이율은" not in toks


def test_vector_tokens_are_non_empty_and_typed():
    toks = vector_tokens("비대면 계좌개설 수수료는 무료")
    assert any(t.startswith("w:") for t in toks)
    assert any(t.startswith("c2:") for t in toks)
    assert any(t.startswith("c3:") for t in toks)
    assert any(t.startswith("b:") for t in toks)


def test_content_terms_filter_stopwords_and_dedupe():
    terms = content_terms("정기예금 정기예금을 어떻게 해지하나요?")
    assert terms.count("정기예금") == 1
    assert "어떻게" not in terms
    assert "해지" in terms
    assert "q:months:36" in content_terms("정기예금 36개월 상품")


def test_term_in_terms_handles_compound_variants():
    ev = {"가입", "금액", "이자소득세", "자동연장"}
    assert term_in_terms("가입금액", ev)
    assert term_in_terms("이자소득세율", ev)
    assert term_in_terms("연장", ev)
    assert not term_in_terms("신용대출", ev)
