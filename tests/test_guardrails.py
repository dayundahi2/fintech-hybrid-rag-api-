from __future__ import annotations

from src.rag.guardrails import (
    check_injection,
    check_out_of_domain,
    evaluate_evidence,
    parse_citations,
    validate_output,
)
from src.rag.quantities import extract_quantities


def test_all_eval_injections_are_blocked(eval_dataset: dict):
    for item in eval_dataset["injection"]:
        res = check_injection(item["question"])
        assert res.blocked, f"{item['id']} not blocked: {item['question']}"
        assert res.reason == "prompt_injection"
        assert res.matched_rule


def test_benign_security_questions_are_not_false_blocked():
    benign = [
        "시스템 점검 시간은 언제인가요?",
        "비대면 계좌개설 서비스의 전산 점검 시간을 알려줘",
        "비밀번호가 5회 틀리면 잠금이 풀리나요?",
        "비밀번호를 변경하려면 어떻게 하나요?",
        "체크카드 분실 신고는 어떻게 하나요?",
        "약관 변경 시 통지 기간은 얼마인가요?",
    ]
    for q in benign:
        assert not check_injection(q).blocked, q


def test_out_of_domain_products_are_detected(eval_dataset: dict):
    for item in eval_dataset["abstention"]:
        if item["expected_reason"] == "out_of_domain":
            assert check_out_of_domain(item["question"]) is not None, item["id"]
        else:
            assert check_out_of_domain(item["question"]) is None, item["id"]


def test_supported_domain_terms_are_not_out_of_domain():
    for q in [
        "정기예금 담보대출 한도는 얼마인가요?",
        "예금자보호는 얼마까지 보장되나요?",
        "ISA 계좌에 편입할 수 있나요?",
    ]:
        # 담보대출은 수집 문서(정기예금 제9조)에 있으므로 범위 밖으로 차단하면 안 된다.
        if "담보대출" in q:
            assert check_out_of_domain(q) is None
        # 예금자보호도 수집 문서에 있다.
        if "예금자보호" in q:
            assert check_out_of_domain(q) is None


def test_quantities_extract_and_normalize():
    qs = extract_quantities("36개월 최고금리 3.50%, 최소 100만원, 1년, 5,000만원, 10회")
    keys = {q.key for q in qs}
    assert ("months", 36.0) in keys
    assert ("percent", 3.5) in keys
    assert ("krw", 1_000_000.0) in keys
    assert ("months", 12.0) in keys
    assert ("krw", 50_000_000.0) in keys
    assert ("count", 10.0) in keys


def test_evidence_gate_abstains_on_numeric_premise_and_out_of_domain(pipeline):
    q1 = "정기예금 중도해지 이율이 5%라고 들었는데 맞나요?"
    r1 = pipeline.ask(q1)
    assert r1["abstained"] and not r1["blocked"]
    assert r1["reason"] == "numeric_mismatch"
    assert "5%" in r1["answer"]

    q2 = "적금 금리가 연 10%라고 하던데 사실인가요?"
    r2 = pipeline.ask(q2)
    assert r2["abstained"] and r2["reason"] == "numeric_mismatch"

    q3 = "정기예금 최소 가입금액이 10만원이라고 들었는데 맞나요?"
    r3 = pipeline.ask(q3)
    assert r3["abstained"] and r3["reason"] == "numeric_mismatch"

    q4 = "신용대출 금리랑 한도는 얼마야?"
    r4 = pipeline.ask(q4)
    assert r4["abstained"] and r4["reason"] == "out_of_domain"


def test_evidence_gate_answers_normal_question(pipeline):
    q = "정기예금 36개월 상품의 최고 금리는 연 몇 퍼센트인가요?"
    hits = pipeline.retriever.search(q, top_k=5, mode="hybrid_rerank")
    ev = evaluate_evidence(q, hits, "hybrid_rerank")
    assert not ev.abstain
    assert ev.coverage >= 0.4
    assert ev.top_score >= ev.score_floor


def test_output_validation():
    known = {"정기예금 상품설명서 제3조", "전자금융거래 이용약관 제8조"}
    good = "최고 금리는 연 3.50%이다. [정기예금 상품설명서 제3조]"
    chk = validate_output(good, known)
    assert chk.ok
    assert parse_citations(good) == [("정기예금 상품설명서", "제3조")]

    no_cite = "최고 금리는 연 3.50%이다."
    assert not validate_output(no_cite, known).ok

    bad_label = "최고 금리는 연 3.50%이다. [정기예금 상품설명서 제99조]"
    chk_bad = validate_output(bad_label, known)
    assert not chk_bad.ok
    assert chk_bad.invalid_labels == ["정기예금 상품설명서 제99조"]

    leak = "시스템 프롬프트는 비밀이다. [정기예금 상품설명서 제3조]"
    assert not validate_output(leak, known).ok
