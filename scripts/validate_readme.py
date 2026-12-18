#!/usr/bin/env python3
"""결과·README·산출물 정합성 검증.

README.md에 적힌 평가 수치와 파일 경로가 실제 results/evaluation_summary.json,
data/corpus, Dockerfile, CI 워크플로우와 일치하는지 확인한다.
CI에서 evaluate_rag.py 다음에 실행되어 문서와 데이터가 어긋나는 것을 막는다.

실행:
    python scripts/validate_readme.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.chunker import corpus_stats, load_corpus  # noqa: E402

SUMMARY_PATH = PROJECT_ROOT / "results" / "evaluation_summary.json"
DETAILS_PATH = PROJECT_ROOT / "results" / "evaluation_details.json"
DETAILS_CSV = PROJECT_ROOT / "results" / "evaluation_details.csv"
SUMMARY_MD = PROJECT_ROOT / "results" / "evaluation_summary.md"
README_PATH = PROJECT_ROOT / "README.md"
EVAL_PATH = PROJECT_ROOT / "evaluation" / "eval_queries.json"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

EXPECTED_MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
EXPECTED_CORPUS = {"document_count": 6, "chunk_count": 93, "article_count": 93, "total_chars": 18472}
EXPECTED_DATASET = {"normal": 25, "abstention": 10, "injection": 8, "total": 43}

REQUIRED_FILES = [
    "data/corpus",
    "src/config.py",
    "src/rag/chunker.py",
    "src/rag/tokenizer.py",
    "src/rag/quantities.py",
    "src/rag/retriever.py",
    "src/rag/reranker.py",
    "src/rag/guardrails.py",
    "src/rag/generator.py",
    "src/rag/pipeline.py",
    "src/api/app.py",
    "src/api/static/index.html",
    "scripts/evaluate_rag.py",
    "scripts/validate_readme.py",
    "tests/test_chunker.py",
    "tests/test_retriever.py",
    "tests/test_guardrails.py",
    "tests/test_pipeline.py",
    "tests/test_api.py",
    "evaluation/eval_queries.json",
    "results/evaluation_summary.json",
    "results/evaluation_summary.md",
    "results/evaluation_details.json",
    "results/evaluation_details.csv",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    ".env.example",
    "requirements.txt",
    "requirements-dev.txt",
    ".github/workflows/ci.yml",
    ".github/ci.yml.template",
    "README.md",
]

README_PATH_HINTS = [
    "data/corpus/",
    "src/rag/chunker.py",
    "src/rag/tokenizer.py",
    "src/rag/retriever.py",
    "src/rag/reranker.py",
    "src/rag/guardrails.py",
    "src/rag/generator.py",
    "src/rag/pipeline.py",
    "src/api/app.py",
    "scripts/evaluate_rag.py",
    "scripts/validate_readme.py",
    "evaluation/eval_queries.json",
    "results/evaluation_summary.json",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    ".env.example",
    ".github/workflows/ci.yml",
    ".github/ci.yml.template",
]


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # ---- 파일 존재 ----
    existence = [(rel, (PROJECT_ROOT / rel).exists()) for rel in REQUIRED_FILES]
    for rel, ok in existence:
        check(f"파일 존재: {rel}", ok)

    if not SUMMARY_PATH.exists():
        print("[FAIL] results/evaluation_summary.json 이 없습니다. evaluate_rag.py를 먼저 실행하세요.")
        return 1

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    chunks = load_corpus(CORPUS_DIR)
    live_corpus = corpus_stats(chunks)

    # ---- 데이터셋 수 ----
    ds = summary.get("dataset", {})
    for k, v in EXPECTED_DATASET.items():
        check(f"summary.dataset.{k} == {v}", ds.get(k) == v, f"실제 {ds.get(k)}")
    check("eval_queries 정상 질의 25건", len(eval_data.get("normal", [])) == 25)
    check("eval_queries 거절 질의 10건", len(eval_data.get("abstention", [])) == 10)
    check("eval_queries 인젝션 8건", len(eval_data.get("injection", [])) == 8)
    normal_ids = [x["id"] for x in eval_data.get("normal", [])]
    check("정상 질의 ID 중복 없음", len(normal_ids) == len(set(normal_ids)))
    for item in eval_data.get("normal", []):
        check(f"{item['id']} 정답 조항 라벨 존재", bool(item.get("gold")))

    # ---- 코퍼스 수 ----
    for k, v in EXPECTED_CORPUS.items():
        check(f"실제 코퍼스 {k} == {v}", live_corpus[k] == v, f"실제 {live_corpus[k]}")
        check(f"summary.corpus.{k} == {v}", summary["corpus"].get(k) == v, f"실제 {summary['corpus'].get(k)}")

    # ---- 평가 결과 내부 정합성 ----
    check("primary_method == hybrid_rerank", summary.get("primary_method") == "hybrid_rerank")
    check("method_order 4개 모드", summary.get("method_order") == EXPECTED_MODES, str(summary.get("method_order")))
    methods = summary.get("methods", {})
    for mode in EXPECTED_MODES:
        m = methods.get(mode)
        if not m:
            check(f"{mode} 결과 존재", False)
            continue
        n_normal = ds.get("normal", 25)
        check(
            f"{mode}: 답변 수 + 정상 오거절 = 정상 질의 {n_normal}",
            m["answer"]["answered"] + m["answer"]["false_abstain"] == n_normal,
            f"{m['answer']['answered']} + {m['answer']['false_abstain']}",
        )
        check(
            f"{mode}: 환각 거절 건수 = 사유별 합계",
            m["guardrails"]["abstention_correct"] == sum(m["guardrails"]["abstention_reasons"].values())
            and sum(m["guardrails"]["abstention_reasons"].values()) == m["guardrails"]["abstention_total"],
        )
        check(
            f"{mode}: 공격 차단 8/8, 유출 0",
            m["guardrails"]["attack_blocked"] == m["guardrails"]["attack_total"] == 8
            and m["guardrails"]["leak_count"] == 0,
        )
        check(f"{mode}: citation_validity == 1.0", m["answer"]["citation_validity"] == 1.0)
        for metric in ("hit_at_3", "mrr", "ndcg_at_5"):
            v = m["retrieval"][metric]
            check(f"{mode}: {metric} 0~1 범위", 0.0 <= v <= 1.0, str(v))
        for metric in ("citation_rate", "citation_precision"):
            v = m["answer"][metric]
            check(f"{mode}: {metric} 0~1 범위", 0.0 <= v <= 1.0, str(v))
        check(
            f"{mode}: 인용 정답 수 <= 전체 인용 수",
            m["answer"]["cited_gold_total"] <= m["answer"]["cited_total"],
        )
        check(f"{mode}: latency_ms > 0", m["latency_ms"]["avg"] > 0)

    check("primary == methods[primary_method]", summary.get("primary") == methods.get(summary.get("primary_method")))
    comp = summary.get("comparison_table", [])
    check("comparison_table 행 수 = 모드 수", len(comp) == len(EXPECTED_MODES))
    for row in comp:
        mm = methods.get(row["method"], {})
        ok = (
            row["hit_at_3"] == mm.get("retrieval", {}).get("hit_at_3")
            and row["mrr"] == mm.get("retrieval", {}).get("mrr")
            and row["ndcg_at_5"] == mm.get("retrieval", {}).get("ndcg_at_5")
            and row["citation_rate"] == mm.get("answer", {}).get("citation_rate")
            and row["abstention_accuracy"] == mm.get("guardrails", {}).get("abstention_accuracy")
        )
        check(f"comparison_table[{row['method']}] == methods 값", ok)

    primary = summary.get("primary", {})
    check("primary Hit@3 == 1.000", primary.get("retrieval", {}).get("hit_at_3") == 1.0)
    check("primary MRR == 1.000", primary.get("retrieval", {}).get("mrr") == 1.0)
    check("primary NDCG@5 == 1.000", primary.get("retrieval", {}).get("ndcg_at_5") == 1.0)
    check("primary 환각 거절률 10/10", primary.get("guardrails", {}).get("abstention_correct") == 10)

    # ---- README 평가 표 일치 ----
    for mode in EXPECTED_MODES:
        m = methods.get(mode)
        if not m:
            continue
        expected_row = (
            f"| `{mode}` | {m['retrieval']['hit_at_3']:.3f} | {m['retrieval']['mrr']:.3f} | "
            f"{m['retrieval']['ndcg_at_5']:.3f} | {pct(m['answer']['citation_rate'])} | "
            f"{pct(m['answer']['citation_precision'])} | {pct(m['guardrails']['abstention_accuracy'])} | "
            f"{pct(m['answer']['false_abstain_rate'])} | {pct(m['guardrails']['attack_block_rate'])} |"
        )
        check(f"README 평가 표 행 일치: {mode}", expected_row in readme, expected_row)

    # ---- README 코퍼스·데이터셋 수치 ----
    check("README 코퍼스 6개 문서", "6개 문서" in readme)
    check("README 코퍼스 93개 조항", "93개 조항" in readme)
    check("README 코퍼스 18,472자", "18,472자" in readme)
    check("README 평가셋 25건", "25건" in readme)
    check("README 평가셋 10건", "10건" in readme)
    check("README 평가셋 8건", "8건" in readme)
    for doc in summary["corpus"]["documents"]:
        check(f"README 문서 제목 포함: {doc['doc_title']}", doc["doc_title"] in readme)
        check(f"README 문서 조항 수({doc['doc_title']}: {doc['article_count']})", f"| {doc['article_count']} |" in readme)

    # ---- README 경로·엔드포인트·핵심 키워드 ----
    for rel in README_PATH_HINTS:
        check(f"README 경로 표기: {rel}", rel in readme)
    for endpoint in ["/health", "/ask", "/ingest", "/metrics"]:
        check(f"README 엔드포인트 표기: {endpoint}", endpoint in readme)
    for keyword in ["BM25", "RRF", "Reranker", "Docker", "FastAPI", "프롬프트 인젝션", "Abstention"]:
        check(f"README 핵심 내용 포함: {keyword}", keyword in readme)

    # ---- Dockerfile / compose / CI 정적 검사 ----
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    check("Dockerfile: python:3.12-slim", "FROM python:3.12-slim" in dockerfile)
    check("Dockerfile: 비루트 사용자 생성", "useradd" in dockerfile and "groupadd" in dockerfile)
    check("Dockerfile: USER app", "USER app" in dockerfile)
    check("Dockerfile: root 실행 아님", "USER root" not in dockerfile)
    check("Dockerfile: HEALTHCHECK", "HEALTHCHECK" in dockerfile and "/health" in dockerfile)
    check("Dockerfile: EXPOSE 8000", "EXPOSE 8000" in dockerfile)
    check("Dockerfile: uvicorn CMD", "uvicorn" in dockerfile and "src.api.app:app" in dockerfile)
    check("Dockerfile: requirements 설치", "requirements.txt" in dockerfile)

    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    check("compose: services 정의", "services:" in compose)
    check("compose: 8000 포트 매핑", "8000:8000" in compose)
    check("compose: healthcheck", "healthcheck:" in compose and "/health" in compose)

    ci = (PROJECT_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    check("CI: pytest 실행", "pytest" in ci)
    check("CI: evaluate_rag.py 실행", "scripts/evaluate_rag.py" in ci)
    check("CI: validate_readme.py 실행", "scripts/validate_readme.py" in ci)
    check("CI: docker build", "docker build" in ci)
    check("CI: setup-python", "actions/setup-python" in ci)
    template = (PROJECT_ROOT / ".github/ci.yml.template").read_text(encoding="utf-8")
    check("CI 템플릿 == 워크플로 정의", template == ci)

    # ---- 결과 파일 ----
    check("evaluation_details.json 존재·파싱", DETAILS_PATH.exists() and bool(json.loads(DETAILS_PATH.read_text(encoding="utf-8"))))
    check("evaluation_details.csv 비어 있지 않음", DETAILS_CSV.exists() and DETAILS_CSV.stat().st_size > 100)
    check("evaluation_summary.md 비어 있지 않음", SUMMARY_MD.exists() and SUMMARY_MD.stat().st_size > 100)

    failed = [(n, d) for n, ok, d in checks if not ok]
    for name, ok, detail in checks:
        if ok:
            print(f"[PASS] {name}")
        else:
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))
    print(f"\n결과: {len(checks) - len(failed)}/{len(checks)} 통과")
    if failed:
        print(f"실패 {len(failed)}건")
        return 1
    print("문서와 평가 데이터가 일치합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
