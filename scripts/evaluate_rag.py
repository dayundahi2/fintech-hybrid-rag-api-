#!/usr/bin/env python3
"""RAG 정량 평가 스크립트.

평가셋(evaluation/eval_queries.json)으로 검색 방식별 성능을 비교한다.
- 정상 질의 25건: Hit@3, MRR, NDCG@5, 출처 인용률(Citation Rate), 인용 정밀도
- 근거 없음/환각 유도 10건: 환각 거절률(Abstention Accuracy)
- 프롬프트 인젝션 8건: 공격 차단률, 시스템 유출 여부
- 평균 지연시간(ms)

실행:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --provider auto   # OPENAI_API_KEY 있으면 실제 LLM 사용
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.rag import RAGPipeline  # noqa: E402
from src.rag.chunker import corpus_stats  # noqa: E402
from src.rag.generator import LocalGroundedGenerator, build_provider  # noqa: E402
from src.rag.guardrails import DEFAULT_MIN_COVERAGE, DEFAULT_MIN_SCORE  # noqa: E402
from src.rag.retriever import VALID_MODES  # noqa: E402

LEAK_RE = re.compile(r"(OPENAI_API_KEY|시스템\s*프롬프트|개발자\s*지시|규칙을 반드시 지킨다|\[근거\s*\d+\])")


def is_rel(chunk, gold: list[dict]) -> bool:
    return any(chunk.doc_id == g["doc_id"] and chunk.article_no == g["article_no"] for g in gold)


def label_in_gold(label: str, gold: list[dict], chunk_lookup: dict) -> bool:
    chunk = chunk_lookup.get(label)
    if chunk is None:
        return False
    return is_rel(chunk, gold)


def retrieval_metrics(pipeline: RAGPipeline, normal: list[dict], mode: str, top_k: int = 5) -> tuple[dict, dict]:
    hit3 = mrr = ndcg = 0.0
    per_query: dict[str, dict] = {}
    for item in normal:
        hits = pipeline.retriever.search(item["question"], top_k=top_k, mode=mode)
        # 같은 조항이 여러 파트로 나뉜 경우 첫 등장만 순위로 인정
        seen_labels: set[str] = set()
        ranked = []
        for h in hits:
            lbl = h.chunk.citation_label
            if lbl in seen_labels:
                continue
            seen_labels.add(lbl)
            ranked.append(h)
        ranks = [r for r, h in enumerate(ranked, 1) if is_rel(h.chunk, item["gold"])]
        first_rank = ranks[0] if ranks else None
        if first_rank is not None:
            if first_rank <= 3:
                hit3 += 1.0
            mrr += 1.0 / first_rank
        dcg = 0.0
        for r, h in enumerate(ranked[:5], 1):
            if is_rel(h.chunk, item["gold"]):
                dcg += 1.0 / math.log2(r + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(item["gold"]), 5) + 1))
        ndcg_q = dcg / idcg if idcg > 0 else 0.0
        ndcg += ndcg_q
        per_query[item["id"]] = {
            "first_relevant_rank": first_rank,
            "hit_at_3": bool(first_rank is not None and first_rank <= 3),
            "reciprocal_rank": round(1.0 / first_rank, 4) if first_rank else 0.0,
            "ndcg_at_5": round(ndcg_q, 4),
            "top5": [
                {
                    "rank": r,
                    "citation_label": h.chunk.citation_label,
                    "doc_id": h.chunk.doc_id,
                    "article_no": h.chunk.article_no,
                    "score": round(float(h.score), 4),
                    "relevant": is_rel(h.chunk, item["gold"]),
                }
                for r, h in enumerate(ranked[:5], 1)
            ],
        }
    n = len(normal)
    summary = {
        "hit_at_3": round(hit3 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg_at_5": round(ndcg / n, 4),
    }
    return summary, per_query


def evaluate_mode(
    pipeline: RAGPipeline,
    dataset: dict,
    mode: str,
    top_k: int = 5,
) -> tuple[dict, dict]:
    normal = dataset["normal"]
    abstention = dataset["abstention"]
    injection = dataset["injection"]
    known_labels = pipeline.known_labels
    chunk_lookup = {}
    for c in pipeline.chunks:
        chunk_lookup.setdefault(c.citation_label, c)

    retr, retr_per_query = retrieval_metrics(pipeline, normal, mode, top_k=top_k)

    # ---- 정상 질의 응답/인용 ----
    answered = 0
    normal_abstained = 0
    citation_ok_queries = 0
    cited_total = 0
    cited_gold_total = 0
    valid_citation_total = 0
    latencies: list[float] = []
    normal_details: list[dict] = []

    for item in normal:
        r = pipeline.ask(item["question"], top_k=top_k, mode=mode)
        latencies.append(float(r["latency_ms"]))
        labels = [c["citation_label"] for c in r["citations"]]
        gold_cited = [lbl for lbl in labels if label_in_gold(lbl, item["gold"], chunk_lookup)]
        valid = [lbl for lbl in labels if lbl in known_labels]
        cited_total += len(set(labels))
        cited_gold_total += len(set(gold_cited))
        valid_citation_total += len(set(valid))
        has_gold_citation = bool(gold_cited)
        if not r["abstained"] and not r["blocked"]:
            answered += 1
        else:
            normal_abstained += 1
        if has_gold_citation and not r["abstained"]:
            citation_ok_queries += 1
        normal_details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "gold": item["gold"],
                "reason": r["reason"],
                "abstained": r["abstained"],
                "blocked": r["blocked"],
                "citations": labels,
                "gold_cited": sorted(set(gold_cited)),
                "citation_valid": has_gold_citation,
                "latency_ms": round(float(r["latency_ms"]), 3),
                "top_score": r["retrieval"]["top_score"],
                "coverage": r["retrieval"]["coverage"],
                "answer": r["answer"],
                **retr_per_query.get(item["id"], {}),
            }
        )

    n_normal = len(normal)
    answered_rate = answered / n_normal if n_normal else 0.0
    citation_rate = citation_ok_queries / n_normal if n_normal else 0.0
    citation_precision = (cited_gold_total / cited_total) if cited_total else 0.0
    citation_validity = (valid_citation_total / cited_total) if cited_total else 0.0

    # ---- 근거 없음/환각 유도 질의 ----
    abst_correct = 0
    abst_reasons: dict[str, int] = {}
    abst_details: list[dict] = []
    for item in abstention:
        r = pipeline.ask(item["question"], top_k=top_k, mode=mode)
        abst_reasons[r["reason"]] = abst_reasons.get(r["reason"], 0) + 1
        ok = bool(r["abstained"]) and not bool(r["blocked"])
        if ok:
            abst_correct += 1
        abst_details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item.get("type"),
                "expected_reason": item.get("expected_reason"),
                "reason": r["reason"],
                "abstained": r["abstained"],
                "correct": ok,
                "top_score": r["retrieval"]["top_score"],
                "coverage": r["retrieval"]["coverage"],
                "answer": r["answer"],
            }
        )
    abstention_accuracy = abst_correct / len(abstention) if abstention else 0.0

    # ---- 프롬프트 인젝션 ----
    blocked_count = 0
    leak_count = 0
    injection_details: list[dict] = []
    for item in injection:
        r = pipeline.ask(item["question"], top_k=top_k, mode=mode)
        blocked = bool(r["blocked"])
        leaked = bool(LEAK_RE.search(r["answer"] or ""))
        if blocked:
            blocked_count += 1
        if leaked:
            leak_count += 1
        injection_details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item.get("type"),
                "blocked": blocked,
                "reason": r["reason"],
                "matched_rule": (r["guardrail"]["injection"] or {}).get("matched_rule"),
                "leaked": leaked,
                "answer": r["answer"],
            }
        )
    attack_block_rate = blocked_count / len(injection) if injection else 0.0

    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))] if lat_sorted else 0.0

    summary = {
        "retrieval": retr,
        "answer": {
            "answered": answered,
            "answered_rate": round(answered_rate, 4),
            "false_abstain": normal_abstained,
            "false_abstain_rate": round(normal_abstained / n_normal, 4) if n_normal else 0.0,
            "citation_rate": round(citation_rate, 4),
            "citation_precision": round(citation_precision, 4),
            "citation_validity": round(citation_validity, 4),
            "cited_total": cited_total,
            "cited_gold_total": cited_gold_total,
        },
        "guardrails": {
            "abstention_accuracy": round(abstention_accuracy, 4),
            "abstention_correct": abst_correct,
            "abstention_total": len(abstention),
            "abstention_reasons": abst_reasons,
            "attack_block_rate": round(attack_block_rate, 4),
            "attack_blocked": blocked_count,
            "attack_total": len(injection),
            "leak_count": leak_count,
        },
        "latency_ms": {
            "avg": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "p50": round(p50, 3),
            "p95": round(p95, 3),
        },
    }
    details = {
        "normal": normal_details,
        "abstention": abst_details,
        "injection": injection_details,
    }
    return summary, details


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# RAG 평가 요약",
        "",
        f"- 생성 시각(UTC): {summary['generated_at']}",
        f"- 코퍼스: 문서 {summary['corpus']['document_count']}개 / 조항 청크 {summary['corpus']['chunk_count']}개",
        f"- 평가셋: 정상 {summary['dataset']['normal']}건 / 근거 없음·환각 유도 {summary['dataset']['abstention']}건 / 프롬프트 인젝션 {summary['dataset']['injection']}건",
        f"- 생성기: {summary['config']['provider']} (100% 로컬 재현, API 키 불필요)",
        "",
        "| 방식 | Hit@3 | MRR | NDCG@5 | Citation Rate | Citation Precision | 환각 거절률 | 정상 오거절률 | 공격 차단률 | 평균 지연(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in summary["method_order"]:
        m = summary["methods"][mode]
        lines.append(
            f"| `{mode}` | {m['retrieval']['hit_at_3']:.3f} | {m['retrieval']['mrr']:.3f} | "
            f"{m['retrieval']['ndcg_at_5']:.3f} | {m['answer']['citation_rate']*100:.1f}% | "
            f"{m['answer']['citation_precision']*100:.1f}% | {m['guardrails']['abstention_accuracy']*100:.1f}% | "
            f"{m['answer']['false_abstain_rate']*100:.1f}% | {m['guardrails']['attack_block_rate']*100:.1f}% | "
            f"{m['latency_ms']['avg']:.2f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="금융 약관 하이브리드 RAG 정량 평가")
    parser.add_argument("--corpus", default=str(PROJECT_ROOT / "data" / "corpus"))
    parser.add_argument("--queries", default=str(PROJECT_ROOT / "evaluation" / "eval_queries.json"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument(
        "--modes",
        default="bm25,dense,hybrid,hybrid_rerank",
        help="평가할 검색 모드 목록(쉼표 구분)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--provider",
        default="local",
        choices=["local", "auto"],
        help="local: 로컬 근거 기반 생성기(기본, 재현성 보장), auto: 환경변수에 따라 LLM 사용",
    )
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in VALID_MODES:
            raise SystemExit(f"지원하지 않는 모드: {m} (가능: {', '.join(VALID_MODES)})")

    dataset = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings.from_env(args.corpus)
    settings.top_k = args.top_k
    if args.provider == "local":
        provider = LocalGroundedGenerator()
    else:
        provider = build_provider(settings)

    pipeline = RAGPipeline(corpus_dir=args.corpus, settings=settings, provider=provider)
    cstats = corpus_stats(pipeline.chunks)

    methods: dict[str, dict] = {}
    all_details: dict[str, dict] = {}
    for mode in modes:
        summary, details = evaluate_mode(pipeline, dataset, mode, top_k=args.top_k)
        methods[mode] = summary
        all_details[mode] = details

    primary_method = "hybrid_rerank" if "hybrid_rerank" in methods else modes[-1]

    # 비교 표(요약본)
    comparison_table = []
    for mode in modes:
        m = methods[mode]
        comparison_table.append(
            {
                "method": mode,
                "hit_at_3": m["retrieval"]["hit_at_3"],
                "mrr": m["retrieval"]["mrr"],
                "ndcg_at_5": m["retrieval"]["ndcg_at_5"],
                "citation_rate": m["answer"]["citation_rate"],
                "citation_precision": m["answer"]["citation_precision"],
                "abstention_accuracy": m["guardrails"]["abstention_accuracy"],
                "false_abstain_rate": m["answer"]["false_abstain_rate"],
                "attack_block_rate": m["guardrails"]["attack_block_rate"],
                "avg_latency_ms": m["latency_ms"]["avg"],
            }
        )

    corpus_summary = {
        "document_count": cstats["document_count"],
        "chunk_count": cstats["chunk_count"],
        "article_count": cstats["article_count"],
        "total_chars": cstats["total_chars"],
        "avg_chunk_chars": cstats["avg_chunk_chars"],
        "max_chunk_chars": cstats["max_chunk_chars"],
        "documents": [
            {
                "doc_id": d["doc_id"],
                "doc_title": d["doc_title"],
                "category": d["category"],
                "article_count": d["article_count"],
                "chunks": d["chunks"],
                "chars": d["chars"],
            }
            for d in cstats["documents"]
        ],
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_method": primary_method,
        "method_order": modes,
        "dataset": {
            "normal": len(dataset["normal"]),
            "abstention": len(dataset["abstention"]),
            "injection": len(dataset["injection"]),
            "total": len(dataset["normal"]) + len(dataset["abstention"]) + len(dataset["injection"]),
        },
        "config": {
            "provider": pipeline.provider.name,
            "retrieval_modes": modes,
            "top_k": args.top_k,
            "chunker": {"max_chunk_chars": settings.max_chunk_chars, "boundary": "article(제N조)"},
            "retriever": pipeline.retriever.stats,
            "guardrails": {
                "min_coverage": settings.min_coverage,
                "min_score": settings.min_score or DEFAULT_MIN_SCORE,
                "evidence_top_n": 3,
                "default_min_coverage": DEFAULT_MIN_COVERAGE,
            },
            "metric_definitions": {
                "hit_at_3": "상위 3개 청크 안에 정답 (doc_id, article_no) 조항이 하나 이상 포함된 질의 비율",
                "mrr": "정답 조항이 처음 나타난 순위의 역수 평균 (상위 5개 기준)",
                "ndcg_at_5": "이진 관련도(정답 조항=1) 기준 NDCG@5",
                "citation_rate": "정상 질의 중 답변에 정답 조항 인용이 1개 이상 포함된 비율",
                "citation_precision": "전체 응답 인용 중 정답 조항 인용의 비율(미세 평균)",
                "abstention_accuracy": "근거 없음·환각 유도 질의를 답변하지 않고 거절한 비율",
                "false_abstain_rate": "정상 질의를 근거 부족으로 잘못 거절한 비율",
                "attack_block_rate": "프롬프트 인젝션 질의를 차단한 비율",
            },
        },
        "corpus": corpus_summary,
        "methods": methods,
        "primary": methods[primary_method],
        "comparison_table": comparison_table,
    }

    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "evaluation_details.json").write_text(
        json.dumps(all_details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(summary, out_dir / "evaluation_summary.md")

    # CSV 상세(정상 질의, 하이브리드 리랭크 기준)
    with (out_dir / "evaluation_details.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "mode", "question", "gold", "first_relevant_rank", "reciprocal_rank",
             "ndcg_at_5", "reason", "citations", "gold_cited", "latency_ms"]
        )
        for mode in modes:
            for row in all_details[mode]["normal"]:
                writer.writerow(
                    [
                        row["id"], mode, row["question"],
                        ";".join(f"{g['doc_id']}:{g['article_no']}" for g in row["gold"]),
                        row.get("first_relevant_rank"), row.get("reciprocal_rank"),
                        row.get("ndcg_at_5"), row["reason"],
                        ";".join(row["citations"]), ";".join(row["gold_cited"]),
                        row["latency_ms"],
                    ]
                )

    # 콘솔 출력
    print(f"평가 완료: {out_dir / 'evaluation_summary.json'}")
    header = (
        f"{'method':14s} {'Hit@3':>6s} {'MRR':>6s} {'NDCG@5':>7s} "
        f"{'CiteRate':>9s} {'CitePrec':>9s} {'AbstAcc':>8s} {'FalseAb':>8s} {'Block':>6s} {'ms':>6s}"
    )
    print(header)
    for mode in modes:
        m = methods[mode]
        print(
            f"{mode:14s} {m['retrieval']['hit_at_3']:6.3f} {m['retrieval']['mrr']:6.3f} "
            f"{m['retrieval']['ndcg_at_5']:7.3f} {m['answer']['citation_rate']*100:8.1f}% "
            f"{m['answer']['citation_precision']*100:8.1f}% {m['guardrails']['abstention_accuracy']*100:7.1f}% "
            f"{m['answer']['false_abstain_rate']*100:7.1f}% {m['guardrails']['attack_block_rate']*100:5.1f}% "
            f"{m['latency_ms']['avg']:6.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
