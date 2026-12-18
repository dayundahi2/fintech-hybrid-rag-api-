"""RAG 파이프라인 오케스트레이션: 인젝션 차단 → 검색 → 근거 게이트 → 생성 → 인용 검증."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from .chunker import Chunk, corpus_stats, load_corpus
from .generator import (
    LLMProvider,
    LLMProviderError,
    LocalGroundedGenerator,
    build_provider,
    refusal_message,
)
from .guardrails import (
    DEFAULT_MIN_COVERAGE,
    check_injection,
    evaluate_evidence,
    parse_citations,
    validate_output,
)
from .retriever import VALID_MODES, HybridRetriever

VERSION = "1.0.0"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.total_requests = 0
        self.answered = 0
        self.abstained = 0
        self.blocked = 0
        self.by_mode: dict[str, int] = {}
        self.by_reason: dict[str, int] = {}
        self.latency_sum_ms = 0.0
        self.latency_count = 0
        self.last_latency_ms: float | None = None
        self.max_latency_ms = 0.0

    def record(self, mode: str, reason: str, latency_ms: float, blocked: bool, abstained: bool) -> None:
        with self._lock:
            self.total_requests += 1
            if blocked:
                self.blocked += 1
            elif abstained:
                self.abstained += 1
            else:
                self.answered += 1
            self.by_mode[mode] = self.by_mode.get(mode, 0) + 1
            self.by_reason[reason] = self.by_reason.get(reason, 0) + 1
            self.latency_sum_ms += latency_ms
            self.latency_count += 1
            self.last_latency_ms = round(latency_ms, 3)
            self.max_latency_ms = max(self.max_latency_ms, latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            avg = self.latency_sum_ms / self.latency_count if self.latency_count else 0.0
            return {
                "total_requests": self.total_requests,
                "answered": self.answered,
                "abstained": self.abstained,
                "blocked": self.blocked,
                "by_mode": dict(self.by_mode),
                "by_reason": dict(self.by_reason),
                "avg_latency_ms": round(avg, 3),
                "last_latency_ms": self.last_latency_ms,
                "max_latency_ms": round(self.max_latency_ms, 3),
                "started_at": self.started_at,
            }


class RAGPipeline:
    def __init__(
        self,
        corpus_dir: str | Path | None = None,
        settings: Settings | None = None,
        provider: LLMProvider | None = None,
    ):
        if settings is None:
            settings = Settings.from_env(corpus_dir)
        elif corpus_dir is not None:
            settings.corpus_dir = Path(corpus_dir)
        self.settings = settings
        self.metrics = Metrics()
        self.chunks: list[Chunk] = []
        self.retriever: HybridRetriever | None = None
        self.ingested_at: str | None = None
        self.ingest_elapsed_ms: float | None = None
        self.provider = provider or build_provider(settings)
        self.ingest()

    # ------------------------------------------------------------------
    def ingest(self) -> dict:
        t0 = time.perf_counter()
        chunks = load_corpus(self.settings.corpus_dir, max_chars=self.settings.max_chunk_chars)
        retriever = HybridRetriever(
            chunks,
            rerank_pool=self.settings.rerank_pool,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        self.chunks = chunks
        self.retriever = retriever
        self.ingested_at = datetime.now(timezone.utc).isoformat()
        self.ingest_elapsed_ms = round(elapsed, 3)
        return self.ingest_stats()

    def ingest_stats(self) -> dict:
        stats = corpus_stats(self.chunks)
        stats["index"] = self.retriever.stats if self.retriever else {}
        stats["ingested_at"] = self.ingested_at
        stats["ingest_elapsed_ms"] = self.ingest_elapsed_ms
        return stats

    # ------------------------------------------------------------------
    @property
    def known_labels(self) -> set[str]:
        return {c.citation_label for c in self.chunks}

    def _resolve_citations(self, answer: str, hits) -> list[dict]:
        hit_by_label: dict[str, Chunk] = {}
        score_by_label: dict[str, float] = {}
        for h in hits:
            hit_by_label.setdefault(h.chunk.citation_label, h.chunk)
            score_by_label.setdefault(h.chunk.citation_label, float(h.score))
        corpus_by_label: dict[str, Chunk] = {}
        for c in self.chunks:
            corpus_by_label.setdefault(c.citation_label, c)

        citations: list[dict] = []
        seen: set[str] = set()
        for title, article in parse_citations(answer):
            label = f"{title} {article}"
            if label in seen:
                continue
            seen.add(label)
            chunk = hit_by_label.get(label) or corpus_by_label.get(label)
            if chunk is None:
                continue
            citations.append(
                {
                    "citation_label": label,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "article_no": chunk.article_no,
                    "section": chunk.section,
                    "text": chunk.text,
                    "part": chunk.part,
                    "parts": chunk.parts,
                    "retrieval_score": round(score_by_label.get(label, 0.0), 4),
                }
            )
        return citations

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        top_k: int | None = None,
        mode: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("질문이 비어 있습니다.")
        if len(question) > self.settings.max_question_chars:
            raise ValueError(f"질문은 {self.settings.max_question_chars}자를 넘을 수 없습니다.")

        top_k = int(top_k or self.settings.top_k)
        top_k = max(1, min(top_k, 10))
        mode = mode or self.settings.default_mode
        if mode not in VALID_MODES:
            raise ValueError(f"지원하지 않는 검색 모드입니다: {mode}")

        # 1) 프롬프트 인젝션 / 시스템 유출 차단
        injection = check_injection(question)
        if injection.blocked:
            latency_ms = (time.perf_counter() - t0) * 1000
            self.metrics.record(mode, "prompt_injection", latency_ms, blocked=True, abstained=False)
            return {
                "question": question,
                "answer": refusal_message("prompt_injection"),
                "mode": mode,
                "provider": self.provider.name,
                "reason": "prompt_injection",
                "abstained": False,
                "blocked": True,
                "citations": [],
                "retrieval": {"hits": [], "top_score": 0.0, "coverage": 0.0, "latency_ms": 0.0},
                "guardrail": {"injection": injection.to_dict(), "evidence": None},
                "latency_ms": round(latency_ms, 3),
            }

        # 2) 하이브리드 검색
        t_ret = time.perf_counter()
        hits = self.retriever.search(question, top_k=top_k, mode=mode)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        # 3) 근거 게이트 (근거 부족·범위 밖·수치 불일치 거절)
        evidence = evaluate_evidence(
            question,
            hits,
            mode,
            min_score=self.settings.min_score,
            min_coverage=self.settings.min_coverage,
        )
        if evidence.abstain:
            latency_ms = (time.perf_counter() - t0) * 1000
            self.metrics.record(mode, evidence.reason or "insufficient_evidence", latency_ms, blocked=False, abstained=True)
            return {
                "question": question,
                "answer": refusal_message(evidence.reason or "insufficient_evidence", evidence),
                "mode": mode,
                "provider": self.provider.name,
                "reason": evidence.reason,
                "abstained": True,
                "blocked": False,
                "citations": [],
                "retrieval": {
                    "hits": [h.to_dict() for h in hits],
                    "top_score": round(evidence.top_score, 6),
                    "coverage": evidence.coverage,
                    "latency_ms": round(retrieval_ms, 3),
                },
                "guardrail": {"injection": injection.to_dict(), "evidence": evidence.to_dict()},
                "latency_ms": round(latency_ms, 3),
            }

        # 4) 생성 (LLM 프로바이더 실패·가드레일 위반 시 로컬 생성기로 폴백)
        contexts = [h.chunk for h in hits[:2]]
        provider_used = self.provider.name
        answer = ""
        if isinstance(self.provider, LocalGroundedGenerator):
            answer = self.provider.generate(question, contexts)
        else:
            try:
                answer = self.provider.generate(question, contexts)
            except LLMProviderError:
                answer = ""
                provider_used = "local-grounded (llm error fallback)"
            if answer:
                out_check = validate_output(answer, self.known_labels)
                if not out_check.ok:
                    answer = ""
                    provider_used = "local-grounded (citation guardrail fallback)"
            if not answer:
                answer = LocalGroundedGenerator().generate(question, contexts)

        # 5) 출력 인용 검증
        out_check = validate_output(answer, self.known_labels)
        if not out_check.ok and provider_used.startswith("local-grounded") and not out_check.has_citation:
            # 로컬 생성기에서도 인용이 없으면 안전하게 거절
            latency_ms = (time.perf_counter() - t0) * 1000
            self.metrics.record(mode, "insufficient_evidence", latency_ms, blocked=False, abstained=True)
            return {
                "question": question,
                "answer": refusal_message("insufficient_evidence"),
                "mode": mode,
                "provider": provider_used,
                "reason": "insufficient_evidence",
                "abstained": True,
                "blocked": False,
                "citations": [],
                "retrieval": {
                    "hits": [h.to_dict() for h in hits],
                    "top_score": round(evidence.top_score, 6),
                    "coverage": evidence.coverage,
                    "latency_ms": round(retrieval_ms, 3),
                },
                "guardrail": {
                    "injection": injection.to_dict(),
                    "evidence": evidence.to_dict(),
                    "output": out_check.to_dict(),
                },
                "latency_ms": round(latency_ms, 3),
            }

        citations = self._resolve_citations(answer, hits)
        latency_ms = (time.perf_counter() - t0) * 1000
        self.metrics.record(mode, "answered", latency_ms, blocked=False, abstained=False)
        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "provider": provider_used,
            "reason": "answered",
            "abstained": False,
            "blocked": False,
            "citations": citations,
            "retrieval": {
                "hits": [h.to_dict() for h in hits],
                "top_score": round(evidence.top_score, 6),
                "coverage": evidence.coverage,
                "latency_ms": round(retrieval_ms, 3),
            },
            "guardrail": {
                "injection": injection.to_dict(),
                "evidence": evidence.to_dict(),
                "output": out_check.to_dict(),
            },
            "latency_ms": round(latency_ms, 3),
        }

    # ------------------------------------------------------------------
    def health(self) -> dict:
        stats = self.ingest_stats()
        return {
            "status": "ok",
            "version": VERSION,
            "index_ready": self.retriever is not None and len(self.chunks) > 0,
            "provider": self.provider.name,
            "retrieval_mode": self.settings.default_mode,
            "document_count": stats["document_count"],
            "chunk_count": stats["chunk_count"],
            "article_count": stats["article_count"],
            "ingested_at": self.ingested_at,
        }

    def metrics_snapshot(self) -> dict:
        stats = self.ingest_stats()
        snap = self.metrics.snapshot()
        snap.update(
            {
                "version": VERSION,
                "provider": self.provider.name,
                "document_count": stats["document_count"],
                "chunk_count": stats["chunk_count"],
                "index": stats["index"],
            }
        )
        return snap
