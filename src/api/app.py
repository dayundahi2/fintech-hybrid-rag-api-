"""FastAPI 서버: /, /health, /ask, /ingest, /metrics"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import Settings
from ..rag.pipeline import VERSION, RAGPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


class AskRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "정기예금을 중간에 깨면 이자율이 어떻게 되나요?",
                "top_k": 5,
                "mode": "hybrid_rerank",
            }
        }
    )
    question: str = Field(..., min_length=1, max_length=500, description="약관에 대해 묻는 자연어 질문")
    top_k: int = Field(5, ge=1, le=10, description="검색할 조항 수")
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = Field(
        "hybrid_rerank", description="검색 모드"
    )


class CitationModel(BaseModel):
    citation_label: str
    doc_id: str
    doc_title: str
    article_no: str
    section: str
    text: str
    part: int = 1
    parts: int = 1
    retrieval_score: float


class HitModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    doc_title: str
    article_no: str
    section: str
    citation_label: str
    part: int = 1
    parts: int = 1
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rerank_features: dict | None = None
    text: str


class RetrievalModel(BaseModel):
    hits: list[HitModel]
    top_score: float
    coverage: float
    latency_ms: float


class GuardrailModel(BaseModel):
    injection: dict | None = None
    evidence: dict | None = None
    output: dict | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    provider: str
    reason: str
    abstained: bool
    blocked: bool
    citations: list[CitationModel]
    retrieval: RetrievalModel
    guardrail: GuardrailModel
    latency_ms: float


class IngestResponse(BaseModel):
    status: str
    message: str
    document_count: int
    chunk_count: int
    article_count: int
    total_chars: int
    avg_chunk_chars: float
    ingest_elapsed_ms: float | None = None
    ingested_at: str | None = None
    index: dict


def create_app(pipeline: RAGPipeline | None = None, corpus_dir: str | Path | None = None) -> FastAPI:
    holder: dict[str, RAGPipeline | None] = {"pipeline": pipeline}
    lock = threading.Lock()

    def get_pipeline() -> RAGPipeline:
        if holder["pipeline"] is None:
            with lock:
                if holder["pipeline"] is None:
                    settings = Settings.from_env(corpus_dir)
                    holder["pipeline"] = RAGPipeline(corpus_dir=corpus_dir, settings=settings)
        return holder["pipeline"]  # type: ignore[return-value]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        get_pipeline()
        yield

    app = FastAPI(
        title="금융 약관 하이브리드 RAG API",
        description=(
            "BM25 + 벡터(TF-IDF) + RRF + 리랭킹 기반 금융 약관 질의응답 API. "
            "모든 답변에 [문서명 제N조] 출처를 인용하고, 근거가 없거나 프롬프트 인젝션인 경우 거절·차단합니다."
        ),
        version=VERSION,
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        if INDEX_HTML.exists():
            return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>금융 약관 하이브리드 RAG API</h1><p>GET /health, POST /ask</p>")

    @app.get("/health", tags=["system"], summary="서버·인덱스 상태")
    def health() -> dict:
        return get_pipeline().health()

    @app.post("/ask", response_model=AskResponse, tags=["rag"], summary="약관 질의응답")
    def ask(req: AskRequest) -> dict:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="질문이 비어 있습니다.")
        try:
            return get_pipeline().ask(question, top_k=req.top_k, mode=req.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest", response_model=IngestResponse, tags=["system"], summary="코퍼스 재적재 및 인덱스 재구축")
    def ingest() -> dict:
        stats = get_pipeline().ingest()
        return {
            "status": "ok",
            "message": "코퍼스를 다시 읽고 검색 인덱스를 재구축했습니다.",
            "document_count": stats["document_count"],
            "chunk_count": stats["chunk_count"],
            "article_count": stats["article_count"],
            "total_chars": stats["total_chars"],
            "avg_chunk_chars": stats["avg_chunk_chars"],
            "ingest_elapsed_ms": stats["ingest_elapsed_ms"],
            "ingested_at": stats["ingested_at"],
            "index": stats["index"],
        }

    @app.get("/metrics", tags=["system"], summary="요청 처리 지표")
    def metrics() -> dict:
        return get_pipeline().metrics_snapshot()

    return app


app = create_app()
