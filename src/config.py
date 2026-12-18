"""환경변수 기반 설정."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CORPUS = _PROJECT_ROOT / "data" / "corpus"

DEFAULT_MIN_SCORE = {
    "bm25": 3.0,
    "dense": 0.15,
    "hybrid": 0.02,
    "hybrid_rerank": 0.28,
}


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    corpus_dir: Path = _DEFAULT_CORPUS
    max_chunk_chars: int = 900
    top_k: int = 5
    default_mode: str = "hybrid_rerank"
    rerank_pool: int = 12
    min_coverage: float = 0.40
    min_score: dict = field(default_factory=lambda: dict(DEFAULT_MIN_SCORE))
    llm_provider: str = "auto"  # auto | local | openai
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    request_timeout: float = 30.0
    max_question_chars: int = 500

    @classmethod
    def from_env(cls, corpus_dir: str | Path | None = None) -> "Settings":
        env_corpus = corpus_dir or os.environ.get("CORPUS_DIR")
        return cls(
            corpus_dir=Path(env_corpus).expanduser() if env_corpus else _DEFAULT_CORPUS,
            max_chunk_chars=_int_env("MAX_CHUNK_CHARS", 900),
            top_k=_int_env("TOP_K", 5),
            default_mode=os.environ.get("RETRIEVAL_MODE", "hybrid_rerank"),
            rerank_pool=_int_env("RERANK_POOL", 12),
            min_coverage=_float_env("MIN_COVERAGE", 0.40),
            llm_provider=os.environ.get("LLM_PROVIDER", "auto").lower(),
            openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            request_timeout=_float_env("REQUEST_TIMEOUT", 30.0),
        )
