from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import create_app  # noqa: E402
from src.config import Settings  # noqa: E402
from src.rag.generator import LocalGroundedGenerator  # noqa: E402
from src.rag.pipeline import RAGPipeline  # noqa: E402

CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_FILE = PROJECT_ROOT / "evaluation" / "eval_queries.json"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return CORPUS_DIR


@pytest.fixture(scope="session")
def eval_dataset() -> dict:
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


@pytest.fixture()
def pipeline(corpus_dir: Path) -> RAGPipeline:
    settings = Settings.from_env(corpus_dir)
    return RAGPipeline(corpus_dir=corpus_dir, settings=settings, provider=LocalGroundedGenerator())


@pytest.fixture()
def client(pipeline: RAGPipeline):
    from fastapi.testclient import TestClient

    app = create_app(pipeline=pipeline)
    with TestClient(app) as c:
        yield c
