# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CORPUS_DIR=/app/data/corpus \
    RETRIEVAL_MODE=hybrid_rerank \
    LLM_PROVIDER=auto

WORKDIR /app

# 비루트 사용자 생성
RUN groupadd --system app && useradd --system --gid app --uid 10001 --create-home app

# 의존성 먼저 설치해 레이어 캐시를 활용
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드와 가상 약관 코퍼스만 복사
COPY --chown=app:app src ./src
COPY --chown=app:app data ./data

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).getcode() == 200 else 1)"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
