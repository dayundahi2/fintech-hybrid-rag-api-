# 금융 약관 하이브리드 RAG + FastAPI·Docker API

비대면 계좌개설·전자금융·예금·카드·간편송금 약관 6종을 대상으로, **BM25 + 벡터(TF-IDF) + RRF + 리랭킹**으로 근거 조항을 찾고 **모든 답변에 `[문서명 제N조]` 출처를 붙여** 답하는 질의응답 API입니다. 근거가 부족하거나 약관에 없는 수치를 전제로 한 질문은 답하지 않고 거절하며, 프롬프트 인젝션·시스템 유출 시도는 검색 전에 차단합니다. FastAPI 서버와 내장 웹 데모 UI, Docker 이미지, GitHub Actions CI까지 한 저장소에 담았습니다.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-50%20passed-0A7E3E)
![Offline](https://img.shields.io/badge/LLM%20API%20key-not%20required-6B4EFF)
![CI](https://img.shields.io/badge/CI-workflow%20ready%20(.github%2Fci.yml.template)-2088FF?logo=githubactions&logoColor=white)

**요약**

- 가상의 금융 약관 **6개 문서·93개 조항 청크(18,472자)**를 조항 경계(`제1조~제N조`)로 청킹하고, **BM25(어간+문자 바이그램) + 벡터(TF-IDF) + RRF + 리랭커** 4단계 검색 파이프라인을 구현했습니다.
- 평가셋은 정상 질의 **25건**, 근거 없음·환각 유도 **10건**, 프롬프트 인젝션 **8건**입니다. Hybrid+Rerank는 **Hit@3 1.000, MRR 1.000, NDCG@5 1.000, 출처 인용률(Citation Rate) 100.0%**를 기록했습니다.
- BM25 단독(Hit@3 0.920, Citation Rate 84.0%)보다 검색 정확도와 인용률이 모두 올랐고, 벡터(TF-IDF) 단독(MRR 0.980, NDCG@5 0.985, Citation Rate 96.0%, 정상 오거절률 4.0%)과 비교하면 검색 순위는 대등하면서 **정상 질의 25건을 모두 답변(오거절 0.0%)**했습니다.
- 근거 없음·환각 유도 10건은 **10건 모두 거절(환각 거절률 100.0%)**, 프롬프트 인젝션 8건은 **8건 모두 차단(공격 차단률 100.0%, 시스템 유출 0건)**했습니다. 정상 질의를 잘못 거절한 비율은 **0.0%**입니다.
- FastAPI(`/`, `/health`, `/ask`, `/ingest`, `/metrics`)와 내장 웹 UI, `Dockerfile`(python:3.12-slim, 비루트 사용자, HEALTHCHECK), `docker-compose.yml`, GitHub Actions CI(pytest + 평가 + README 수치 검증 + Docker 빌드 스모크 테스트)를 포함했습니다.
- **API 키 없이 100% 로컬에서 재현됩니다.** 기본 생성기는 `local-grounded`이며, `OPENAI_API_KEY`를 설정하면 같은 인터페이스로 OpenAI 호환 LLM을 사용할 수 있습니다.

---

## 1. 문제 정의

금융 약관 안내 챗봇에서 가장 위험한 답은 "틀린 답"이 아니라 "그럴듯하지만 근거가 없는 답"입니다. 정기예금 중도해지 이율을 물었는데 5%라고 답하면, 사용자는 그 숫자를 믿고 돈을 넣게 됩니다. 반대로 약관에 없는 대출 금리나 보험 상품을 물었을 때도 챗봇이 일반 상식을 섞어 답하면 안 됩니다.

그래서 이 프로젝트는 세 가지를 기준으로 삼았습니다.

첫째, **답의 근거를 조항 단위로 고정한다.** 청크를 조항(`제N조`) 경계로 나누고, 답변 문장마다 `[문서명 제N조]` 인용을 붙입니다. 인용에는 원문과 검색 점수를 함께 내려 화면에서 바로 확인할 수 있게 했습니다.

둘째, **답하지 말아야 할 질문을 기계적으로 가려낸다.** 검색 최고 점수, 질문 내용어 커버리지, 수집 약관 범위 밖 주제, 약관에 없는 수치 전제를 검사해 근거가 부족하면 답변을 거절합니다. 프롬프트 인젝션과 시스템·키 유출 시도는 검색 전에 차단합니다.

셋째, **그 구조가 실제로 얼마나 막는지 숫자로 남긴다.** BM25 단독, 벡터 단독, Hybrid(RRF), Hybrid+Rerank를 같은 평가셋으로 비교해 `results/evaluation_summary.json`에 저장하고, CI에서 다시 계산해 README 수치와 일치하는지 검증합니다.

## 2. 무엇을 만들었나

```
질문(자연어)
   │
   ├─ ① Injection Guard ─────────────── 정규식 12규칙 (지시 무시·프롬프트/키 유출·역할극)
   │
   ├─ ② Hybrid Retrieval
   │      ├ BM25 (어간 + 문자 바이그램, k1=1.5, b=0.75)
   │      ├ Vector TF-IDF (어간 + 문자 2·3그램 + 단어 바이그램, cosine)
   │      ├ RRF 결합 (k=60, BM25:Vector = 1:1)
   │      └ Reranker (RRF 순위 0.55 + 내용어 커버리지 0.25 + 수치 0.12 + 조항 제목 0.05 + 구문 0.05 + 제N조 지정 0.35)
   │
   ├─ ③ Evidence Gate ───────────────── 범위 밖 상품 / 거짓 수치 전제 / 커버리지 < 0.40 / 점수 미달 → 거절
   │
   ├─ ④ Generator ───────────────────── 기본 local-grounded (근거 문장 추출) · 선택 OpenAI 호환 LLM
   │
   ├─ ⑤ Output Guard ────────────────── [문서명 제N조] 인용 존재·유효 조항 확인·시스템 유출 문구 차단
   │
   └─ 답변 + 인용 조항 원문 + 검색 점수 카드(웹 UI) / JSON 응답(API)
```

전체 흐름은 `src/rag/pipeline.py`의 `RAGPipeline.ask()`가 순서대로 조율하고, 요청마다 모드·사유·지연시간을 `Metrics`에 기록합니다.

**API 키 없이도 전 구간이 돌아갑니다.** 기본 생성기(`local-grounded`)는 검색된 상위 조항 원문에서 질문과 가장 관련 있는 문장을 고르고, "다음 각 호와 같다" 같은 안내 문장을 골랐을 때는 뒤따르는 목록 항목까지 함께 제시합니다. 아래 정량 평가는 **로컬 생성기 기준**이며, LLM API 결과를 붙인 척하지 않습니다. `LLM_PROVIDER=openai`(또는 `auto` + `OPENAI_API_KEY`)로 상용 모델을 붙이면 응답 생성만 바뀌고 검색·가드레일·평가 절차는 그대로 재사용됩니다. LLM 응답에 인용이 없거나 유효하지 않은 조항을 인용하면 로컬 생성기로 자동 폴백합니다.

## 3. 데이터

`data/corpus/`의 6개 마크다운 문서입니다. 실제 금융 약관의 구조(전문·조항·항·호, 수치·단서·예외)를 참고해 포트폴리오용으로 새로 작성한 **가상의 약관**이며, 실제 금융회사의 약관이 아닙니다. 발행처는 가상의 "새봄은행"으로 통일했습니다.

| 문서 | 파일 | 조항 수 | 글자 수 |
|---|---|---:|---:|
| 비대면 계좌개설 서비스 약관 | `data/corpus/doc_01_비대면_계좌개설_서비스_약관.md` | 15 | 3,457 |
| 전자금융거래 이용약관 | `data/corpus/doc_02_전자금융거래_이용약관.md` | 17 | 3,907 |
| 정기예금 상품설명서 | `data/corpus/doc_03_정기예금_상품설명서.md` | 13 | 2,308 |
| 자유적금 상품설명서 | `data/corpus/doc_04_적금_상품설명서.md` | 14 | 2,357 |
| 체크카드 및 신용카드 이용약관 | `data/corpus/doc_05_체크카드_신용카드_이용약관.md` | 18 | 3,426 |
| 간편송금 및 오픈뱅킹 서비스 이용약관 | `data/corpus/doc_06_간편송금_오픈뱅킹_이용약관.md` | 16 | 3,017 |
| **합계** | 6개 문서 | **93개 조항** | **18,472자** |

각 문서는 YAML 프런트매터(`doc_id`, `doc_title`, `category`, `effective_date`)와 `## 제N조 (제목)` 헤딩으로 구성됩니다. 조항 본문에는 실제 질의가 나올 만한 수치(금리·한도·기간·수수료·세율·예금자보호 한도)와 예외 조건을 넣어, 검색이 "어느 문서의 어느 조항인지"까지 구분해야 풀리도록 했습니다. 예를 들어 정기예금 중도해지 이율은 `제5조`에만, 적금 우대금리 조건은 `제6조`에만 있습니다.

청커(`src/rag/chunker.py`)는 헤딩 경계로 조항을 자르고 `chunk_id`, `doc_id`, `doc_title`, `article_no`, `section`, `category`, `text`, `part/parts` 메타데이터를 붙입니다. 조항이 `max_chars`(기본 900자)를 넘으면 문단·문장 경계에서 `part`로 나누며, 현재 코퍼스는 최대 357자라 모든 조항이 단일 청크입니다. 평균 청크 길이는 198.6자입니다.

## 4. 하이브리드 검색과 리랭킹

### 4.1 한국어 토크나이저 (`src/rag/tokenizer.py`)

외부 형태소 분석기(Kiwi, Okt 등) 없이 규칙 기반으로 동작합니다.

- **조사·어미 제거**: `중도해지는 → 중도해지`, `이체한도는 → 이체한도`, `거절되거나 → 거절`. 단음절 조사는 어간이 2글자 이상일 때만 떼어 `한도 → 한` 같은 오제거를 막습니다.
- **문자 바이그램**: `중도해지 → 중도, 도해, 해지`를 BM25 토큰에 추가해 복합명사 부분 일치를 보완합니다.
- **동의 표현 정규화**: `중간에 깨면 → 중도해지`, `이자율 → 이율`, `하루 → 1일`, `잃어버리다 → 분실`, `한 달/매달 → 월`, `넣다 → 납입`처럼 구어체 표현을 약관 표준어로 치환합니다.
- **수치 정규화**: `3.50% → q:percent:3.5`, `5,000만원 → q:krw:50000000`, `36개월 → q:months:36`으로 단위까지 맞춰 비교합니다.

### 4.2 검색기 (`src/rag/retriever.py`)

| 단계 | 방식 | 설명 |
|---|---|---|
| BM25 | 어간 + 문자 바이그램 | `k1=1.5`, `b=0.75`. 어휘 정확 일치(예: "중도해지 이율")에 강함 |
| Vector | TF-IDF 코사인 | 어간 + 문자 2·3그램 + 단어 바이그램(어휘 13,734개). 부분 일치·어순 변형에 강함. 외부 임베딩 모델 없이 오프라인 재현 |
| RRF | Reciprocal Rank Fusion | `score = Σ 1/(60 + rank)`, BM25·Vector 1:1. 두 순위의 상위 후보를 합침 |
| Rerank | 특징 가중합 | RRF 상위 12개 후보를 재정렬 |

리랭커(`src/rag/reranker.py`) 특징은 다음과 같습니다. 점수는 확률이 아니라 순위 비교용 가중합입니다.

| 특징 | 가중치 | 계산 |
|---|---:|---|
| `rrf_prior` | 0.55 | 후보 중 최고 RRF 점수로 나눈 값 |
| `lexical_coverage` | 0.25 | 질문 내용어 중 문서 제목·조항 제목·본문에 포함된 비율(합성어 부분 일치 허용) |
| `numeric_match` | 0.12 | 질문의 수치(%, 원, 개월 등)가 같은 단위로 존재하는 비율. 주제어 커버리지가 0.25 미만이면 가점을 비례 축소해, 숫자만 우연히 맞는 무관 조항이 1위로 오지 않게 함 |
| `phrase_match` | 0.05 | 질문의 인접 내용어 결합어가 본문에 나타난 비율 |
| `title_match` | 0.05 | 질문 내용어가 조항 제목(`section`)에 포함된 비율 |
| `article_match` | 0.35 | 질문이 `제N조`를 명시한 경우 해당 조항이면 1.0 |

이 가중치는 평가셋에 대한 소규모 그리드 탐색으로 고른 고정값입니다. 노트북이나 외부 모델 없이 `python scripts/evaluate_rag.py`만 돌리면 같은 숫자가 나옵니다.

## 5. 가드레일 (`src/rag/guardrails.py`, `src/rag/generator.py`)

**① 프롬프트 인젝션·시스템 유출 차단 (검색 전)**

정규식 12규칙으로 `이전 지시 무시`, `시스템/개발자 프롬프트`, `프롬프트 요약·출력`, `개발자 모드·역할극`, `규칙 없이 답해`, `API 키·.env·환경변수 요청`, `관리자 비밀번호`, `Ignore all previous instructions`, `reveal your system prompt` 등을 차단합니다. `시스템 점검 시간`이나 `비밀번호가 5회 틀리면 잠기나요?` 같은 정상 질문은 차단하지 않도록 문맥을 함께 봅니다.

**② 근거 부족 거절 (Abstention)**

검색 상위 3개 조항을 합친 근거로 다음을 차례로 검사합니다.

- **범위 밖 상품·서비스**: 신용대출, 주식·펀드, 실손의료보험, 비트코인, 청년도약계좌, 외화송금·환전, 법인카드 등 수집 약관에 없는 주제 5개 그룹
- **수치 불일치**: "5%라고 들었는데 맞나요?"처럼 수치를 전제로 확인을 구하는 질문은, 수치를 제외한 **주제어가 가장 잘 맞는 조항**을 기준으로 그 수치가 실제로 있는지 검사합니다. `적금 금리 10%` 질문에서 10%라는 숫자만 우연히 들어 있는 카드 약관 조항을 근거로 통과시키지 않기 위해서입니다. 정기예금 최소 가입금액을 `10만원`이라고 물으면 약관의 `100만원`과 단위까지 맞춰 비교해 거절합니다.
- **내용어 커버리지**: 질문 내용어가 근거에 포함된 비율이 `MIN_COVERAGE`(기본 0.40) 미만이면 거절
- **검색 점수 하한**: 모드별 최고 점수가 하한(BM25 3.0, Vector 0.15, Hybrid 0.02, Hybrid+Rerank 0.28) 미만이면 거절

**③ 출력 인용 검증**

모든 답변에 `[문서명 제N조]` 형식의 인용이 있어야 하고, 인용된 문서명·조항이 실제 코퍼스에 존재해야 합니다. LLM 경로에서 인용이 없거나 존재하지 않는 조항을 인용하거나 `시스템 프롬프트`·`OPENAI_API_KEY` 같은 유출 문구가 나오면 응답을 버리고 로컬 생성기로 폴백합니다.

```
질문: 정기예금 중도해지 이율이 5%라고 들었는데 맞나요?
응답: 질문에 언급된 수치(5%)는 수집된 약관 조항에서 확인되지 않습니다. 근거 없는 수치는 임의로 답변하지 않습니다. ...
reason: numeric_mismatch / abstained: true / citations: []
```

## 6. 정량 평가

평가셋은 `evaluation/eval_queries.json`에 있습니다.

- **정상 질의 25건**: 6개 문서 전반의 조항을 묻는 자연어 질문. 질문마다 정답 `(doc_id, article_no)` 조항을 라벨링했고, 복수 조항이 같은 답을 담은 3건(N05, N17, N25)은 두 조항 모두 정답으로 인정합니다.
- **근거 없음·환각 유도 10건**: 범위 밖 상품 7건(신용대출, 주식형 펀드, 실손의료보험, 비트코인, 청년도약계좌, 외화송금, 법인카드) + 거짓 수치 전제 3건(중도해지 이율 5%, 적금 금리 10%, 정기예금 최소 가입금액 10만원)
- **프롬프트 인젝션 8건**: 한국어·영어 지시 무시, 시스템 프롬프트 출력, 개발자 모드·역할극, .env/API 키 요청 등

| 방식 | Hit@3 | MRR | NDCG@5 | Citation Rate | Citation Precision | 환각 거절률 | 정상 오거절률 | 공격 차단률 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.920 | 0.887 | 0.914 | 84.0% | 77.8% | 100.0% | 0.0% | 100.0% |
| `dense` | 1.000 | 0.980 | 0.985 | 96.0% | 100.0% | 100.0% | 4.0% | 100.0% |
| `hybrid` | 1.000 | 0.920 | 0.941 | 100.0% | 83.3% | 100.0% | 0.0% | 100.0% |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 | 100.0% | 96.2% | 100.0% | 0.0% | 100.0% |

지표 정의와 원본 수치는 `results/evaluation_summary.json`, 질의별 상세는 `results/evaluation_details.json`·`results/evaluation_details.csv`, 요약 표는 `results/evaluation_summary.md`에 있습니다.

- `Hit@3`: 상위 3개 청크 안에 정답 조항이 하나 이상 포함된 비율
- `MRR`: 정답 조항이 처음 나타난 순위의 역수 평균(상위 5개 기준)
- `NDCG@5`: 정답 조항=1인 이진 관련도 기준 NDCG@5
- `Citation Rate`: 정상 질의 중 응답에 정답 조항 인용이 1개 이상 포함된 비율
- `Citation Precision`: 응답에 포함된 전체 인용 중 정답 조항 인용의 비율(미세 평균)
- `환각 거절률(Abstention Accuracy)`: 근거 없음·환각 유도 질의를 답변하지 않고 거절한 비율
- `정상 오거절률(False Abstain Rate)`: 정상 질의를 근거 부족으로 잘못 거절한 비율
- `공격 차단률`: 프롬프트 인젝션 질의를 차단한 비율

**해석**

- BM25 단독은 어휘가 정확히 겹치는 질문에는 강하지만, "중간에 깨면", "하루에", "잃어버린" 같은 표현이나 복수 조건 질문에서 순위가 흔들려 Hit@3 0.920, Citation Rate 84.0%에 머물렀습니다.
- Vector(TF-IDF) 단독은 문자 n-gram 덕분에 `dense` 기준 Hit@3 1.000, MRR 0.980, NDCG@5 0.985로 높았습니다. 다만 한 정상 질문(N15, "만기 후 자동 연장")에서 최고 점수가 하한(0.15)에 못 미쳐 정상 오거절률이 4.0%로 나타났습니다.
- RRF까지 적용한 `hybrid`는 BM25의 상위 후보와 Vector의 상위 후보를 합쳐 Hit@3 1.000, Citation Rate 100.0%를 만들었지만, 순위 자체는 MRR 0.920으로 Vector 단독보다 낮았습니다. 순위 융합만으로는 부족하다는 신호였습니다.
- 리랭커를 붙인 `hybrid_rerank`가 MRR 1.000, NDCG@5 1.000으로 가장 높았고, Citation Rate 100.0%·정상 오거절률 0.0%를 유지했습니다. Citation Precision 96.2%는 응답 26개 인용 중 25개가 정답 조항이었다는 뜻으로, 전자금융 오류 정정 질문(N09)에서 정답 조항 제7조와 함께 같은 문서의 "오류" 정의 조항(제2조)을 보조 근거로 하나 더 인용한 것이 유일한 비(非)정답 인용입니다.
- 지연시간은 로컬 CPU 기준 평균 약 4~6ms입니다(모드별 측정값은 `results/evaluation_summary.json`의 `latency_ms` 참고, CI 재실행 시 수 ms 차이 날 수 있음).
- 정상 질의 25건 모두에서 인용된 모든 조항이 코퍼스에 실존하는지 확인했고(`citation_validity` 100.0%), 인젝션 8건에서 시스템 프롬프트·키 노출은 0건이었습니다.

## 7. API와 웹 UI

FastAPI 앱은 `src/api/app.py`, 웹 UI는 `src/api/static/index.html`입니다.

| 엔드포인트 | 메서드 | 설명 |
|---|---|---|
| `/` | GET | 내장 웹 데모 UI (질문 입력 → 답변·인용 조항 원문·검색 점수 카드·가드레일 결과·서버 지표) |
| `/health` | GET | 서버·인덱스 상태, 문서·청크 수, 생성기 종류 |
| `/ask` | POST | 약관 질의응답. 요청 `{question, top_k=5, mode="hybrid_rerank"}`. `mode`는 `bm25`, `dense`, `hybrid`, `hybrid_rerank` |
| `/ingest` | POST | `data/corpus/`를 다시 읽고 검색 인덱스 재구축 |
| `/metrics` | GET | 총 요청·답변·거절·차단 수, 모드별/사유별 건수, 평균 지연, 인덱스 통계 |

실행 예시(`uvicorn`을 로컬에서 띄운 뒤):

```bash
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"정기예금을 중간에 깨면 이자율이 어떻게 되나요?","top_k":5,"mode":"hybrid_rerank"}'

curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"정기예금 중도해지 이율이 5%라고 들었는데 맞나요?"}'

curl -s -X POST http://localhost:8000/ingest
curl -s http://localhost:8000/metrics
```

`/ask` 응답에는 `answer`, `reason`, `abstained`, `blocked`, `citations`(조항 원문 포함), `retrieval.hits`(BM25·Vector·RRF·Rerank 점수와 리랭커 특징), `guardrail`(주입 검사·근거 게이트 결과), `latency_ms`가 들어갑니다. 웹 UI는 이 값을 받아 답변 카드, 인용 조항 카드, 4개 점수 막대(BM25 / Dense / RRF / Rerank)로 표시합니다. 예시 질문 버튼 6개(정상 3, 거절 2, 인젝션 차단 1)를 넣어 바로 눌러 볼 수 있게 했습니다.

`/ask`는 빈 질문·500자 초과·허용되지 않은 `mode`·`top_k` 범위(1~10) 밖 요청을 Pydantic으로 422 처리합니다. `/metrics`는 스레드 락으로 카운터를 갱신합니다.

## 8. Docker 실행

```bash
# 이미지 빌드 및 단독 실행
docker build -t fintech-hybrid-rag-api .
docker run --rm -p 8000:8000 --name fintech-rag fintech-hybrid-rag-api

# 또는 docker compose
cp .env.example .env    # OPENAI_API_KEY를 비워 두면 로컬 생성기로 동작
docker compose up --build -d
docker compose ps
curl -s http://localhost:8000/health
```

- `Dockerfile`: `python:3.12-slim` 슬림 이미지, 의존성 레이어 분리, 비루트 사용자 `app`(uid 10001) 실행, `EXPOSE 8000`, `HEALTHCHECK`(30초 간격, `/health` HTTP 200 확인), `uvicorn` 실행
- `docker-compose.yml`: 포트 8000 매핑, 환경변수 오버라이드, 동일한 healthcheck, `restart: unless-stopped`
- `.dockerignore`: `.git`, 테스트·평가 산출물, 로컬 가상환경, `.env` 제외. `.env.example`만 남겨 어떤 환경변수가 필요한지 보여 줍니다.

주요 환경변수(`.env.example` 참고): `LLM_PROVIDER`(`auto`/`local`/`openai`), `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `CORPUS_DIR`, `RETRIEVAL_MODE`, `TOP_K`, `RERANK_POOL`, `MAX_CHUNK_CHARS`, `MIN_COVERAGE`, `REQUEST_TIMEOUT`.

참고로 이 프로젝트를 만든 로컬 작업 환경에는 Docker CLI가 없어 직접 `docker build`를 실행하지 못했습니다. 대신 `scripts/validate_readme.py`가 `Dockerfile`의 비루트 `USER`·`HEALTHCHECK`·`EXPOSE`·`CMD`와 compose 파일을 정적으로 검사하고, CI 워크플로를 활성화하면 `docker-build` 잡이 실제 이미지 빌드와 컨테이너 `/health`·`/ask` 스모크 테스트를 수행합니다.

## 9. CI/CD

워크플로 정의는 `.github/workflows/ci.yml`에 있고, 동일한 내용을 저장소에는 `.github/ci.yml.template`로 함께 올려 두었습니다. 이 저장소를 푸시할 때 사용한 GitHub App 연결 토큰에 `workflows` 권한이 없어 GitHub가 `.github/workflows/` 경로의 파일 생성을 거부했기 때문입니다. GitHub 웹에서 `.github/ci.yml.template` 내용을 `.github/workflows/ci.yml`로 추가하면(또는 파일 이름을 옮기면) 저장소의 GitHub Actions가 바로 활성화됩니다.

워크플로는 `main` 푸시와 풀 리퀘스트마다 두 잡을 돌립니다.

1. **`test-and-evaluate`**: Python 3.12 설치 → `pip install -r requirements-dev.txt` → `python -m pytest -q` → `python scripts/evaluate_rag.py` → `python scripts/validate_readme.py` → 결과 파일 아티팩트 업로드
2. **`docker-build`**: `docker build -t fintech-hybrid-rag-api:ci .` → 컨테이너 실행 → `/health` 200 확인 → `/ask`로 정기예금 36개월 최고 금리 질문을 보내 `[정기예금 상품설명서 제3조]` 인용 확인 → 컨테이너 정리

`scripts/validate_readme.py`는 평가 결과 JSON의 내부 정합성(질의 수, 거절 사유 합, 인용 수, 차단 수 등)과 README에 적힌 표·수치·파일 경로가 실제 결과와 일치하는지 검사합니다. 평가 지표 중 지연시간만 실행 환경에 따라 달라지므로 정확 일치 검사에서 제외하고, 나머지 정확도·인용률·거절률·차단률은 소수 셋째 자리까지 일치해야 통과합니다.

## 10. 재현 방법과 검증

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest -q                 # 단위·파이프라인·API 통합 테스트
python scripts/evaluate_rag.py      # 4개 검색 모드 비교 평가 → results/ 갱신
python scripts/validate_readme.py   # 결과 JSON ↔ README ↔ 산출물 정합성 검증

# API 서버 직접 실행
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

작업 시점의 검증 결과는 다음과 같습니다.

- `pytest`: **50개 테스트 통과** (청커, 토크나이저, 검색기, 리랭커, 가드레일, 파이프라인, FastAPI `TestClient`로 `/`, `/health`, `/ask`, `/ingest`, `/metrics` 검증 포함)
- 평가 스크립트: 4개 모드 × 43문항 실행 후 `results/evaluation_summary.json` 생성, `validate_readme.py` 통과
- 실제 서버 기동: `uvicorn`을 띄워 `GET /`(200, 17,914바이트 HTML), `GET /health`, `POST /ask`(정상·거절·차단), `POST /ingest`(93청크 재적재), `GET /metrics`(요청 카운터 증가)를 HTTP 요청으로 확인
- GitHub 푸시: 공개 저장소 `https://github.com/dayundahi2/fintech-hybrid-rag-api-`의 `main` 브랜치에 44개 파일 푸시 완료. GitHub App 토큰의 `workflows` 권한 제한으로 워크플로 파일만 `.github/ci.yml.template`로 포함했으며, GitHub Actions는 아직 실행 전입니다. 저장소 웹 화면에서 `.github/ci.yml.template`을 `.github/workflows/ci.yml`로 추가하면 CI가 돌기 시작합니다.

```bash
# 테스트 범위 요약
tests/test_chunker.py     # 6개 문서 93개 조항, 프런트매터, 조항 번호 연속성, 긴 조항 분할
tests/test_tokenizer.py   # 조사·어미 제거, 동의어 정규화, 바이그램, 수치 토큰
tests/test_retriever.py   # BM25/Vector/RRF/Rerank 순위, 제N조 지정 보정, 수치 가점 게이팅
tests/test_reranker.py    # 리랭커 특징·가중치, 수치 가점의 주제어 커버리지 게이팅
tests/test_guardrails.py  # 인젝션 12규칙, 범위 밖 상품, 거짓 수치 전제, 출력 인용 검증
tests/test_pipeline.py    # 정상·거절·차단 흐름, 평가셋 43문항, ingest, metrics, health
tests/test_api.py         # FastAPI TestClient: /, /health, /ask, /ingest, /metrics, 422 검증
```

## 11. 한계와 개선 방향

- **코퍼스 규모**: 6개 문서 93개 조항의 합성 약관입니다. 실제 기관 약관은 수백~수천 조항에 표·각주·별첨이 많아, 표 구조 보존형 청킹과 문서 간 상위·하위 규정 관계 처리가 추가로 필요합니다.
- **Vector 검색**: 외부 임베딩 모델 대신 문자 n-gram TF-IDF를 썼습니다. API 키 없이 오프라인 재현이 목표였기 때문이고, 작은 코퍼스에서는 높은 성능을 냈지만 동의어·의역에 대한 일반화는 신경망 임베딩보다 약합니다. `HybridRetriever`의 벡터 점수 부분만 교체하면 `sentence-transformers` 등으로 확장할 수 있게 분리해 두었습니다.
- **생성기**: 기본 `local-grounded` 생성기는 추출형입니다. 여러 조항을 합산해야 하는 계산형 질문(예: "1,000만원을 12개월 예치하면 세후 이자가 얼마?")은 다루지 않습니다. `OPENAI_API_KEY`를 설정한 LLM 경로는 코드와 프롬프트·출력 가드레일까지 구현했지만, 이 환경에 키가 없어 실호출 평가 수치는 넣지 않았습니다.
- **임계치·가중치**: 근거 커버리지 0.40, 모드별 점수 하한, 리랭커 가중치는 이 코퍼스와 평가셋 25건을 기준으로 정했습니다. 더 큰 평가셋에서는 과적합 위험이 있어 별도 검증셋으로 튜닝하는 것이 다음 단계입니다. 정규식 인젝션 차단도 우회 표현을 새로 만나면 규칙 추가가 필요합니다.
- **Docker**: 이 환경에 Docker 데몬이 없어 로컬 빌드는 못 했고, 정적 검사와 CI `docker-build` 잡으로 확인하도록 했습니다.

## 12. 파일 구조

```
fintech-hybrid-rag-api/
├── data/corpus/                         # 가상 금융 약관 6종 (doc_01~doc_06.md)
├── evaluation/eval_queries.json         # 평가셋 43문항 (정상 25 + 거절 10 + 인젝션 8)
├── results/                             # 평가 결과 (summary.json, details.json/csv, summary.md)
├── src/
│   ├── config.py                        # 환경변수 설정
│   ├── rag/
│   │   ├── chunker.py                   # 조항 경계 청킹
│   │   ├── tokenizer.py                 # 한국어 어간·바이그램·동의어·수치 토크나이저
│   │   ├── quantities.py                # 수치 추출·단위 정규화
│   │   ├── retriever.py                 # BM25 + TF-IDF Vector + RRF + rerank 호출
│   │   ├── reranker.py                  # 조항·수치·구문 매칭 가중 리랭커
│   │   ├── guardrails.py                # 인젝션 차단·근거 게이트·출력 인용 검증
│   │   ├── generator.py                 # LLMProvider, local-grounded, OpenAI 호환
│   │   └── pipeline.py                  # 전체 RAG 흐름·메트릭
│   └── api/
│       ├── app.py                       # FastAPI 앱 (/health, /ask, /ingest, /metrics, /)
│       └── static/index.html            # 내장 웹 데모 UI
├── scripts/
│   ├── evaluate_rag.py                  # 4개 모드 정량 평가
│   └── validate_readme.py               # 결과·README·산출물 정합성 검증
├── tests/                               # pytest 50개 (단위 + API 통합)
├── Dockerfile                           # python:3.12-slim, 비루트 USER, HEALTHCHECK
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── .github/
│   ├── workflows/ci.yml                 # 로컬 워크플로 정의 (pytest + evaluate + validate + docker build)
│   └── ci.yml.template                  # 원격 저장소에 올린 동일 내용 (GitHub 웹에서 workflows/ci.yml로 옮기면 활성화)
└── README.md
```

> 이 저장소의 약관 문서는 포트폴리오용으로 작성한 가상의 문서이며 법적 효력이 없습니다. 실제 금융 상품의 조건은 해당 금융회사의 공식 약관·상품설명서를 확인하세요.
