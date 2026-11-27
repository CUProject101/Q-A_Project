# 🧾 연말정산 도우미 — RAG 기반 Q&A 챗봇

생성형 AI(OpenAI GPT)로 **연말정산 가상 Q&A 데이터**를 만들고, 이를 임베딩해 벡터 DB에 저장한 뒤
**RAG(Retrieval-Augmented Generation)** 방식으로 답변하는 로컬 웹 챗봇입니다.

> ⚠️ 이 프로젝트의 Q&A 데이터는 학습용으로 **AI가 생성한 가상 데이터**입니다. 실제 세무 판단에는 국세청 자료를 확인하세요.

## 주요 기능

- 💬 **채팅 UI** (Streamlit): 대화 기록 유지, 답변을 실시간 스트리밍으로 출력
- 🔎 **의미 기반 검색**: 한국어 임베딩 모델 + ChromaDB로 질문과 비슷한 Q&A Top-k 검색
- 📚 **출처 표시**: 답변에 참고한 Q&A와 유사도 점수를 펼쳐 볼 수 있음
- 🛡️ **환각 억제**: 참고자료에 없는 내용은 "확인되지 않는다"고 답하도록 프롬프트 설계
- 🗂️ **카테고리 필터 / Top-k 조절**: 사이드바에서 검색 범위 조정
- 💡 **추천 질문**: 검색된 다른 Q&A를 "이런 질문도 있어요" 버튼으로 제시

## 아키텍처

```
 [1] 데이터 생성                     [2] 인덱싱
 generate_qna.py ──► qna.jsonl ──► build_index.py ──► ChromaDB (chroma_db/)
   (OpenAI API)                (multilingual-e5 임베딩)        │
                                                               │ Top-k 검색
 [3] 챗봇                                                      ▼
 사용자 질문 ──► 질문 임베딩 ──► 유사 Q&A 검색 ──► 프롬프트 구성 ──► GPT ──► 답변 + 출처
                                                    (참고자료 + 질문 + 이전 대화)
```

| 구성 요소 | 사용 기술 |
|---|---|
| UI | Streamlit |
| LLM | OpenAI API (`gpt-5.6-sol`, openai Python SDK) |
| 임베딩 | `intfloat/multilingual-e5-large` (fastembed/ONNX, PyTorch 없이 로컬 CPU 실행) |
| 벡터 DB | ChromaDB (로컬 파일) |

## 폴더 구조

```
├── app/
│   ├── config.py          # 공통 설정 (.env 로드)
│   ├── rag.py             # 검색 → 프롬프트 구성 → 답변 생성
│   └── main.py            # Streamlit UI
├── scripts/
│   ├── generate_qna.py    # GPT로 가상 Q&A 생성
│   └── build_index.py     # 임베딩 후 ChromaDB 저장
├── data/qna.jsonl         # 생성된 Q&A 데이터
├── .env.example           # 환경변수 템플릿 (실제 키는 .env 에만)
└── requirements.txt
```

## 데이터

10개 카테고리, 카테고리당 약 20개(총 약 200개)의 Q&A를 생성합니다.

`기본 개념·일정` · `간소화 서비스·제출서류` · `인적공제` · `신용카드 등 사용액` · `의료비` · `교육비` · `월세·주택자금` · `연금저축·IRP` · `보험료·기부금` · `맞벌이·중도퇴사·이직`

```json
{"id": "med-001", "category": "의료비", "question": "부모님 병원비도 공제되나요?", "answer": "...", "keywords": ["의료비", "부양가족"]}
```

## 실행 방법

### 1. 환경 준비 (Python 3.10 이상)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. API Key 설정

```bash
cp .env.example .env     # Windows: copy .env.example .env
```

`.env` 파일을 열어 `OPENAI_API_KEY` 에 본인 키를 넣습니다. (키는 https://platform.openai.com/api-keys 에서 발급)

### 3. 데이터 생성 → 인덱싱 → 실행

```bash
python scripts/generate_qna.py     # data/qna.jsonl 생성 (이미 있으면 생략 가능)
python scripts/build_index.py      # chroma_db/ 생성 (처음 실행 시 임베딩 모델 다운로드)
streamlit run app/main.py          # http://localhost:8501 접속
```

## 트러블슈팅

**Windows에서 `build_index.py` 실행 중 아무 메시지 없이 종료되거나 `access violation` 이 발생하는 경우**
Visual C++ 재배포 패키지가 오래된 경우(14.40 미만)입니다. 최신 버전을 설치한 뒤 다시 실행하세요.
https://aka.ms/vs/17/release/vc_redist.x64.exe

## 보안

- API Key는 `.env` 에만 저장하며, `.env` 는 `.gitignore` 로 저장소에서 제외됩니다.
- 저장소에는 키 이름만 적힌 `.env.example` 만 포함됩니다.
