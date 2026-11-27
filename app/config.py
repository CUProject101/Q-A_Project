"""프로젝트 공통 설정. 비밀 값은 .env 에서만 읽는다."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# OpenAI 채팅 모델. 키는 .env 의 OPENAI_API_KEY 에서 SDK가 자동으로 읽는다.
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-sol")

# fastembed(ONNX) 지원 다국어 모델. PyTorch 없이 로컬 CPU에서 동작한다 (API 비용 없음).
# e5 계열은 검색 질문에 "query: ", 저장 문서에 "passage: " 접두어를 붙여야 성능이 제대로 나온다.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-large")
_IS_E5 = "e5" in EMBED_MODEL.lower()
QUERY_PREFIX = "query: " if _IS_E5 else ""
PASSAGE_PREFIX = "passage: " if _IS_E5 else ""

DATA_PATH = ROOT / "data" / "qna.jsonl"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "yearend_tax_qna"
