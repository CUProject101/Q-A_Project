"""data/qna.jsonl 을 임베딩해서 로컬 ChromaDB(chroma_db/)에 저장한다.

사용법:
    python scripts/build_index.py
"""
import json
import sys
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from config import CHROMA_DIR, COLLECTION_NAME, DATA_PATH, EMBED_MODEL, PASSAGE_PREFIX  # noqa: E402


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"{DATA_PATH} 가 없습니다. 먼저 scripts/generate_qna.py 를 실행하세요.")

    records = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Q&A {len(records)}개 로드")

    # 질문 + 답변을 함께 임베딩해야 다르게 표현된 질문도 잘 찾는다
    documents = [f"질문: {r['question']}\n답변: {r['answer']}" for r in records]

    print(f"임베딩 모델 로드: {EMBED_MODEL}")
    model = TextEmbedding(model_name=EMBED_MODEL)
    embeddings = [e.tolist() for e in model.embed([PASSAGE_PREFIX + d for d in documents], batch_size=16)]

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)  # 재실행 시 깨끗하게 다시 생성
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    collection.add(
        ids=[r["id"] for r in records],
        embeddings=embeddings,
        documents=documents,
        metadatas=[
            {
                "category": r["category"],
                "question": r["question"],
                "answer": r["answer"],
                "keywords": ", ".join(r.get("keywords", [])),
            }
            for r in records
        ],
    )
    print(f"완료: {collection.count()}개를 {CHROMA_DIR} 에 저장했습니다.")


if __name__ == "__main__":
    main()
