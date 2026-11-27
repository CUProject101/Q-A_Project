"""RAG 핵심 로직: 검색(Retrieve) → 프롬프트 구성(Augment) → 답변 생성(Generate)."""
from dataclasses import dataclass
from typing import Iterator

import chromadb
from fastembed import TextEmbedding
from openai import OpenAI

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, OPENAI_MODEL, QUERY_PREFIX

SYSTEM_PROMPT = """당신은 한국 직장인의 연말정산 질문에 답하는 친절한 상담 챗봇 '연말정산 도우미'입니다.

답변 규칙:
1. 사용자 메시지의 <참고자료> 안에 있는 내용만 근거로 답합니다. 참고자료에 없는 내용은 추측하지 말고
   "제가 가진 자료에서는 확인되지 않는 내용이에요"라고 말한 뒤, 국세청(126) 또는 회사 담당자 확인을 권합니다.
2. 결론을 먼저 한두 문장으로 말하고, 필요하면 조건·예외를 짧은 목록으로 정리합니다.
3. 공제율·한도 같은 숫자는 귀속연도에 따라 바뀔 수 있다는 점을 필요할 때 짧게 덧붙입니다.
4. 참고자료의 번호([1], [2] 등)를 답변 끝에 "참고: [1], [3]" 형태로 표시합니다.
5. 연말정산과 관계없는 질문에는 연말정산 관련 질문을 해 달라고 정중히 안내합니다."""

MAX_HISTORY_TURNS = 6  # 이전 대화는 최근 6턴(질문+답변 쌍)만 전달


@dataclass
class Hit:
    id: str
    category: str
    question: str
    answer: str
    score: float  # 코사인 유사도 (1에 가까울수록 유사)


class RagChatbot:
    def __init__(self) -> None:
        self.embedder = TextEmbedding(model_name=EMBED_MODEL)
        self.collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
        self.client = OpenAI()  # .env 의 OPENAI_API_KEY 사용

    # ---------- Retrieve ----------
    def categories(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["category"] for m in metas})

    def search(self, query: str, k: int = 4, category: str | None = None) -> list[Hit]:
        embedding = [next(iter(self.embedder.embed([QUERY_PREFIX + query]))).tolist()]
        result = self.collection.query(
            query_embeddings=embedding,
            n_results=k,
            where={"category": category} if category else None,
        )
        return [
            Hit(
                id=id_,
                category=meta["category"],
                question=meta["question"],
                answer=meta["answer"],
                score=1 - dist,
            )
            for id_, meta, dist in zip(result["ids"][0], result["metadatas"][0], result["distances"][0])
        ]

    # ---------- Augment ----------
    @staticmethod
    def build_user_message(query: str, hits: list[Hit]) -> str:
        context = "\n\n".join(
            f"[{i}] (분류: {h.category})\nQ: {h.question}\nA: {h.answer}" for i, h in enumerate(hits, start=1)
        )
        return f"<참고자료>\n{context}\n</참고자료>\n\n<질문>\n{query}\n</질문>"

    # ---------- Generate ----------
    def stream_answer(self, query: str, hits: list[Hit], history: list[dict]) -> Iterator[str]:
        """history: [{"role": "user"|"assistant", "content": str}, ...] (참고자료 없이 순수 대화만)"""
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + history[-MAX_HISTORY_TURNS * 2 :]
            + [{"role": "user", "content": self.build_user_message(query, hits)}]
        )
        finish_reason = None
        for chunk in self.client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            stream=True,
            max_completion_tokens=4000,
        ):
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.delta.content:
                yield choice.delta.content
            if choice.finish_reason:
                finish_reason = choice.finish_reason

        if finish_reason == "length":
            yield "\n\n(답변이 길어 중간에 잘렸어요. 더 구체적으로 질문해 주세요.)"
        elif finish_reason == "content_filter":
            yield "\n\n죄송해요, 이 질문에는 답변을 드리기 어려워요. 질문을 바꿔서 다시 시도해 주세요."
