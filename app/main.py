"""연말정산 Q&A 챗봇 - Streamlit UI

실행:
    streamlit run app/main.py
"""
import openai
import streamlit as st

from config import CHROMA_DIR
from rag import Hit, RagChatbot

st.set_page_config(page_title="연말정산 도우미", page_icon="🧾", layout="centered")

SAMPLE_QUESTIONS = [
    "부모님 병원비도 의료비 공제 받을 수 있나요?",
    "신용카드랑 체크카드 중에 뭘 써야 유리해요?",
    "중간에 퇴사했는데 연말정산은 어떻게 하나요?",
    "월세 세액공제 받으려면 뭐가 필요해요?",
]


@st.cache_resource(show_spinner="임베딩 모델과 벡터 DB를 불러오는 중...")
def load_bot() -> RagChatbot:
    return RagChatbot()


def render_sources(hits: list[Hit]) -> None:
    with st.expander(f"📚 참고한 Q&A {len(hits)}건"):
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**[{i}] {h.question}**  \n`{h.category}` · 유사도 {h.score:.2f}")
            st.caption(h.answer)


# ---------------- 사이드바 ----------------
if not CHROMA_DIR.exists():
    st.error("벡터 DB가 없습니다. `python scripts/build_index.py` 를 먼저 실행하세요.")
    st.stop()

bot = load_bot()

with st.sidebar:
    st.header("⚙️ 검색 설정")
    category = st.selectbox("카테고리 필터", ["전체"] + bot.categories())
    top_k = st.slider("참고할 Q&A 개수 (Top-k)", 1, 8, 4)
    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(
        "⚠️ 이 챗봇은 **가상으로 생성한 Q&A 데이터**를 기반으로 답변합니다. "
        "실제 신고 시에는 국세청 홈택스 또는 126 상담센터에서 확인하세요."
    )

# ---------------- 본문 ----------------
st.title("🧾 연말정산 도우미")
st.caption("연말정산에 대해 궁금한 점을 물어보세요. 관련 Q&A를 찾아 답변해 드려요.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "hits"?}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            render_sources(msg["hits"])

# 첫 화면: 예시 질문 버튼
clicked = None
if not st.session_state.messages:
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 2].button(q, use_container_width=True):
            clicked = q

# 직전 답변의 '이런 질문도 있어요' 버튼에서 넘어온 질문
clicked = clicked or st.session_state.pop("pending_question", None)
query = st.chat_input("예) 맞벌이 부부는 누구 쪽으로 공제를 몰아야 하나요?") or clicked

if query:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        hits = bot.search(query, k=top_k, category=None if category == "전체" else category)
        try:
            answer = st.write_stream(bot.stream_answer(query, hits, history))
        except openai.AuthenticationError:
            st.error("API Key가 올바르지 않습니다. `.env` 의 OPENAI_API_KEY 를 확인하세요.")
            st.stop()
        except openai.RateLimitError as e:
            if getattr(e, "code", None) == "insufficient_quota":
                st.error("OpenAI 크레딧이 부족합니다. platform.openai.com 의 Billing 을 확인하세요.")
            else:
                st.error("요청이 많아 잠시 제한되었어요. 잠시 후 다시 시도해 주세요.")
            st.stop()
        except openai.APIConnectionError:
            st.error("OpenAI API에 연결할 수 없습니다. 인터넷 연결을 확인하세요.")
            st.stop()
        except openai.APIStatusError as e:
            st.error(f"API 오류가 발생했어요 ({e.status_code}): {e.message}")
            st.stop()
        render_sources(hits)

    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
    st.session_state.related = [h.question for h in hits[1:4] if h.question != query]
    st.rerun()

# 마지막 답변 아래: 검색된 다른 Q&A를 추천 질문으로 제시 (추가 API 호출 없음)
if st.session_state.messages and st.session_state.get("related"):
    st.markdown("**💡 이런 질문도 있어요**")
    for q in st.session_state.related:
        if st.button(q, key=f"rel-{q}"):
            st.session_state.pending_question = q
            st.session_state.related = []
            st.rerun()
