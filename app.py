"""
app.py
──────────────────────────────────────────────────────────────────────────────
CrediTrust Customer Complaint Insights – Streamlit Application

Features
────────
  • Chat interface with conversation history
  • Token-by-token streaming of LLM responses
  • Expandable retrieved-source context per answer
  • Sidebar: conversation clear + product filter quick-links
"""

import streamlit as st
from dotenv import load_dotenv
from src.rag_pipeline import RAGPipeline

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CrediTrust Complaint Insights",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Overall background */
    .stApp { background-color: #0f1117; }

    /* Chat message bubbles */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 6px 12px;
        margin-bottom: 6px;
    }

    /* Source expander styling */
    .stExpander { border: 1px solid #2a2d3e !important; border-radius: 8px; }
    .stExpander summary { font-weight: 600; color: #a0aec0; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b27; }

    /* Metric cards */
    [data-testid="stMetric"] { background-color: #1e2235; border-radius: 10px; padding: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state init ────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "messages": [],       # list of {role, content, source_docs?}
        "question_count": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Cache the heavy pipeline ──────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading AI engine…")
def _load_pipeline():
    return RAGPipeline(vector_store_dir="vector_store")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/000000/bank-cards.png",
        width=64,
    )
    st.title("CrediTrust AI")
    st.caption("Complaint Intelligence Platform")
    st.markdown("---")

    st.subheader("📋 Quick Prompts")
    quick_prompts = [
        "Why are customers unhappy with Credit Cards?",
        "What are the top issues with Personal Loans?",
        "Are there fraud concerns in Money Transfers?",
        "Why are Savings Accounts being closed unexpectedly?",
        "How does customer service response compare across products?",
    ]
    for qp in quick_prompts:
        if st.button(qp, key=f"qp_{qp[:20]}", use_container_width=True):
            st.session_state["pending_prompt"] = qp

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Questions", st.session_state.question_count)
    with col2:
        st.metric("Products", "4")

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.session_state.question_count = 0
        st.rerun()

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown(
    "## 💳 CrediTrust Complaint Insights",
)
st.markdown(
    "Ask questions about customer complaint patterns across **Credit Cards**, "
    "**Personal Loans**, **Savings Accounts**, and **Money Transfers**. "
    "The AI grounds every answer in real complaint narratives."
)
st.markdown("---")

# ── Load pipeline ─────────────────────────────────────────────────────────────
try:
    pipeline = _load_pipeline()
except Exception as e:
    st.error(
        f"❌ Failed to load the RAG pipeline.\n\n"
        f"Make sure you have built the vector store by running:\n"
        f"```bash\npython src/task1_eda.py\npython src/data_processing.py\n```\n\n"
        f"Error detail: `{e}`"
    )
    st.stop()

# ── Render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("source_docs"):
            with st.expander(f"📄 View {len(msg['source_docs'])} Retrieved Sources"):
                for i, doc in enumerate(msg["source_docs"], 1):
                    product = doc.metadata.get("product_category", "Unknown")
                    cid = doc.metadata.get("complaint_id", "N/A")
                    chunk = doc.metadata.get("chunk_index", 0)
                    st.markdown(
                        f"**Source {i}** — Product: `{product}` | "
                        f"Complaint ID: `{cid}` | Chunk: `{chunk}`"
                    )
                    st.info(doc.page_content)

# ── Handle quick-prompt button click ─────────────────────────────────────────
pending = st.session_state.pop("pending_prompt", None)

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask a question about customer complaints…") or pending

if user_input:
    # Store and display the user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.question_count += 1

    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream the assistant response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            token_gen, source_docs = pipeline.stream_answer(user_input)

            # ── Token-by-token streaming ──────────────────────────────────────
            for token in token_gen:
                full_response += token
                placeholder.markdown(full_response + "▌")   # blinking cursor

            placeholder.markdown(full_response)   # final, without cursor

            # ── Show sources ──────────────────────────────────────────────────
            if source_docs:
                with st.expander(f"📄 View {len(source_docs)} Retrieved Sources"):
                    for i, doc in enumerate(source_docs, 1):
                        product = doc.metadata.get("product_category", "Unknown")
                        cid = doc.metadata.get("complaint_id", "N/A")
                        chunk = doc.metadata.get("chunk_index", 0)
                        st.markdown(
                            f"**Source {i}** — Product: `{product}` | "
                            f"Complaint ID: `{cid}` | Chunk: `{chunk}`"
                        )
                        st.info(doc.page_content)
            else:
                st.warning(
                    "⚠️ No matching complaints found in the vector store for this query."
                )

        except Exception as e:
            full_response = f"❌ An error occurred: {e}"
            placeholder.markdown(full_response)
            source_docs = []

    # Persist to session state
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "source_docs": source_docs,
        }
    )
