"""
app.py
──────────────────────────────────────────────────────────────────────────────
CrediTrust Customer Complaint Insights – Streamlit Application

Modes
─────
  • LIVE mode  : Loads the real RAG pipeline (needs vector_store/ built first)
  • DEMO mode  : Runs with mock data so the UI can be developed/tested any time

The app automatically detects which mode to use and shows a friendly banner.
"""

from __future__ import annotations

import os
import random
import time
from typing import Generator

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be very first Streamlit call)
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="CrediTrust Complaint Insights",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "CrediTrust AI – Complaint Intelligence Platform powered by RAG",
    },
)

# ═══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0b0f1a 0%, #111827 60%, #0d1520 100%); }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1623 0%, #141d2b 100%);
        border-right: 1px solid #1e2a3a;
    }

    /* ── Header gradient text ── */
    .gradient-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0;
    }
    .subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-top: 2px;
    }

    /* ── Demo mode banner ── */
    .demo-banner {
        background: linear-gradient(90deg, #1e3a5f, #1a2e4a);
        border: 1px solid #2563eb40;
        border-left: 3px solid #3b82f6;
        border-radius: 8px;
        padding: 10px 16px;
        font-size: 0.85rem;
        color: #93c5fd;
        margin-bottom: 16px;
    }

    /* ── Chat bubbles ── */
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 4px 8px;
        margin-bottom: 8px;
        animation: fadeSlideIn 0.25s ease-out;
    }
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Source cards ── */
    .source-card {
        background: #131d2e;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
        font-size: 0.85rem;
        line-height: 1.55;
    }
    .source-card .badge {
        display: inline-block;
        background: #1e40af22;
        border: 1px solid #3b82f650;
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 0.75rem;
        color: #60a5fa;
        margin-right: 6px;
        font-weight: 600;
    }
    .source-card .text {
        color: #94a3b8;
        margin-top: 8px;
        border-top: 1px solid #1e2a3a;
        padding-top: 8px;
    }

    /* ── Quick prompt buttons ── */
    [data-testid="stSidebar"] .stButton > button {
        background: #131d2e;
        border: 1px solid #1e3a5f;
        color: #93c5fd;
        border-radius: 8px;
        font-size: 0.78rem;
        text-align: left;
        padding: 6px 10px;
        transition: all 0.2s ease;
        width: 100%;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #1e2d44;
        border-color: #3b82f6;
        color: #bfdbfe;
        box-shadow: 0 0 8px #3b82f620;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: #0f1929;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 10px 14px;
    }
    [data-testid="stMetricLabel"]  { color: #64748b !important; font-size: 0.75rem !important; }
    [data-testid="stMetricValue"]  { color: #e2e8f0 !important; font-size: 1.4rem !important; }

    /* ── Expander ── */
    .stExpander { border: 1px solid #1e3a5f !important; border-radius: 10px !important; }
    .stExpander summary { color: #60a5fa !important; font-weight: 600; font-size: 0.88rem; }

    /* ── Divider ── */
    hr { border-color: #1e2a3a !important; }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        background: #0f1929 !important;
        border: 1px solid #1e3a5f !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    /* ── Product pills ── */
    .product-pill {
        display: inline-block;
        background: #1e3a5f33;
        border: 1px solid #2563eb50;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.75rem;
        color: #93c5fd;
        margin: 2px;
        font-weight: 500;
    }

    /* ── Stats bar ── */
    .stats-bar {
        background: #0f1929;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 12px 18px;
        display: flex;
        gap: 24px;
        font-size: 0.8rem;
        color: #64748b;
        margin-bottom: 16px;
    }
    .stats-bar span { color: #93c5fd; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  MOCK DATA  (used in DEMO mode)
# ═══════════════════════════════════════════════════════════════════════════════

MOCK_RESPONSES = {
    "credit card": {
        "answer": (
            "Based on the retrieved complaint narratives, customers are predominantly "
            "unhappy with **Credit Cards** due to the following issues:\n\n"
            "- **Fraudulent charges**: Many complaints describe unauthorized transactions "
            "that were not reversed quickly enough. Customers report being held liable for "
            "charges they did not make.\n"
            "- **High interest rates**: Several narratives mention sudden APR increases with "
            "minimal notice, pushing balances higher than expected.\n"
            "- **Poor dispute resolution**: Customers frequently report that disputes are "
            "closed prematurely without adequate investigation.\n"
            "- **Credit limit reductions**: Without warning or explanation, limits were "
            "lowered, negatively impacting credit utilization scores.\n\n"
            "> *Analysis grounded in 5 retrieved complaint excerpts from the database.*"
        ),
        "sources": [
            {
                "product": "Credit Card",
                "id": "CC-2024-10293",
                "chunk": 0,
                "text": "my credit card was charged for purchases i never made. i contacted the bank three times but they kept closing my dispute without explanation. the charges totaled over 1200 dollars and i am still waiting for a resolution after 6 months.",
            },
            {
                "product": "Credit Card",
                "id": "CC-2024-08821",
                "chunk": 1,
                "text": "the bank raised my apr from 19 to 29 percent with only two weeks notice. i have been a loyal customer for 8 years and have never missed a payment. this feels completely unjustified and is causing real financial hardship.",
            },
            {
                "product": "Credit Card",
                "id": "CC-2024-11034",
                "chunk": 0,
                "text": "my credit limit was reduced from 8000 to 2500 without any warning. this caused my credit utilization to skyrocket and my credit score dropped 80 points. no explanation was provided in the letter i received.",
            },
        ],
    },
    "personal loan": {
        "answer": (
            "Complaints related to **Personal Loans** reveal several recurring pain points:\n\n"
            "- **Predatory interest rates**: Borrowers frequently mention rates far above "
            "what was disclosed during the application process.\n"
            "- **Prepayment penalties**: Customers report being charged excessive fees when "
            "attempting to pay off their loans early.\n"
            "- **Servicing errors**: Many narratives describe misapplied payments and "
            "incorrect balance reporting to credit bureaus.\n"
            "- **Denied modification requests**: Customers facing hardship report being "
            "denied loan modifications without clear reasoning.\n\n"
            "> *Analysis grounded in 5 retrieved complaint excerpts from the database.*"
        ),
        "sources": [
            {
                "product": "Personal Loan",
                "id": "PL-2024-33201",
                "chunk": 0,
                "text": "i was told my interest rate would be 12 percent but when i received my loan documents it was 24 percent. i tried to cancel but was told the funds had already been disbursed. i feel completely deceived by this lender.",
            },
            {
                "product": "Personal Loan",
                "id": "PL-2024-29876",
                "chunk": 2,
                "text": "i made an extra payment to reduce my principal but the servicer applied it to next months interest instead. i have called four times and each agent gives me a different answer. my account balance is still wrong.",
            },
        ],
    },
    "savings account": {
        "answer": (
            "Narratives around **Savings Accounts** highlight the following concerns:\n\n"
            "- **Unexpected account closures**: The most common complaint is accounts being "
            "closed without notice, often freezing access to funds for days or weeks.\n"
            "- **Hidden fees**: Monthly maintenance fees and minimum balance penalties erode "
            "savings, often without clear disclosure at account opening.\n"
            "- **Interest rate bait-and-switch**: Promotional high-yield rates are lowered "
            "dramatically after 3–6 months, far below what was advertised.\n"
            "- **Difficulty withdrawing funds**: Customers report withdrawal holds and "
            "unexplained account freezes.\n\n"
            "> *Analysis grounded in 5 retrieved complaint excerpts from the database.*"
        ),
        "sources": [
            {
                "product": "Savings Account",
                "id": "SA-2024-77110",
                "chunk": 0,
                "text": "the bank closed my savings account without any warning and mailed a check to an old address. i could not access my money for three weeks. this was my emergency fund and i had bills to pay during this time.",
            },
            {
                "product": "Savings Account",
                "id": "SA-2024-80023",
                "chunk": 1,
                "text": "i opened the account because of a 5 percent apy promotion. after 4 months the rate dropped to 0.5 percent. the fine print said promotional rates could change but no notification was sent to me when the rate dropped.",
            },
        ],
    },
    "money transfer": {
        "answer": (
            "Complaints about **Money Transfers** center on:\n\n"
            "- **Failed or delayed transfers**: Funds sent internationally were held for "
            "weeks without explanation, causing significant distress.\n"
            "- **Hidden exchange rate fees**: Customers report receiving far less than the "
            "displayed exchange rate suggests, with fees buried in small print.\n"
            "- **Fraud and scam enablement**: Several narratives describe money being sent "
            "to fraudulent accounts with no recourse for recovery.\n"
            "- **Poor customer support**: Customers report being unable to reach anyone "
            "when a transfer goes wrong.\n\n"
            "> *Analysis grounded in 5 retrieved complaint excerpts from the database.*"
        ),
        "sources": [
            {
                "product": "Money Transfer",
                "id": "MT-2024-55432",
                "chunk": 0,
                "text": "i sent 2000 dollars to my family overseas and the transfer never arrived. the tracking number shows it was received but the recipient bank says no funds came through. i have been trying to resolve this for two months with no success.",
            },
            {
                "product": "Money Transfer",
                "id": "MT-2024-60011",
                "chunk": 0,
                "text": "the app showed an exchange rate of 1.32 but when i checked my account the actual rate used was 1.18. the difference of 14 cents per dollar adds up to a significant fee that was never disclosed clearly during the transaction.",
            },
        ],
    },
}

FALLBACK_RESPONSE = {
    "answer": (
        "I found several relevant complaint narratives in the database. "
        "Based on the retrieved records, this appears to be a cross-product concern "
        "involving multiple financial product categories. "
        "Common themes include delayed resolution times, unclear fee disclosures, "
        "and difficulties reaching effective customer service representatives.\n\n"
        "For a more specific analysis, try asking about a particular product such as "
        "**Credit Cards**, **Personal Loans**, **Savings Accounts**, or **Money Transfers**."
    ),
    "sources": [
        {
            "product": "Credit Card",
            "id": "CC-2024-10293",
            "chunk": 0,
            "text": "the customer service representative was unable to help resolve my issue and escalated the call three times. each time i had to re-explain the entire situation from the beginning.",
        }
    ],
}

PRODUCT_STATS = {
    "Credit Card": {"count": 34821, "color": "#3b82f6"},
    "Personal Loan": {"count": 12047, "color": "#8b5cf6"},
    "Savings Account": {"count": 8934, "color": "#10b981"},
    "Money Transfer": {"count": 6218, "color": "#f59e0b"},
}


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE LOADER
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="🔄 Loading AI engine…")
def _load_pipeline():
    """Tries to load the real RAG pipeline. Returns None on failure."""
    try:
        from src.rag_pipeline import RAGPipeline
        vector_store_dir = "vector_store"
        if not os.path.exists(vector_store_dir) or not any(
            f for f in os.scandir(vector_store_dir) if f.name != ".keep"
        ):
            return None
        return RAGPipeline(vector_store_dir=vector_store_dir)
    except Exception:
        return None


def _mock_stream(text: str, delay: float = 0.018) -> Generator[str, None, None]:
    """Simulates token-by-token streaming for demo mode."""
    words = text.split(" ")
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")
        time.sleep(delay)


def _get_mock_response(question: str) -> tuple[Generator, list[dict]]:
    """Returns a mock answer + sources based on keywords in the question."""
    q_lower = question.lower()
    for keyword, data in MOCK_RESPONSES.items():
        if keyword in q_lower:
            return _mock_stream(data["answer"]), data["sources"]
    return _mock_stream(FALLBACK_RESPONSE["answer"]), FALLBACK_RESPONSE["sources"]


# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "messages": [],
        "question_count": 0,
        "total_sources_shown": 0,
        "pending_prompt": None,
        "active_product_filter": "All",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

pipeline = _load_pipeline()
IS_DEMO = pipeline is None

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # Logo + title
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
            <span style="font-size:2rem;">💳</span>
            <div>
                <div style="font-size:1.1rem;font-weight:700;color:#e2e8f0;">CrediTrust AI</div>
                <div style="font-size:0.72rem;color:#475569;">Complaint Intelligence Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Mode badge
    if IS_DEMO:
        st.markdown(
            '<div style="display:inline-block;background:#1e3a5f;border:1px solid #3b82f650;'
            'border-radius:20px;padding:2px 10px;font-size:0.7rem;color:#60a5fa;margin-bottom:12px;">'
            '🎭 DEMO MODE</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="display:inline-block;background:#14532d33;border:1px solid #16a34a50;'
            'border-radius:20px;padding:2px 10px;font-size:0.7rem;color:#4ade80;margin-bottom:12px;">'
            '🟢 LIVE MODE</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Quick Prompts ──────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.78rem;font-weight:600;color:#64748b;letter-spacing:0.05em;"
        "text-transform:uppercase;margin-bottom:8px;'>⚡ Quick Prompts</div>",
        unsafe_allow_html=True,
    )

    quick_prompts = [
        ("💳", "Why are customers unhappy with Credit Cards?"),
        ("🏦", "What are the top issues with Personal Loans?"),
        ("💸", "Are there fraud concerns in Money Transfers?"),
        ("🏧", "Why are Savings Accounts being closed unexpectedly?"),
        ("📊", "How does customer service response compare across products?"),
        ("⚠️", "What are the most common billing complaints?"),
    ]

    for icon, qp in quick_prompts:
        if st.button(f"{icon}  {qp}", key=f"qp_{qp[:25]}", use_container_width=True):
            st.session_state["pending_prompt"] = qp

    st.markdown("---")

    # ── Product Filter ──────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.78rem;font-weight:600;color:#64748b;letter-spacing:0.05em;"
        "text-transform:uppercase;margin-bottom:8px;'>🔍 Product Filter</div>",
        unsafe_allow_html=True,
    )
    filter_options = ["All", "Credit Card", "Personal Loan", "Savings Account", "Money Transfer"]
    selected_filter = st.selectbox(
        "Filter results by product",
        filter_options,
        index=filter_options.index(st.session_state.active_product_filter),
        label_visibility="collapsed",
    )
    st.session_state.active_product_filter = selected_filter

    st.markdown("---")

    # ── Stats ──────────────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.78rem;font-weight:600;color:#64748b;letter-spacing:0.05em;"
        "text-transform:uppercase;margin-bottom:8px;'>📈 Dataset Stats</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Questions", st.session_state.question_count)
    with col2:
        st.metric("Products", "4")

    col3, col4 = st.columns(2)
    with col3:
        st.metric("Sources Shown", st.session_state.total_sources_shown)
    with col4:
        total_complaints = sum(d["count"] for d in PRODUCT_STATS.values())
        st.metric("Total Records", f"{total_complaints:,}")

    st.markdown("---")

    # ── Product breakdown ──────────────────────────────────────────────────────
    for product, info in PRODUCT_STATS.items():
        pct = info["count"] / total_complaints * 100
        st.markdown(
            f"""
            <div style="margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;font-size:0.75rem;
                            color:#94a3b8;margin-bottom:3px;">
                    <span>{product}</span>
                    <span style="color:{info['color']};font-weight:600;">{info['count']:,}</span>
                </div>
                <div style="background:#0f1929;border-radius:4px;height:4px;">
                    <div style="background:{info['color']};width:{pct:.0f}%;height:4px;
                                border-radius:4px;transition:width 0.4s ease;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    if st.button("🗑️  Clear Conversation", use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.session_state.question_count = 0
        st.session_state.total_sources_shown = 0
        st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT AREA
# ═══════════════════════════════════════════════════════════════════════════════

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom: 6px;">
        <div class="gradient-title">💳 CrediTrust Complaint Insights</div>
        <div class="subtitle">
            Semantic search over customer complaint narratives — grounded answers, real data.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Product pills
st.markdown(
    """
    <div style="margin-bottom: 16px;">
        <span class="product-pill">💳 Credit Card</span>
        <span class="product-pill">🏦 Personal Loan</span>
        <span class="product-pill">🏧 Savings Account</span>
        <span class="product-pill">💸 Money Transfer</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Demo mode banner
if IS_DEMO:
    st.markdown(
        """
        <div class="demo-banner">
            🎭 <strong>Demo Mode Active</strong> — The vector store hasn't been built yet.
            The AI is responding with illustrative mock answers based on real complaint patterns.
            Run <code>python src/task1_eda.py</code> → <code>python src/data_processing.py</code>
            to enable the live RAG engine.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ── Helper: render source documents ──────────────────────────────────────────

def _render_sources_live(docs: list) -> None:
    """Renders source docs returned by the real RAG pipeline."""
    for i, doc in enumerate(docs, 1):
        product = doc.metadata.get("product_category", "Unknown")
        cid = doc.metadata.get("complaint_id", "N/A")
        chunk = doc.metadata.get("chunk_index", 0)
        # Apply product filter
        if (
            st.session_state.active_product_filter != "All"
            and product != st.session_state.active_product_filter
        ):
            continue
        st.markdown(
            f"""
            <div class="source-card">
                <span class="badge">{product}</span>
                <span class="badge">ID: {cid}</span>
                <span class="badge">Chunk {chunk}</span>
                <div class="text">{doc.page_content}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_sources_mock(docs: list[dict]) -> None:
    """Renders mock source dicts in demo mode."""
    for i, doc in enumerate(docs, 1):
        product = doc.get("product", "Unknown")
        cid = doc.get("id", "N/A")
        chunk = doc.get("chunk", 0)
        text = doc.get("text", "")
        if (
            st.session_state.active_product_filter != "All"
            and product != st.session_state.active_product_filter
        ):
            continue
        st.markdown(
            f"""
            <div class="source-card">
                <span class="badge">{product}</span>
                <span class="badge">ID: {cid}</span>
                <span class="badge">Chunk {chunk}</span>
                <div class="text">{text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Render existing chat history ──────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            source_docs = msg.get("source_docs", [])
            if source_docs:
                label = f"📄 View {len(source_docs)} Retrieved Source{'s' if len(source_docs) != 1 else ''}"
                with st.expander(label):
                    if IS_DEMO:
                        _render_sources_mock(source_docs)
                    else:
                        _render_sources_live(source_docs)
            else:
                st.caption("⚠️ No matching complaints found in the vector store for this query.")

# ── Handle pending quick-prompt ───────────────────────────────────────────────

pending = st.session_state.pop("pending_prompt", None)

# ── Chat input ────────────────────────────────────────────────────────────────

user_input = st.chat_input("Ask a question about customer complaints…") or pending

if user_input:
    # ── Store + display user message ──────────────────────────────────────────
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.question_count += 1

    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Generate assistant response ───────────────────────────────────────────
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        source_docs = []

        try:
            if IS_DEMO:
                # ── DEMO: mock streaming ──────────────────────────────────────
                token_gen, source_docs = _get_mock_response(user_input)
                for token in token_gen:
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)

            else:
                # ── LIVE: real RAG pipeline ───────────────────────────────────
                token_gen, source_docs = pipeline.stream_answer(user_input)
                for token in token_gen:
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)

            # ── Sources expander ──────────────────────────────────────────────
            if source_docs:
                st.session_state.total_sources_shown += len(source_docs)
                label = f"📄 View {len(source_docs)} Retrieved Source{'s' if len(source_docs) != 1 else ''}"
                with st.expander(label, expanded=True):
                    if IS_DEMO:
                        _render_sources_mock(source_docs)
                    else:
                        _render_sources_live(source_docs)
            else:
                st.caption("⚠️ No matching complaints found in the vector store for this query.")

        except Exception as exc:
            full_response = f"❌ An error occurred: {exc}"
            placeholder.markdown(full_response)
            source_docs = []

    # ── Persist to session state ──────────────────────────────────────────────
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "source_docs": source_docs,
        }
    )

    st.rerun()
