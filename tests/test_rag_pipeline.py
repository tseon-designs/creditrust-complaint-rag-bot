"""
tests/test_rag_pipeline.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for src/rag_pipeline.py (Task 3 – RAG engine logic).

All heavy dependencies (ChromaDB, Gemini, HuggingFace, sentence-transformers,
LangChain) are stubbed at the top so tests run with only pytest installed.
"""

import sys
from unittest.mock import MagicMock

# ── Stub ALL heavy packages before any project imports ────────────────────────
_STUBS = [
    "chromadb", "chromadb.config",
    "sentence_transformers",
    "langchain", "langchain.text_splitter",
    "langchain_core", "langchain_core.documents",
    "langchain_core.prompts", "langchain_core.runnables",
    "langchain_core.output_parsers",
    "langchain_chroma",
    "langchain_huggingface",
    "langchain_community",
    "langchain_google_genai",
    "transformers",
]
for _mod in _STUBS:
    sys.modules.setdefault(_mod, MagicMock())

# Provide a real Document-like class (langchain_core is mocked)
class Document:
    """Minimal Document replacement for testing."""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}

# Inject into the mocked langchain_core.documents
sys.modules["langchain_core.documents"].Document = Document

# Also fix PromptTemplate.from_template to return a useful object
class _FakePrompt:
    def format(self, **kwargs):
        return str(kwargs)

_FakePromptTemplate = MagicMock()
_FakePromptTemplate.from_template.return_value = _FakePrompt()
sys.modules["langchain_core.prompts"].PromptTemplate = _FakePromptTemplate

# ── Now safe to import ────────────────────────────────────────────────────────
import pytest


# ── Helper: build a RAGPipeline with all parts mocked ────────────────────────

def _make_mock_pipeline():
    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.vector_store_dir = "vector_store"

    fake_docs = [
        Document(
            page_content="Customer complained about hidden fees on credit card statement.",
            metadata={"complaint_id": "C001", "product_category": "Credit Card", "chunk_index": 0, "total_chunks": 2},
        ),
        Document(
            page_content="Unauthorized charge appeared on statement with no explanation.",
            metadata={"complaint_id": "C002", "product_category": "Credit Card", "chunk_index": 1, "total_chunks": 1},
        ),
    ]

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = fake_docs
    pipeline.retriever = mock_retriever

    # Mock LLM with streaming support
    chunk_a = MagicMock(); chunk_a.content = "Hidden fees "
    chunk_b = MagicMock(); chunk_b.content = "are the main complaint."
    mock_llm = MagicMock()
    mock_llm.stream.return_value = iter([chunk_a, chunk_b])
    pipeline.llm = mock_llm

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Hidden fees are the main complaint."
    pipeline.qa_chain = mock_chain

    return pipeline, fake_docs


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRAGPipeline:
    def setup_method(self):
        self.pipeline, self.fake_docs = _make_mock_pipeline()

    def test_get_answer_returns_string(self):
        """get_answer_and_sources must return a non-empty string."""
        answer, _ = self.pipeline.get_answer_and_sources("Why are credit cards bad?")
        assert isinstance(answer, str) and len(answer) > 0

    def test_get_answer_returns_correct_doc_count(self):
        """get_answer_and_sources must return the same docs the retriever yielded."""
        _, docs = self.pipeline.get_answer_and_sources("Hidden fees?")
        assert len(docs) == 2

    def test_docs_have_required_metadata_fields(self):
        """Every retrieved doc must have the three mandatory metadata keys."""
        _, docs = self.pipeline.get_answer_and_sources("Fees?")
        for doc in docs:
            assert "complaint_id" in doc.metadata
            assert "product_category" in doc.metadata
            assert "chunk_index" in doc.metadata

    def test_stream_answer_yields_tokens(self):
        """stream_answer must yield at least one non-empty string token."""
        token_gen, _ = self.pipeline.stream_answer("Any issues?")
        tokens = list(token_gen)
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)

    def test_stream_answer_returns_docs(self):
        """stream_answer must also return source documents."""
        _, docs = self.pipeline.stream_answer("Any issues?")
        assert isinstance(docs, list) and len(docs) == 2

    def test_uninitialised_pipeline_returns_error_message(self):
        """When qa_chain is None, must return a user-friendly error, not raise."""
        self.pipeline.qa_chain = None
        answer, docs = self.pipeline.get_answer_and_sources("Any question?")
        assert any(kw in answer.lower() for kw in ("not initialised", "pipeline", "vector store"))
        assert docs == []

    def test_uninitialised_stream_returns_error_generator(self):
        """When qa_chain is None, stream_answer generator must yield an error string."""
        self.pipeline.qa_chain = None
        token_gen, docs = self.pipeline.stream_answer("Any?")
        combined = "".join(list(token_gen)).lower()
        assert any(kw in combined for kw in ("not initialised", "pipeline"))
        assert docs == []

    def test_retriever_called_with_exact_question(self):
        """The retriever must be invoked with the exact user question."""
        q = "What causes Money Transfer fraud?"
        self.pipeline.get_answer_and_sources(q)
        self.pipeline.retriever.invoke.assert_called_once_with(q)

    def test_chain_invoked_with_question(self):
        """The QA chain must be invoked with the user's question."""
        q = "Why are savings accounts frozen?"
        self.pipeline.get_answer_and_sources(q)
        self.pipeline.qa_chain.invoke.assert_called_once_with(q)
