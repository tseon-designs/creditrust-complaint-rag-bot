"""
tests/test_rag_pipeline.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for src/rag_pipeline.py (Task 3 – RAG engine logic).
These tests mock heavy dependencies (ChromaDB, LLM) so they run fast in CI.
"""

from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document


# ── Helper: build a pipeline with all heavy parts mocked ─────────────────────

def _make_mock_pipeline():
    """
    Instantiates RAGPipeline with the LLM, vector store, and embeddings
    replaced by lightweight mocks so no GPU or network calls are needed.
    """
    with (
        patch("src.rag_pipeline.HuggingFaceEmbeddings"),
        patch("src.rag_pipeline.Chroma"),
        patch.dict("os.environ", {"GOOGLE_API_KEY": "mock-key"}),
        patch("src.rag_pipeline.ChatGoogleGenerativeAI", create=True),
    ):
        # Import inside the patch context so the module sees the mocked classes
        from src.rag_pipeline import RAGPipeline

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.vector_store_dir = "vector_store"

        # Mock retriever that returns two fake docs
        fake_docs = [
            Document(
                page_content="Customer complained about hidden fees on credit card.",
                metadata={
                    "complaint_id": "123",
                    "product_category": "Credit Card",
                    "chunk_index": 0,
                },
            ),
            Document(
                page_content="Unauthorized charge appeared on my statement.",
                metadata={
                    "complaint_id": "456",
                    "product_category": "Credit Card",
                    "chunk_index": 1,
                },
            ),
        ]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = fake_docs
        pipeline.retriever = mock_retriever

        # Mock LLM
        mock_llm = MagicMock()
        mock_llm.stream.return_value = iter(["Hidden fees ", "are common."])
        pipeline.llm = mock_llm

        # Mock chain
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Hidden fees are the main complaint."
        pipeline.qa_chain = mock_chain

        return pipeline, fake_docs


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRAGPipeline:
    def setup_method(self):
        self.pipeline, self.fake_docs = _make_mock_pipeline()

    def test_get_answer_returns_string(self):
        """get_answer_and_sources must return a non-empty string answer."""
        answer, docs = self.pipeline.get_answer_and_sources("Why are credit cards bad?")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_get_answer_returns_docs(self):
        """get_answer_and_sources must return a list of Document objects."""
        answer, docs = self.pipeline.get_answer_and_sources("Hidden fees?")
        assert isinstance(docs, list)
        assert len(docs) == 2

    def test_docs_have_required_metadata(self):
        """Each retrieved document must contain the mandatory metadata fields."""
        _, docs = self.pipeline.get_answer_and_sources("Fees?")
        for doc in docs:
            assert "complaint_id" in doc.metadata
            assert "product_category" in doc.metadata
            assert "chunk_index" in doc.metadata

    def test_stream_answer_yields_tokens(self):
        """stream_answer generator must yield at least one non-empty token."""
        token_gen, docs = self.pipeline.stream_answer("Any issues?")
        tokens = list(token_gen)
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)

    def test_uninitialised_pipeline_returns_error(self):
        """
        If qa_chain is None (vector store not built), get_answer_and_sources
        should return a user-friendly error message, not raise an exception.
        """
        self.pipeline.qa_chain = None
        answer, docs = self.pipeline.get_answer_and_sources("Any question?")
        assert "not initialised" in answer.lower() or "pipeline" in answer.lower()
        assert docs == []

    def test_retriever_called_with_question(self):
        """The retriever must be invoked with the exact user question."""
        question = "What causes Money Transfer fraud?"
        self.pipeline.get_answer_and_sources(question)
        self.pipeline.retriever.invoke.assert_called_once_with(question)
