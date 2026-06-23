"""
rag_pipeline.py
─────────────────────────────────────────────────────────────────
Core Retrieval-Augmented Generation engine for the CrediTrust
Complaint Insights chatbot.

Architecture
────────────
  1. Embeddings  : sentence-transformers/all-MiniLM-L6-v2  (local, fast)
  2. Vector Store: ChromaDB (persistent on disk at vector_store/)
  3. Retriever   : top-k=5 cosine-similarity search
  4. LLM         : Google Gemini 1.5 Flash (primary)
                   HuggingFaceEndpoint / flan-t5-small (fallback)
"""

import os
from typing import Generator

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# ── Analyst prompt ────────────────────────────────────────────────────────────
ANALYST_PROMPT_TEMPLATE = """You are a senior financial analyst assistant at CrediTrust Financial.
Your ONLY source of truth is the customer complaint excerpts provided below in [CONTEXT].
Rules you MUST follow:
  1. Ground every statement in the retrieved context. Quote or paraphrase complaint text when useful.
  2. If the context does not contain enough information to answer the question, explicitly state:
     "I don't have enough information in the retrieved complaints to answer this accurately."
  3. Never hallucinate facts, statistics, or complaint details that are not present in the context.
  4. Structure your answer clearly. Use bullet points for lists when appropriate.
  5. Keep the response focused and analytical – you are advising internal business teams.

[CONTEXT]
{context}

[QUESTION]
{question}

[ANALYST ANSWER]"""


class RAGPipeline:
    """
    Encapsulates the full RAG pipeline: retrieval → prompt → LLM → answer.
    """

    def __init__(self, vector_store_dir: str = "vector_store"):
        self.vector_store_dir = vector_store_dir
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = self._load_vector_store()
        self.retriever = self._setup_retriever()
        self.llm = self._setup_llm()
        self.qa_chain = self._setup_chain()

    # ── Vector Store ──────────────────────────────────────────────────────────

    def _load_vector_store(self):
        if not os.path.exists(self.vector_store_dir) or not any(
            os.scandir(self.vector_store_dir)
        ):
            print(
                f"[RAGPipeline] Warning: vector store '{self.vector_store_dir}' is "
                "empty or missing. Run src/data_processing.py first."
            )
            return None

        print("[RAGPipeline] Loading ChromaDB vector store…")
        return Chroma(
            collection_name="complaints_collection",
            persist_directory=self.vector_store_dir,
            embedding_function=self.embeddings,
        )

    # ── Retriever ─────────────────────────────────────────────────────────────

    def _setup_retriever(self):
        if not self.vector_store:
            return None
        # Retrieve the top-5 most semantically similar chunks (k=5 as spec'd)
        return self.vector_store.as_retriever(search_kwargs={"k": 5})

    # ── LLM Setup ─────────────────────────────────────────────────────────────

    def _setup_llm(self):
        """
        Priority order:
          1. Google Gemini 1.5 Flash  (GOOGLE_API_KEY in env)
          2. HuggingFace Inference API (HUGGINGFACEHUB_API_TOKEN in env)
          3. Local flan-t5-small       (last resort – slow but works offline)
        """
        google_key = os.environ.get("GOOGLE_API_KEY")
        if google_key:
            print("[RAGPipeline] Using Google Gemini 1.5 Flash…")
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                return ChatGoogleGenerativeAI(
                    model="gemini-1.5-flash",
                    temperature=0.1,
                    google_api_key=google_key,
                )
            except ImportError:
                print("[RAGPipeline] langchain-google-genai not installed. Falling back.")

        hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        if hf_token:
            print("[RAGPipeline] Using HuggingFace Endpoint (Mistral-7B-Instruct)…")
            from langchain_huggingface import HuggingFaceEndpoint
            return HuggingFaceEndpoint(
                repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                temperature=0.1,
                max_new_tokens=512,
                huggingfacehub_api_token=hf_token,
            )

        print("[RAGPipeline] No API key found – using local flan-t5-small (limited quality).")
        from transformers import pipeline as hf_pipeline
        from langchain_huggingface import HuggingFacePipeline
        pipe = hf_pipeline("text2text-generation", model="google/flan-t5-small", max_length=512)
        return HuggingFacePipeline(pipeline=pipe)

    # ── Chain Assembly ────────────────────────────────────────────────────────

    def _setup_chain(self):
        if not self.retriever:
            return None

        prompt = PromptTemplate.from_template(ANALYST_PROMPT_TEMPLATE)

        def format_docs(docs):
            parts = []
            for i, doc in enumerate(docs, 1):
                product = doc.metadata.get("product_category", "Unknown")
                cid = doc.metadata.get("complaint_id", "N/A")
                parts.append(
                    f"[Excerpt {i} | Product: {product} | Complaint ID: {cid}]\n"
                    f"{doc.page_content}"
                )
            return "\n\n---\n\n".join(parts)

        chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    # ── Public Interface ──────────────────────────────────────────────────────

    def get_answer_and_sources(self, question: str) -> tuple[str, list[Document]]:
        """Returns the full answer string and the list of retrieved source documents."""
        if not self.qa_chain:
            return (
                "⚠️ RAG pipeline is not initialised. "
                "Please build the vector store first by running src/data_processing.py.",
                [],
            )
        docs = self.retriever.invoke(question)
        answer = self.qa_chain.invoke(question)
        return answer, docs

    def stream_answer(self, question: str) -> tuple[Generator, list[Document]]:
        """
        Returns a token-by-token streaming generator plus retrieved source docs.
        Enables real-time display in the Streamlit UI.
        """
        if not self.qa_chain:
            def _error_gen():
                yield "⚠️ RAG pipeline is not initialised. Run src/data_processing.py first."
            return _error_gen(), []

        # Retrieve docs first so we can return them immediately
        docs = self.retriever.invoke(question)

        prompt = PromptTemplate.from_template(ANALYST_PROMPT_TEMPLATE)

        def format_docs(docs):
            parts = []
            for i, doc in enumerate(docs, 1):
                product = doc.metadata.get("product_category", "Unknown")
                cid = doc.metadata.get("complaint_id", "N/A")
                parts.append(
                    f"[Excerpt {i} | Product: {product} | Complaint ID: {cid}]\n"
                    f"{doc.page_content}"
                )
            return "\n\n---\n\n".join(parts)

        context_text = format_docs(docs)
        filled_prompt = prompt.format(context=context_text, question=question)

        def token_generator():
            try:
                # Gemini / ChatModel: stream() yields AIMessageChunk objects
                for chunk in self.llm.stream(filled_prompt):
                    if hasattr(chunk, "content"):
                        yield chunk.content
                    else:
                        yield str(chunk)
            except (NotImplementedError, AttributeError):
                # Fallback for LLMs that don't support streaming (e.g. local pipelines)
                result = self.llm.invoke(filled_prompt)
                yield result.content if hasattr(result, "content") else str(result)

        return token_generator(), docs


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    rag = RAGPipeline()
    if rag.qa_chain:
        q = "Why are customers unhappy with Credit Cards?"
        ans, docs = rag.get_answer_and_sources(q)
        print("\n" + "=" * 60)
        print(f"Question: {q}")
        print("=" * 60)
        print(f"Answer:\n{ans}\n")
        print("=" * 60)
        print("Sources Retrieved:")
        for i, d in enumerate(docs):
            print(f"[{i+1}] Product: {d.metadata.get('product_category')} | {d.page_content[:120]}…")
