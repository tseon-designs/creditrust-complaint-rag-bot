"""
data_processing.py
──────────────────────────────────────────────────────────────────────────────
Task 2 & 3: Stratified Sampling, Text Chunking, Embedding, and Vector Indexing

This script can build the vector store from TWO sources:
  (A) data/processed/filtered_complaints.csv  — output of task1_eda.py
  (B) data/raw/complaint_embeddings.parquet   — pre-built production embeddings

Run modes
─────────
  python src/data_processing.py              # default: CSV path
  python src/data_processing.py --parquet    # use pre-built parquet embeddings
"""

import argparse
import os

import chromadb
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ── Stratified sampling ────────────────────────────────────────────────────────

def stratify_sample(df: pd.DataFrame, sample_size: int = 10_000) -> pd.DataFrame:
    """
    Creates a proportionally stratified sample across the four product categories.
    Ensures no single category dominates the vector store.
    """
    print(f"[Sampling] Original dataset size : {len(df):,}")

    if len(df) <= sample_size:
        print("[Sampling] Dataset smaller than target sample – using full dataset.")
        return df.copy()

    proportions = df["mapped_product"].value_counts(normalize=True)
    frames = []
    for product, prop in proportions.items():
        n = max(1, int(sample_size * prop))
        subset = df[df["mapped_product"] == product]
        frames.append(subset.sample(n=min(n, len(subset)), random_state=42))

    sampled = pd.concat(frames).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[Sampling] Sampled dataset size  : {len(sampled):,}")
    print(sampled["mapped_product"].value_counts().to_string())
    return sampled


# ── ChromaDB indexing (from CSV) ──────────────────────────────────────────────

def process_and_index(csv_path: str, persist_directory: str) -> None:
    """
    Reads the cleaned CSV, creates stratified sample, chunks narratives,
    generates embeddings, and persists them in ChromaDB.
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] File not found: {csv_path}")
        print("Run src/task1_eda.py first to generate the filtered CSV.")
        return

    df = pd.read_csv(csv_path)
    df_sampled = stratify_sample(df, sample_size=10_000)

    # ── Text chunking ──────────────────────────────────────────────────────────
    print("[Chunking] Splitting narratives (chunk_size=500, overlap=50)…")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )

    # ── Embedding model ────────────────────────────────────────────────────────
    print("[Embedding] Loading all-MiniLM-L6-v2…")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # ── ChromaDB setup ─────────────────────────────────────────────────────────
    print(f"[ChromaDB] Initialising persistent store at '{persist_directory}'…")
    os.makedirs(persist_directory, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_directory)

    collection_name = "complaints_collection"
    try:
        client.delete_collection(name=collection_name)
        print("[ChromaDB] Dropped existing collection (idempotent re-run).")
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)

    chunks, embeddings_list, metadatas, ids = [], [], [], []

    print("[Processing] Building chunks and metadata…")
    for _, row in df_sampled.iterrows():
        narrative = str(row.get("cleaned_narrative", ""))
        if not narrative or narrative == "nan":
            continue

        complaint_id = str(row.get("Complaint ID", f"id_{_}"))
        product_category = str(row.get("mapped_product", "Unknown"))
        product = str(row.get("Product", "Unknown"))
        issue = str(row.get("Issue", "Unknown"))

        doc_chunks = splitter.split_text(narrative)
        for i, chunk in enumerate(doc_chunks):
            chunks.append(chunk)
            metadatas.append(
                {
                    "complaint_id": complaint_id,
                    "product_category": product_category,
                    "product": product,
                    "issue": issue,
                    "chunk_index": i,
                    "total_chunks": len(doc_chunks),
                }
            )
            ids.append(f"{complaint_id}_chunk_{i}")

    print(f"[Processing] Total chunks created: {len(chunks):,}")

    # ── Generate embeddings in batches ─────────────────────────────────────────
    print("[Embedding] Generating embeddings (batch_size=256)…")
    batch_size = 256
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_embs = model.encode(batch, show_progress_bar=False).tolist()
        embeddings_list.extend(batch_embs)
        done = min(i + batch_size, len(chunks))
        print(f"  Embedded {done:,} / {len(chunks):,}", end="\r")

    print(f"\n[Embedding] Done – {len(embeddings_list):,} embeddings generated.")

    # ── Add to ChromaDB ────────────────────────────────────────────────────────
    print("[ChromaDB] Adding chunks to collection…")
    for i in range(0, len(chunks), batch_size):
        collection.add(
            documents=chunks[i : i + batch_size],
            embeddings=embeddings_list[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    print(f"[ChromaDB] ✅ Vector store complete — {len(chunks):,} chunks indexed.")


# ── Parquet-based indexing (Task 3 – pre-built embeddings) ────────────────────

def index_from_parquet(parquet_path: str, persist_directory: str) -> None:
    """
    Loads the pre-built complaint_embeddings.parquet and indexes it directly
    into ChromaDB without re-computing embeddings (much faster).

    Expected parquet schema:
        chunk_text        : str   – the narrative chunk
        embedding         : list  – pre-computed embedding vector
        complaint_id      : str
        product_category  : str
        product           : str   (optional)
        issue             : str   (optional)
        chunk_index       : int   (optional)
    """
    if not os.path.exists(parquet_path):
        print(f"[ERROR] Parquet file not found: {parquet_path}")
        print("Place complaint_embeddings.parquet inside data/raw/ and retry.")
        return

    print(f"[Parquet] Loading {parquet_path}…")
    df = pd.read_parquet(parquet_path)
    print(f"[Parquet] Loaded {len(df):,} rows. Columns: {list(df.columns)}")

    # Normalise column names (handle slight schema variations)
    col_map = {}
    for col in df.columns:
        lc = col.lower().replace(" ", "_")
        col_map[col] = lc
    df = df.rename(columns=col_map)

    required = {"chunk_text", "embedding"}
    if not required.issubset(set(df.columns)):
        # Try common alternatives
        if "text" in df.columns:
            df = df.rename(columns={"text": "chunk_text"})
        if "embeddings" in df.columns:
            df = df.rename(columns={"embeddings": "embedding"})
        if not required.issubset(set(df.columns)):
            print(f"[ERROR] Parquet must contain columns: {required}. Found: {list(df.columns)}")
            return

    os.makedirs(persist_directory, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_directory)

    collection_name = "complaints_collection"
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)

    print("[Parquet] Building ChromaDB index from pre-built embeddings…")
    batch_size = 256
    total = len(df)

    for i in range(0, total, batch_size):
        batch = df.iloc[i : i + batch_size]
        docs = batch["chunk_text"].tolist()
        embs = [
            e.tolist() if hasattr(e, "tolist") else list(e)
            for e in batch["embedding"]
        ]
        metas = []
        for _, row in batch.iterrows():
            metas.append(
                {
                    "complaint_id": str(row.get("complaint_id", "unknown")),
                    "product_category": str(row.get("product_category", "Unknown")),
                    "product": str(row.get("product", "Unknown")),
                    "issue": str(row.get("issue", "Unknown")),
                    "chunk_index": int(row.get("chunk_index", 0)),
                    "total_chunks": int(row.get("total_chunks", 1)),
                }
            )
        batch_ids = [
            f"{m['complaint_id']}_chunk_{m['chunk_index']}_{i + j}"
            for j, m in enumerate(metas)
        ]
        collection.add(
            documents=docs,
            embeddings=embs,
            metadatas=metas,
            ids=batch_ids,
        )
        print(f"  Indexed {min(i + batch_size, total):,} / {total:,}", end="\r")

    print(f"\n[Parquet] ✅ Done — {total:,} chunks indexed from parquet.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the CrediTrust ChromaDB vector store.")
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Build from pre-built complaint_embeddings.parquet instead of CSV.",
    )
    args = parser.parse_args()

    VECTOR_STORE_DIR = "vector_store"

    if args.parquet:
        PARQUET_PATH = os.path.join("data", "raw", "complaint_embeddings.parquet")
        index_from_parquet(PARQUET_PATH, VECTOR_STORE_DIR)
    else:
        CSV_PATH = os.path.join("data", "processed", "filtered_complaints.csv")
        process_and_index(CSV_PATH, VECTOR_STORE_DIR)
