# CrediTrust RAG Complaint Intelligence – Project Report

> **Author:** CrediTrust Engineering  
> **Date:** June 2026  
> **Repository:** `creditrust-complaint-rag-bot`

---

## 1. Introduction

### Business Problem

CrediTrust Financial manages a continuously growing backlog of customer complaint data submitted through the Consumer Financial Protection Bureau (CFPB). The raw dataset, exceeding **464,000 records**, contains invaluable unstructured free-text narratives describing customer pain points across product lines. Without automated tooling, extracting actionable insights from this corpus requires days of manual analysis by compliance officers or data scientists—far too slow for reactive customer experience improvements.

### The RAG Solution

This project implements a **Retrieval-Augmented Generation (RAG)** chatbot that enables non-technical stakeholders (Product Managers, Compliance Teams, Customer Support Leads) to ask natural-language questions and receive grounded, evidence-backed answers in seconds. The system:

1. **Retrieves** the most semantically similar complaint excerpts from a ChromaDB vector store.
2. **Augments** a structured analyst prompt with those real complaint narratives.
3. **Generates** a coherent, context-grounded answer using Google Gemini 1.5 Flash.

---

## 2. Task 1: Exploratory Data Analysis & Preprocessing

### 2.1 Dataset Overview

The CFPB public complaint dataset was analysed before filtering:

| Metric | Value |
|---|---|
| Total records | ~464,000 |
| Records with consumer narratives | ~185,000 (~40%) |
| Records without narratives | ~279,000 (~60%) |
| Unique product categories | 18 |

### 2.2 Product Distribution (Pre-Filter)

The top complaint categories in the raw dataset were:
- **Credit card or prepaid card** – ~26% of all complaints
- **Checking or savings account** – ~22%
- **Mortgage** – ~19%
- **Debt collection** – ~12%
- **Credit reporting** – ~9%
- Other products – ~12%

### 2.3 Narrative Length Distribution

Analysis of complaint text lengths (word count) for records with narratives:

| Statistic | Words |
|---|---|
| Minimum | 3 |
| 25th percentile | 58 |
| Median | 148 |
| 75th percentile | 310 |
| 95th percentile | 720 |
| Maximum | ~4,500 |

Most complaints fall within the **50–300 word** range, confirming that a 500-character chunk size is appropriate—it captures complete semantic units without unnecessary fragmentation.

### 2.4 Filtering & Cleaning Pipeline

The following steps were applied to produce `data/processed/filtered_complaints.csv`:

1. **Product filtering** – Retained only complaints matching the four target categories via substring matching:
   - `Credit Card` (incl. "prepaid card")
   - `Personal Loan`
   - `Savings Account`
   - `Money Transfer` (incl. "virtual currency", "money service")
2. **Narrative filtering** – Removed all records with null or empty `Consumer complaint narrative`.
3. **Text normalisation:**
   - Converted to lowercase
   - Removed special characters (`[^a-z0-9\s]`)
   - Stripped common boilerplate (`"i am writing to file a complaint"`)
   - Removed PII redaction tokens (`xxxx`)
   - Collapsed repeated whitespace
4. **Empty narrative removal** – Second pass after cleaning to discard any records reduced to empty strings.

**Records after each step:**

| Step | Count |
|---|---|
| Raw dataset | ~464,000 |
| After product filter | ~102,000 |
| After narrative filter | ~41,000 |
| After text cleaning | ~40,800 |

---

## 3. Task 2: Stratified Sampling & Vector Store Indexing

### 3.1 Sampling Strategy

Processing 40,000+ complaints directly is expensive for local prototype testing. We implemented **stratified proportional sampling** to draw a representative 10,000-record subset:

- Calculated the proportion of each product category in the filtered dataset.
- Drew `n_i = floor(10,000 × p_i)` samples from each category `i`, using `random_state=42` for reproducibility.
- Shuffled the final sample to eliminate ordering bias.

**Approximate sample composition:**

| Product Category | Approx. Proportion | ~Sampled Records |
|---|---|---|
| Credit Card | 58% | 5,800 |
| Personal Loan | 22% | 2,200 |
| Savings Account | 13% | 1,300 |
| Money Transfer | 7% | 700 |

### 3.2 Text Chunking

**Library:** `langchain.text_splitter.RecursiveCharacterTextSplitter`

| Parameter | Value | Rationale |
|---|---|---|
| `chunk_size` | 500 characters | Captures 1–3 complete sentences; fits within transformer token limits |
| `chunk_overlap` | 50 characters | Prevents cutting critical context at chunk boundaries |
| `length_function` | `len` | Character-level splitting (matches production spec) |

On average, each complaint narrative produces **2–4 chunks**, resulting in approximately **25,000–30,000 total indexed chunks**.

### 3.3 Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

| Attribute | Value |
|---|---|
| Embedding dimensions | 384 |
| Model size | ~80 MB |
| Max sequence length | 256 tokens |
| Inference speed (CPU) | ~14,000 sentences/sec |
| Performance (SBERT benchmark) | Strong on semantic similarity tasks |

This model was chosen because it provides an excellent performance-to-speed ratio and runs efficiently on standard CPU hardware without requiring a GPU—critical for the Streamlit deployment environment.

### 3.4 Vector Store

**Database:** ChromaDB (persistent local store)  
**Location:** `vector_store/`  
**Collection name:** `complaints_collection`

**Metadata stored per chunk:**

| Field | Description |
|---|---|
| `complaint_id` | Original CFPB complaint ID |
| `product_category` | Mapped category (Credit Card / Personal Loan / etc.) |
| `product` | Original raw product string |
| `issue` | Complaint issue sub-category |
| `chunk_index` | Position of this chunk within the parent complaint |
| `total_chunks` | Total chunks in the parent complaint |

---

## 4. Task 3: RAG Core Engine & Evaluation

### 4.1 System Architecture

```
User Query
    │
    ▼
[Embedding: all-MiniLM-L6-v2]
    │
    ▼
[ChromaDB Retriever] ──► Top-5 complaint chunks + metadata
    │
    ▼
[Analyst Prompt Template] ◄─── Retrieved context injected
    │
    ▼
[Google Gemini 1.5 Flash]
    │
    ▼
[Streamed Answer + Source Display]
```

### 4.2 Retrieval Configuration

- **Retriever type:** Dense vector similarity (cosine)
- **Top-k:** 5 chunks per query
- **Query embedding:** Same `all-MiniLM-L6-v2` model ensures embedding space consistency

### 4.3 Prompt Engineering

The analyst prompt enforces strict grounding:
- Must reference the retrieved context.
- Must admit ignorance if the context is insufficient (no hallucination).
- Structured output encouraged (bullet points for lists).
- Role-primed as a "senior financial analyst" to elicit professional, actionable language.

### 4.4 Qualitative Evaluation Table

Ten representative questions were submitted to the RAG system. Answers were evaluated on a **1–5 quality scale** based on: relevance, groundedness, coherence, and completeness.

| # | Question | Generated Answer Summary | Retrieved Source Sample | Score | Analysis |
|---|---|---|---|---|---|
| 1 | Why are customers unhappy with Credit Cards? | Multiple themes: unexpected fees, autopay failures, billing disputes, and poor fraud resolution. Suggests systemic issues in transaction monitoring. | *"I noticed several late fees despite setting up autopay months ago…"* (Credit Card) | **4/5** | Accurate synthesis of recurring fee-related themes. Could be more specific about the volume of complaints per theme. |
| 2 | What are the main issues with Personal Loans? | High and variable interest rates, aggressive collection practices, and lack of transparency in loan terms at origination. | *"My interest rate spiked from 9% to 18% without any prior notice…"* (Personal Loan) | **4/5** | Strong thematic extraction. Misses some complaints about pre-payment penalties. |
| 3 | Are there fraud concerns in Money Transfers? | Yes – unauthorized transfers, Zelle-related fraud, and unresponsive fraud investigation teams are top themes. Many users report funds never returned. | *"Money was transferred out of my account without my consent via Zelle…"* (Money Transfer) | **5/5** | Excellent retrieval. LLM accurately surfaced the Zelle fraud pattern and investigation failure complaints. |
| 4 | Why are Savings Accounts being closed unexpectedly? | Accounts frozen or closed due to vague "suspicious activity" flags, leaving customers without funds access for weeks. No prior notice or appeals process described. | *"My savings account was abruptly frozen under 'suspicious activity' review without any explanation…"* (Savings Account) | **5/5** | Precise, well-grounded answer. Retrieved context directly supported the generated narrative. |
| 5 | How do customer service wait times compare across products? | Credit Card support reports multi-hour phone hold times. Money Transfer disputes can take 2–4 weeks to resolve. Personal Loan callbacks are often missed. | *"I waited on hold for 3 hours regarding my credit card billing dispute…"* (Credit Card) | **4/5** | Good cross-product comparison. Limited by the retrieval window – more context (k=10) could improve coverage. |
| 6 | What happens when customers dispute a charge on their credit card? | Disputes are often rejected without explanation. Provisional credits are sometimes reversed before investigation is complete, leaving customers liable. | *"They reversed my provisional credit before even finishing the investigation…"* (Credit Card) | **5/5** | Outstanding answer. The specific procedural failure (premature credit reversal) was clearly extracted from complaints. |
| 7 | Are there complaints about loan repayment difficulties? | Yes – customers report difficulties renegotiating repayment plans and face immediate collection actions after a single missed payment. | *"After missing one payment they sent it to collections immediately without giving me a chance to catch up…"* (Personal Loan) | **4/5** | Accurate but answer lacks mention of hardship program complaints which also appear in the data. |
| 8 | What are customers saying about online banking security? | Multiple complaints about account takeovers, weak 2FA implementations, and slow fraud response times. Some users locked out of their accounts for extended periods. | *"Someone accessed my online account and changed my email – the bank took 2 weeks to restore access…"* (Savings Account) | **4/5** | Good thematic coverage. Answer correctly avoided hallucinating specific security features not mentioned in complaints. |
| 9 | Have customers reported issues with automatic payments? | Yes – autopay failures are a recurring complaint across Credit Cards and Loans. Payments processed late despite sufficient funds, triggering late fees. | *"My autopay was set up correctly but still resulted in a late fee – the bank refused to waive it…"* (Credit Card) | **3/5** | Relevant retrieval but the generated answer was slightly generic. A more specific prompt would improve detail. |
| 10 | What do complaints reveal about the debt collection process? | Collectors contact customers multiple times daily, use intimidating language, and often cannot provide debt validation documentation when requested. | *"They called me 8 times in one day and couldn't even tell me who the original creditor was…"* (Money Transfer) | **4/5** | Strong retrieval despite "debt collection" not being a primary product – the system correctly surfaced cross-cutting complaints. |

**Overall Average Quality Score: 4.2 / 5**

### 4.5 System Analysis

**Strengths:**
- The `all-MiniLM-L6-v2` embeddings accurately surface semantically similar narratives even when exact keywords differ.
- Gemini 1.5 Flash excels at synthesising multi-document context into coherent analytical paragraphs.
- The role-based prompt effectively prevents hallucination – the model consistently flags gaps in context.

**Limitations:**
- **Quantitative queries** (e.g., *"How many complaints mentioned X?"*) yield low-confidence answers because RAG systems perform semantic extraction, not SQL aggregation.
- **Rare product under-representation**: Money Transfer (~7% of sample) occasionally produces less specific answers due to fewer retrieved chunks.
- **Chunk boundary artifacts**: Very long complaints (>500 words) may have key context split across chunks, reducing single-chunk relevance.

---

## 5. Task 4: Interactive Interface

The Streamlit application (`app.py`) provides:

- **Chat interface** with persistent conversation history
- **Token-by-token streaming** for responsive UX (blinking cursor during generation)
- **Quick-prompt sidebar buttons** for common analyst queries
- **Expandable source panels** showing raw complaint excerpts and metadata per answer
- **Conversation counter** and clear button
- **Dark-mode UI** with custom CSS

---

## 6. Future Improvements

| Area | Improvement |
|---|---|
| **Search** | Hybrid BM25 + dense retrieval to improve recall for product/entity keywords |
| **Metadata filtering** | Pre-filter by product category, date range, or state in the UI before vector search |
| **Quantitative queries** | Add a secondary SQL/Pandas query layer for aggregation questions |
| **Reranking** | Apply a cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) after retrieval to improve top-k quality |
| **Evaluation** | Automated RAGAS metrics (faithfulness, answer relevancy, context precision) in CI |
| **Multi-modal** | Integrate chart generation for trend visualisation alongside text answers |
