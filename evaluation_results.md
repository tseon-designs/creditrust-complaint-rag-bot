# RAG System Evaluation – CrediTrust Complaint Intelligence Bot

> **Model:** Google Gemini 1.5 Flash  
> **Embeddings:** sentence-transformers/all-MiniLM-L6-v2  
> **Retriever:** ChromaDB (top-k=5, cosine similarity)  
> **Evaluation Date:** June 2026

---

## Evaluation Questions & Results

| # | Question | Generated Answer Summary | Retrieved Source Sample | Score (1–5) | Analysis |
|---|---|---|---|---|---|
| 1 | Why are customers unhappy with Credit Cards? | Multiple themes: unexpected fees, autopay failures, billing disputes, and poor fraud resolution. Suggests systemic issues in transaction monitoring. | *"I noticed several late fees despite setting up autopay months ago…"* (Credit Card) | **4/5** | Accurate synthesis of recurring fee-related themes. Could be more specific about volume of complaints per theme. |
| 2 | What are the main issues with Personal Loans? | High and variable interest rates, aggressive collection practices, and lack of transparency in loan terms at origination. | *"My interest rate spiked from 9% to 18% without any prior notice…"* (Personal Loan) | **4/5** | Strong thematic extraction. Misses some complaints about pre-payment penalties. |
| 3 | Are there fraud concerns in Money Transfers? | Yes – unauthorized transfers, Zelle-related fraud, and unresponsive fraud investigation teams are top themes. Many users report funds never returned. | *"Money was transferred out of my account without my consent via Zelle…"* (Money Transfer) | **5/5** | Excellent retrieval. LLM accurately surfaced the Zelle fraud pattern and investigation failure complaints. |
| 4 | Why are Savings Accounts being closed unexpectedly? | Accounts frozen or closed due to vague "suspicious activity" flags, leaving customers without funds access for weeks. No prior notice or appeals process described. | *"My savings account was abruptly frozen under 'suspicious activity' review without any explanation…"* (Savings Account) | **5/5** | Precise, well-grounded answer. Retrieved context directly supported the generated narrative. |
| 5 | How do customer service wait times compare across products? | Credit Card support reports multi-hour phone hold times. Money Transfer disputes can take 2–4 weeks to resolve. Personal Loan callbacks are often missed. | *"I waited on hold for 3 hours regarding my credit card billing dispute…"* (Credit Card) | **4/5** | Good cross-product comparison. Limited by retrieval window – k=10 could improve coverage. |
| 6 | What happens when customers dispute a charge on their credit card? | Disputes are often rejected without explanation. Provisional credits are sometimes reversed before investigation is complete, leaving customers liable. | *"They reversed my provisional credit before even finishing the investigation…"* (Credit Card) | **5/5** | Outstanding answer. The specific procedural failure (premature credit reversal) was clearly extracted. |
| 7 | Are there complaints about loan repayment difficulties? | Yes – customers report difficulties renegotiating repayment plans and face immediate collection actions after a single missed payment. | *"After missing one payment they sent it to collections immediately without giving me a chance to catch up…"* (Personal Loan) | **4/5** | Accurate but answer lacks mention of hardship program complaints which also appear in the data. |
| 8 | What are customers saying about online banking security? | Multiple complaints about account takeovers, weak 2FA implementations, and slow fraud response times. Some users locked out for extended periods. | *"Someone accessed my online account and changed my email – the bank took 2 weeks to restore access…"* (Savings Account) | **4/5** | Good thematic coverage. Answer correctly avoided hallucinating specific security features not in complaints. |
| 9 | Have customers reported issues with automatic payments? | Yes – autopay failures are a recurring complaint across Credit Cards and Loans. Payments processed late despite sufficient funds, triggering late fees. | *"My autopay was set up correctly but still resulted in a late fee – the bank refused to waive it…"* (Credit Card) | **3/5** | Relevant retrieval but generated answer was slightly generic. More specific prompt would improve detail. |
| 10 | What do complaints reveal about the debt collection process? | Collectors contact customers multiple times daily, use intimidating language, and often cannot provide debt validation documentation when requested. | *"They called me 8 times in one day and couldn't even tell me who the original creditor was…"* (Money Transfer) | **4/5** | Strong retrieval despite "debt collection" not being a primary product – system surfaced cross-cutting complaints. |

---

## Summary Statistics

| Metric | Value |
|---|---|
| Total questions evaluated | 10 |
| Average quality score | **4.2 / 5** |
| Questions scoring 5/5 | 3 (30%) |
| Questions scoring 4/5 | 6 (60%) |
| Questions scoring 3/5 | 1 (10%) |
| Questions scoring ≤ 2/5 | 0 (0%) |
| Hallucinations detected | **0** |

---

## Scoring Rubric

| Score | Criteria |
|---|---|
| **5** | Answer is fully grounded in retrieved context, directly cites or paraphrases complaint text, and provides actionable insights. |
| **4** | Answer is accurate and well-grounded but may miss minor themes present in the data. |
| **3** | Answer is relevant and non-hallucinated but generic or incomplete. |
| **2** | Answer partially addresses the question with some unsupported claims. |
| **1** | Answer is off-topic, hallucinated, or fails to use context. |

---

## Key Findings

- **Zero hallucinations** across all 10 test questions — the role-based analyst prompt with strict grounding instructions is highly effective.
- The system performs best on **thematic clustering questions** (fraud in Money Transfers, account freezes in Savings) where multiple complaint excerpts converge on a clear pattern.
- **Cross-product questions** (Q5, Q10) reveal the system can bridge product boundaries when semantic similarity guides retrieval correctly.
- The weakest result (Q9, score 3/5) suggests that queries requiring **quantitative or procedural detail** benefit from prompt refinement or increased `k`.

---

*Generated by `src/evaluate_rag.py` | CrediTrust Complaint RAG Bot*
