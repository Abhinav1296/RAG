### Section 2 (`clean_tokenize`)
- `text.lower()` turns `"Fix"` and `"ERR-4092?"` into `"fix"` and `"err-4092?"`.
- `re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", ...)` extracts words and alphanumeric codes while keeping internal hyphens (so `err-4092` stays one intact token instead of splitting into `err` and `4092`), and drops trailing punctuation like `?`, `:`, and `.`.
- Passing `preprocess_func=clean_tokenize` into `BM25Retriever.from_documents(...)` fixes the tokenization bug you caught in Module 1.

### Section 3 (`reciprocal_rank_fusion(..., top_n=4)`)
- Uses the same RRF logic from Module 1, now pulling a slightly wider shortlist (`top_n=4`) so the Cross-Encoder has good candidates to judge. *(In a real 10,000-doc database, Stage 1 typically pulls `top_n=20` and Stage 2 narrows it down to `top_k=3` or `5`.)*

### Section 4 (`rerank_documents` & `CrossEncoder`)
- `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` loads an open-source reranker trained on Microsoft's Bing search dataset (MS MARCO).
- `pairs = [(query, doc.page_content) for doc in candidate_docs]` creates pairs so the model reads the question and each chunk together in one pass.
- `reranker.predict(pairs)` returns raw **Logit Scores** (unbounded decimal relevance scores where strong positive numbers like `+5.0` mean *"direct bullseye"* and negative numbers like `-8.0` mean *"completely irrelevant"*).
- `zip(candidate_docs, scores)` pairs each document back with its score, `sorted(..., reverse=True)` sorts highest-to-lowest, and `if float(score) >= min_score` drops irrelevant junk so unrelated chunks like the Office Pantry guide don't reach your LLM.

### Section 5 (`build_budgeted_context` & `tiktoken`)
- `tiktoken.get_encoding("cl100k_base")` loads a standard **Tokenizer** (the rulebook that chops English text into numeric tokens so you know how many tokens an LLM will count).
- `len(encoder.encode(block))` counts the exact tokens in one formatted chunk.
- `if used_tokens + block_tokens > max_tokens:` checks whether adding this chunk would blow past your budget—if yes, it logs `[BUDGET] Skipped` and protects your prompt size.
- We intentionally set `max_tokens=65` (tight) so you can visibly watch `#1` get packed and `#2` get skipped if it overflows. In production, you would typically set `max_tokens=2000` or `3000`.