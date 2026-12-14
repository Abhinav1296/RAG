### Section 1 (`DOCS` list)
- We intentionally designed 5 realistic company chunks with two classic production traps:
  - `DOC-02` contains the exact code `ERR-4092`, while `DOC-03` also contains similar-looking error codes (`ERR-1010`, `ERR-5004`).
  - `DOC-04` talks about sick leave without ever using the words `"sick"` or `"days off"` (it says `"Medical Absence Allowance"` and `"health recovery days"`).
- Notice every `Document` carries a unique `"doc_id"` in `metadata`. Giving every chunk a stable ID is a huge production habit because it lets us **deduplicate** (merge copies of the same chunk returned by two different search engines).

### Section 2 (`debug_dense_retrieval(...)`)
- This is your first real debugging tool: **Score Thresholding** (setting a cutoff line like `max_l2_threshold=1.2` so your code automatically flags weak matches instead of blindly feeding garbage to the LLM).
- It prints every retrieved chunk's rank, ID, exact L2 distance, and `[GOOD]` vs `[WEAK]` flag, then returns just the list of `Document` objects (`[doc for doc, _ in results]`) so we can feed them into RRF.

### Section 3 (`reciprocal_rank_fusion(...)`)
- `ranked_lists: list[list[Document]]`: Accepts a list containing multiple ranked lists—here, `[dense_docs, sparse_docs]`.
- `fused_scores: dict[str, float] = {}`: A dictionary mapping each `doc_id` (like `"DOC-02"`) to its running total RRF score.
- `doc_lookup: dict[str, Document] = {}`: Keeps a reference to the actual `Document` object for each `doc_id` so we can return the full `Document` at the end.
- `for rank, doc in enumerate(doc_list, start=1):`: Loops through each retriever's results starting at `rank=1`.
- `fused_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))`: If this is the first time seeing `doc_id`, `.get(..., 0.0)` starts it at `0.0`. If both FAISS and BM25 found the same `doc_id`, its RRF score gets added together, pushing consensus winners to `#1`!
- `sorted(..., key=lambda item: item[1], reverse=True)`: Sorts the dictionary pairs `(doc_id, score)` by the score (`item[1]`) from highest to lowest (`reverse=True`), then slices `[:top_n]` to keep the best 3.

### Section 4 (`main()`)
- Builds both the FAISS index (Dense) and `BM25Retriever` (Sparse) from the exact same `DOCS`.
- Setting `bm25_retriever.k = 3` tells BM25 to return its top 3 keyword matches.
- Runs two contrasting queries side-by-side so you can literally watch Dense, BM25, and Hybrid RRF compete in your terminal!