import re
import tiktoken
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder


# ------------------------------------------------------------------
# 1. Sample Knowledge Base (Same 5 Docs + 1 Extra Long Distractor)
# ------------------------------------------------------------------
DOCS = [
    Document(
        page_content=(
            "Troubleshooting Login Failures: If a user cannot sign in, ask them to clear "
            "browser cookies, reset their password, and verify their email address."
        ),
        metadata={"doc_id": "DOC-01", "category": "support"},
    ),
    Document(
        page_content=(
            "Payment Gateway Diagnostics: Error code ERR-4092 occurs when the Redis session "
            "cache expires mid-checkout. Fix: flush key prefix 'pay_sess:' and retry webhook."
        ),
        metadata={"doc_id": "DOC-02", "category": "engineering"},
    ),
    Document(
        page_content=(
            "General Error Reference: Error code ERR-1010 indicates a missing API header, "
            "while ERR-5004 means the upstream database timed out after 30 seconds."
        ),
        metadata={"doc_id": "DOC-03", "category": "engineering"},
    ),
    Document(
        page_content=(
            "Medical Absence Allowance (Policy HR-12): Full-time staff receive 12 paid "
            "health recovery days annually. A doctor's certificate is required only after "
            "3 consecutive days away from work."
        ),
        metadata={"doc_id": "DOC-04", "category": "hr"},
    ),
    Document(
        page_content=(
            "Annual Vacation Policy (Policy HR-05): Employees accrue 18 days of planned "
            "leisure holiday per year. Submit requests 2 weeks ahead in the HR portal."
        ),
        metadata={"doc_id": "DOC-05", "category": "hr"},
    ),
    Document(
        page_content=(
            "Office Pantry & Snacks Guide: Coffee machines are restocked every Monday and "
            "Thursday morning on the third floor. Please rinse mugs after use and notify "
            "facilities if the oat milk or espresso beans run low during peak hours."
        ),
        metadata={"doc_id": "DOC-06", "category": "office"},
    ),
]


# ------------------------------------------------------------------
# 2. FIXED BM25 Tokenizer (Fixes the "ERR-4092?" punctuation bug!)
# ------------------------------------------------------------------
def clean_tokenize(text: str) -> list[str]:
    """Lowercases text and strips punctuation while keeping hyphenated codes like err-4092."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


# ------------------------------------------------------------------
# 3. Stage 1: Hybrid Retrieval (Dense + Fixed BM25 + RRF)
# ------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 4,
) -> list[Document]:
    fused_scores: dict[str, float] = {}
    doc_lookup: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            doc_id = doc.metadata["doc_id"]
            doc_lookup[doc_id] = doc
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    sorted_ids = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_lookup[doc_id] for doc_id, _ in sorted_ids[:top_n]]


# ------------------------------------------------------------------
# 4. Stage 2: Cross-Encoder Reranker (High-Precision Judge)
# ------------------------------------------------------------------
def rerank_documents(
    reranker: CrossEncoder,
    query: str,
    candidate_docs: list[Document],
    top_k: int = 3,
    min_score: float = -2.0,
) -> list[tuple[Document, float]]:
    """
    Scores every (query, chunk) pair side-by-side using a Cross-Encoder.
    Higher logit score = stronger match. Filters out irrelevant noise below min_score.
    """
    pairs = [(query, doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)

    scored_docs = sorted(
        zip(candidate_docs, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    # Keep only top_k chunks that pass the minimum relevance bar
    return [
        (doc, float(score))
        for doc, score in scored_docs[:top_k]
        if float(score) >= min_score
    ]


# ------------------------------------------------------------------
# 5. Stage 3: Token Budgeting (Pack Highest-Ranked Chunks Safely)
# ------------------------------------------------------------------
def build_budgeted_context(
    ranked_docs: list[tuple[Document, float]],
    max_tokens: int = 65,
    encoding_name: str = "cl100k_base",
) -> tuple[str, int, list[str]]:
    """
    Packs reranked chunks in priority order until max_tokens would be exceeded.
    Returns (final_context_string, total_tokens_used, included_doc_ids).
    """
    encoder = tiktoken.get_encoding(encoding_name)
    selected_blocks: list[str] = []
    included_ids: list[str] = []
    used_tokens = 0

    for doc, score in ranked_docs:
        doc_id = doc.metadata["doc_id"]
        block = f"[{doc_id}] {doc.page_content}"
        block_tokens = len(encoder.encode(block))

        if used_tokens + block_tokens > max_tokens:
            print(f"  [BUDGET] Skipped {doc_id} ({block_tokens} tokens) -> would exceed {max_tokens}-token cap!")
            continue

        selected_blocks.append(block)
        included_ids.append(doc_id)
        used_tokens += block_tokens
        print(f"  [BUDGET] Packed  {doc_id} ({block_tokens} tokens) | Running total: {used_tokens}/{max_tokens}")

    return "\n\n---\n\n".join(selected_blocks), used_tokens, included_ids


def main():
    print("Loading Bi-Encoder (FAISS) + Cross-Encoder Reranker (first run downloads ~80MB once)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_store = FAISS.from_documents(DOCS, embeddings)

    # Notice we now pass our clean_tokenize fix to BM25Retriever!
    bm25_retriever = BM25Retriever.from_documents(DOCS, preprocess_func=clean_tokenize)
    bm25_retriever.k = 4

    # Local Cross-Encoder Reranker (runs fast on CPU, no API key needed)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    test_queries = [
        "How do I fix ERR-4092?",
        "How many days off do I get when I am sick?",
    ]

    for query in test_queries:
        print("\n" + "=" * 75)
        print(f"QUERY: {query}")
        print("=" * 75)

        # Stage 1: Broad Hybrid Retrieval (Shortlist top 4 candidates)
        dense_docs = faiss_store.similarity_search(query, k=4)
        sparse_docs = bm25_retriever.invoke(query)
        hybrid_candidates = reciprocal_rank_fusion([dense_docs, sparse_docs], top_n=4)

        print("\n[STAGE 1 - Hybrid Shortlist (with Fixed BM25)]")
        for rank, doc in enumerate(hybrid_candidates, start=1):
            print(f"  #{rank} | {doc.metadata['doc_id']} | {doc.page_content[:65]}...")

        # Stage 2: Cross-Encoder Reranking (Precision Judge)
        reranked = rerank_documents(reranker, query, hybrid_candidates, top_k=3, min_score=-2.0)

        print("\n[STAGE 2 - Cross-Encoder Reranked (higher score = better)]")
        for rank, (doc, score) in enumerate(reranked, start=1):
            print(f"  #{rank} | {doc.metadata['doc_id']} | Score={score:+.4f} | {doc.page_content[:65]}...")

        # Stage 3: Token Budgeting (Using a tight 65-token cap so you can see packing in action!)
        print("\n[STAGE 3 - Token Budgeting (max_tokens=65)]")
        context, total_tokens, used_ids = build_budgeted_context(reranked, max_tokens=65)
        print(f"  -> Final Context Ready | Docs: {used_ids} | Total Tokens: {total_tokens}/65")


if __name__ == "__main__":
    main()