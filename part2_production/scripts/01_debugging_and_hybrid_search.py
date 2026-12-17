from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever


# ------------------------------------------------------------------
# 1. Realistic Mini Knowledge Base (Mix of Exact Codes & Concepts)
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
]


# ------------------------------------------------------------------
# 2. RAG Retrieval Debugger (ALWAYS inspect chunks before the LLM!)
# ------------------------------------------------------------------
def debug_dense_retrieval(vector_store: FAISS, query: str, k: int = 3, max_l2_threshold: float = 1.2):
    """Prints raw FAISS chunks + L2 scores and flags weak/irrelevant matches."""
    results = vector_store.similarity_search_with_score(query, k=k)
    print(f"\n[DEBUG DENSE] Query: '{query}'")
    for rank, (doc, score) in enumerate(results, start=1):
        status = "GOOD" if score <= max_l2_threshold else "WEAK / LIKELY IRRELEVANT"
        print(f"  #{rank} | {doc.metadata['doc_id']} | L2={score:.4f} [{status}] | {doc.page_content[:65]}...")
    return [doc for doc, _ in results]


# ------------------------------------------------------------------
# 3. Reciprocal Rank Fusion (RRF) — Built from First Principles
# ------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 3,
) -> list[tuple[Document, float]]:
    """
    Merges multiple ranked Document lists (e.g., Dense + BM25) using ONLY rank positions.
    Formula per list: score += 1 / (rrf_k + rank)
    Higher final RRF score = stronger combined match.
    """
    fused_scores: dict[str, float] = {}
    doc_lookup: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            doc_id = doc.metadata["doc_id"]
            doc_lookup[doc_id] = doc
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    # Sort document IDs from highest RRF score to lowest
    sorted_ids = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [(doc_lookup[doc_id], score) for doc_id, score in sorted_ids[:top_n]]


def main():
    # Step A: Build Dense Retriever (FAISS with local HuggingFace embeddings)
    print("Loading embedding model & building FAISS + BM25 indexes...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_store = FAISS.from_documents(DOCS, embeddings)

    # Step B: Build Sparse Retriever (BM25 keyword engine)
    bm25_retriever = BM25Retriever.from_documents(DOCS)
    bm25_retriever.k = 3

    # Step C: Test 2 tricky queries that expose each retriever's blind spot!
    test_queries = [
        "How do I fix ERR-4092?",                        # Exact code query (BM25 shines)
        "How many days off do I get when I am sick?",    # Synonym/meaning query (Dense shines)
    ]

    for query in test_queries:
        print("\n" + "=" * 72)
        print(f"TEST QUERY: {query}")
        print("=" * 72)

        # 1. Inspect Dense-only results (with L2 score debugger)
        dense_docs = debug_dense_retrieval(faiss_store, query, k=3)

        # 2. Inspect BM25-only (keyword) results
        sparse_docs = bm25_retriever.invoke(query)
        print(f"\n[DEBUG BM25]  Query: '{query}'")
        for rank, doc in enumerate(sparse_docs, start=1):
            print(f"  #{rank} | {doc.metadata['doc_id']} | {doc.page_content[:75]}...")

        # 3. Fuse BOTH with Reciprocal Rank Fusion (Hybrid Search)
        hybrid_results = reciprocal_rank_fusion([dense_docs, sparse_docs], rrf_k=60, top_n=3)
        print(f"\n[HYBRID RRF]  Final Merged Top-3 (higher score = better):")
        for rank, (doc, rrf_score) in enumerate(hybrid_results, start=1):
            print(f"  #{rank} | {doc.metadata['doc_id']} | RRF={rrf_score:.5f} | {doc.page_content[:65]}...")


if __name__ == "__main__":
    main()