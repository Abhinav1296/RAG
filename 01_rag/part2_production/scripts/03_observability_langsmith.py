import os
import re
from pathlib import Path
from dotenv import load_dotenv

# 1. CRITICAL: Load .env FIRST before importing LangSmith/LangChain tracing hooks!
REPO_ROOT = Path(__file__).resolve().parents[3]  # monorepo root (holds .env)
load_dotenv(REPO_ROOT / ".env")

import tiktoken
from langsmith import traceable
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from sentence_transformers import CrossEncoder


# ------------------------------------------------------------------
# 2. Sample Knowledge Base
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
            "Thursday morning on the third floor. Please rinse mugs after use."
        ),
        metadata={"doc_id": "DOC-06", "category": "office"},
    ),
]


def clean_tokenize(text: str) -> list[str]:
    """Lowercases text and keeps hyphenated codes like err-4092 intact."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


# ------------------------------------------------------------------
# 3. Traced Pipeline Stages (Each @traceable becomes a child Span!)
# ------------------------------------------------------------------
@traceable(name="Stage 1: Hybrid Retrieval (FAISS + BM25 + RRF)", run_type="retriever")
def hybrid_retrieve(
    query: str,
    faiss_store: FAISS,
    bm25_retriever: BM25Retriever,
    top_n: int = 4,
    rrf_k: int = 60,
) -> list[Document]:
    dense_docs = faiss_store.similarity_search(query, k=top_n)
    sparse_docs = bm25_retriever.invoke(query)

    fused_scores: dict[str, float] = {}
    doc_lookup: dict[str, Document] = {}

    for doc_list in [dense_docs, sparse_docs]:
        for rank, doc in enumerate(doc_list, start=1):
            doc_id = doc.metadata["doc_id"]
            doc_lookup[doc_id] = doc
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    sorted_ids = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_lookup[doc_id] for doc_id, _ in sorted_ids[:top_n]]


@traceable(name="Stage 2: Cross-Encoder Reranking", run_type="retriever")
def cross_encoder_rerank(
    query: str,
    candidate_docs: list[Document],
    reranker: CrossEncoder,
    top_k: int = 3,
    min_score: float = -2.0,
) -> list[dict]:
    pairs = [(query, doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)

    scored = sorted(
        zip(candidate_docs, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    # Return clean dicts so LangSmith renders doc_id + score clearly in the dashboard
    return [
        {
            "doc_id": doc.metadata["doc_id"],
            "rerank_score": round(float(score), 4),
            "page_content": doc.page_content,
        }
        for doc, score in scored[:top_k]
        if float(score) >= min_score
    ]


@traceable(name="Stage 3: Token Budgeting", run_type="chain")
def apply_token_budget(reranked_items: list[dict], max_tokens: int = 150) -> dict:
    encoder = tiktoken.get_encoding("cl100k_base")
    selected_blocks: list[str] = []
    included_ids: list[str] = []
    skipped_ids: list[str] = []
    used_tokens = 0

    for item in reranked_items:
        block = f"[{item['doc_id']}] {item['page_content']}"
        block_tokens = len(encoder.encode(block))

        if used_tokens + block_tokens > max_tokens:
            skipped_ids.append(item["doc_id"])
            continue

        selected_blocks.append(block)
        included_ids.append(item["doc_id"])
        used_tokens += block_tokens

    return {
        "context": "\n\n---\n\n".join(selected_blocks),
        "tokens_used": used_tokens,
        "max_tokens": max_tokens,
        "included_ids": included_ids,
        "skipped_ids": skipped_ids,
    }


# ------------------------------------------------------------------
# 4. Parent Trace: Wraps the Entire Request End-to-End
# ------------------------------------------------------------------
@traceable(name="Production RAG Pipeline", run_type="chain")
def run_production_rag(
    query: str,
    faiss_store: FAISS,
    bm25_retriever: BM25Retriever,
    reranker: CrossEncoder,
    llm_chain,
) -> dict:
    # Step 1: Hybrid Search
    candidates = hybrid_retrieve(query, faiss_store, bm25_retriever, top_n=4)

    # Step 2: Rerank
    reranked = cross_encoder_rerank(query, candidates, reranker, top_k=3, min_score=-2.0)

    # Step 3: Token Budget
    budget_result = apply_token_budget(reranked, max_tokens=150)

    # Guardrail: If nothing survived reranking, don't waste an LLM call!
    if not budget_result["context"]:
        return {
            "answer": "I do not have enough relevant information in the documents to answer that.",
            "sources": [],
            "tokens_used": 0,
        }

    # Step 4: Grounded Generation (LangChain auto-traces prompt + ChatGroq + parser!)
    answer = llm_chain.invoke({
        "context": budget_result["context"],
        "question": query,
    })

    return {
        "answer": answer,
        "sources": budget_result["included_ids"],
        "tokens_used": budget_result["tokens_used"],
    }


def main():
    # Quick environment verification
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY missing in RAG/.env")

    if os.getenv("LANGSMITH_TRACING", "").lower() == "true" and os.getenv("LANGSMITH_API_KEY"):
        print(f"[LangSmith] Tracing ENABLED -> Project: '{os.getenv('LANGSMITH_PROJECT')}'")
    else:
        print("[LangSmith] Warning: Tracing is OFF or LANGSMITH_API_KEY is missing in RAG/.env.")

    # Initialize indexes, reranker, and LLM chain once at startup
    print("Initializing FAISS, BM25, Cross-Encoder, and Groq LLM...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_store = FAISS.from_documents(DOCS, embeddings)
    bm25_retriever = BM25Retriever.from_documents(DOCS, preprocess_func=clean_tokenize)
    bm25_retriever.k = 4
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a factual assistant. Answer ONLY using the provided context. "
            "Cite the [DOC-XX] ID in your answer. If the answer is missing, say you don't know.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ])
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    llm_chain = prompt | llm | StrOutputParser()

    # Run 3 diverse queries so you get 3 juicy traces in your LangSmith dashboard!
    test_queries = [
        "How do I fix ERR-4092?",
        "How many days off do I get when I am sick, and when do I need a doctor's note?",
        "Who won the 2024 NBA Finals?",  # Off-topic query: watch our reranker short-circuit it!
    ]

    for query in test_queries:
        print("\n" + "=" * 75)
        print(f"QUERY: {query}")
        result = run_production_rag(query, faiss_store, bm25_retriever, reranker, llm_chain)
        print(f"ANSWER : {result['answer']}")
        print(f"SOURCES: {result['sources']} | CONTEXT TOKENS: {result['tokens_used']}")

    print("\nDone! Open https://smith.langchain.com -> Projects -> 'production-rag-course' to inspect your traces.")


if __name__ == "__main__":
    main()