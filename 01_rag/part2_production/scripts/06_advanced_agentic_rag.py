import os
from pathlib import Path
from typing import TypedDict, Literal
from dotenv import load_dotenv

# 1. Load .env FIRST so LangSmith auto-traces our entire LangGraph loop!
REPO_ROOT = Path(__file__).resolve().parents[3]  # monorepo root (holds .env)
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing in RAG/.env")

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END


# ==================================================================
# PART A: CONTEXTUAL RETRIEVAL (Fixing "Orphan Chunks" Offline)
# ==================================================================
# Imagine these chunks were sliced out of longer company reports.
# Notice how Chunk 1 doesn't even mention "NovaTech" or "Q2 2026"!
RAW_DOCUMENTS_WITH_PARENT = [
    {
        "parent_summary": "NovaTech Inc. Q2 2026 Financial Earnings Report (published July 2026).",
        "chunk_text": "Revenue grew by 14% compared to the prior quarter, driven mainly by enterprise cloud renewals.",
        "doc_id": "FIN-01",
    },
    {
        "parent_summary": "Acme Engineering Incident Runbook for Payment Gateway v3.",
        "chunk_text": "If checkout fails with ERR-4092, flush Redis keys starting with 'pay_sess:' and replay the webhook.",
        "doc_id": "ENG-01",
    },
    {
        "parent_summary": "Acme HR Employee Benefits Handbook (2026 Edition).",
        "chunk_text": "Full-time staff receive 12 paid medical recovery days per year; a doctor's certificate is needed after 3 consecutive days.",
        "doc_id": "HR-01",
    },
]


def build_contextual_chunks(llm: ChatGroq, raw_items: list[dict]) -> list[Document]:
    """
    Implements Anthropic's Contextual Retrieval idea:
    Uses an LLM offline to prepend a concise 1-sentence situational header
    to every chunk BEFORE embedding it into the Vector Store.
    """
    context_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Write ONE concise sentence (max 25 words) situating the chunk within its parent document "
            "so a search engine understands who, what, and when the chunk is about. Output ONLY that sentence.",
        ),
        (
            "human",
            "Parent Document: {parent_summary}\nChunk: {chunk_text}",
        ),
    ])
    chain = context_prompt | llm | StrOutputParser()

    contextual_docs: list[Document] = []
    print("\n[OFFLINE] Running Contextual Retrieval enrichment on raw chunks...")
    for item in raw_items:
        header = chain.invoke({
            "parent_summary": item["parent_summary"],
            "chunk_text": item["chunk_text"],
        }).strip()

        # Prepend the generated context header right above the raw chunk
        enriched_text = f"Context: {header}\nContent: {item['chunk_text']}"
        print(f"  [{item['doc_id']}] Added header -> {header}")

        contextual_docs.append(
            Document(
                page_content=enriched_text,
                metadata={"doc_id": item["doc_id"], "parent": item["parent_summary"]},
            )
        )
    return contextual_docs


# ==================================================================
# PART B: SELF-CORRECTING AGENTIC RAG WITH LANGGRAPH
# ==================================================================
# 1. Define the Shared State ("Clipboard" passed between all graph nodes)
class AgenticRAGState(TypedDict):
    original_question: str
    current_query: str
    retrieved_docs: list[Document]
    is_relevant: bool
    retry_count: int
    answer: str


# Structured Output schema for our LLM-as-a-Judge Grader
class RelevanceGrade(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved documents contain facts that help answer the question, else False."
    )
    reason: str = Field(description="One brief sentence explaining the grading decision.")


def build_agentic_rag_graph(vector_store: FAISS, llm: ChatGroq):
    """Builds and compiles a cyclical, self-correcting LangGraph RAG workflow."""
    grader_llm = llm.with_structured_output(RelevanceGrade)

    # --- NODE 1: Retrieve candidate chunks using current_query ---
    def retrieve_node(state: AgenticRAGState) -> dict:
        query = state["current_query"]
        attempt = state["retry_count"] + 1
        print(f"\n  [NODE: retrieve] Attempt #{attempt} | Searching for: '{query}'")
        docs = vector_store.similarity_search(query, k=2)
        return {"retrieved_docs": docs}

    # --- NODE 2: LLM-as-a-Judge grades whether chunks actually answer the question ---
    def grade_docs_node(state: AgenticRAGState) -> dict:
        docs_text = "\n\n".join(
            f"[{d.metadata['doc_id']}] {d.page_content}" for d in state["retrieved_docs"]
        )
        grade_prompt = (
            "You are a strict relevance grader.\n"
            f"User Question: {state['original_question']}\n\n"
            f"Retrieved Documents:\n{docs_text}\n\n"
            "Do the retrieved documents actually contain information needed to answer the User Question?"
        )
        try:
            verdict: RelevanceGrade = grader_llm.invoke(grade_prompt)
            relevant = verdict.is_relevant
            reason = verdict.reason
        except Exception:
            # Safe fallback if structured parsing ever hiccups
            raw = llm.invoke(grade_prompt + "\nReply ONLY YES or NO.").content.strip().upper()
            relevant = raw.startswith("YES")
            reason = "Fallback YES/NO grading."

        status_label = "PASS (Relevant)" if relevant else "FAIL (Irrelevant)"
        print(f"  [NODE: grade_docs] {status_label} -> {reason}")
        return {"is_relevant": relevant}

    # --- NODE 3: Rewrite weak query and increment retry_count ---
    def rewrite_query_node(state: AgenticRAGState) -> dict:
        rewrite_prompt = (
            "The previous search query failed to retrieve relevant documents.\n"
            f"Original Question: {state['original_question']}\n"
            f"Failed Query: {state['current_query']}\n\n"
            "Rewrite this into a clearer, keyword-rich search query for a company knowledge base. "
            "Output ONLY the new search query string."
        )
        better_query = llm.invoke(rewrite_prompt).content.strip().strip('"')
        new_retry = state["retry_count"] + 1
        print(f"  [NODE: rewrite_query] Retry #{new_retry} | New Query: '{better_query}'")
        return {"current_query": better_query, "retry_count": new_retry}

    # --- NODE 4: Generate grounded final answer ---
    def generate_node(state: AgenticRAGState) -> dict:
        print("  [NODE: generate] Producing final grounded answer...")
        context = "\n\n---\n\n".join(
            f"[{d.metadata['doc_id']}] {d.page_content}" for d in state["retrieved_docs"]
        )
        gen_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the user's question strictly from the context below and cite [DOC-ID].\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ])
        answer = (gen_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "question": state["original_question"],
        })
        return {"answer": answer}

    # --- NODE 5: Safe fallback when max retries are exhausted ---
    def fallback_refusal_node(state: AgenticRAGState) -> dict:
        print("  [NODE: fallback_refusal] Max retries reached -> Refusing safely (no hallucination).")
        return {
            "answer": (
                "I searched the knowledge base multiple times with rewritten queries, "
                "but I could not find reliable information to answer that question."
            )
        }

    # --- CONDITIONAL EDGE (Smart Traffic Light after grade_docs) ---
    def route_after_grading(
        state: AgenticRAGState,
    ) -> Literal["generate", "rewrite_query", "fallback_refusal"]:
        if state["is_relevant"]:
            return "generate"
        if state["retry_count"] < 2:
            return "rewrite_query"
        return "fallback_refusal"

    # --- ASSEMBLE & COMPILE THE GRAPH ---
    workflow = StateGraph(AgenticRAGState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_docs", grade_docs_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("fallback_refusal", fallback_refusal_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_docs")
    workflow.add_conditional_edges(
        "grade_docs",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "fallback_refusal": "fallback_refusal",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")  # <--- The Self-Correction Loop!
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback_refusal", END)

    return workflow.compile()


def main():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Step 1: Run Contextual Retrieval enrichment + build FAISS index
    contextual_docs = build_contextual_chunks(llm, RAW_DOCUMENTS_WITH_PARENT)
    vector_store = FAISS.from_documents(contextual_docs, embeddings)

    # Step 2: Compile the Self-Correcting LangGraph Agentic RAG workflow
    rag_graph = build_agentic_rag_graph(vector_store, llm)

    # Step 3: Test two contrasting journeys through the graph!
    test_questions = [
        # Test 1: Contextual Retrieval shines -> passes Grade on Attempt #1 -> Generate!
        "How much did NovaTech's revenue grow in Q2 2026?",
        # Test 2: Missing info -> watches the graph loop twice (Rewrite -> Retrieve -> Grade) then refuse!
        "What is the Wi-Fi password for the 4th floor conference room?",
    ]

    for question in test_questions:
        print("\n" + "=" * 75)
        print(f"USER QUESTION: {question}")
        print("=" * 75)

        initial_state: AgenticRAGState = {
            "original_question": question,
            "current_query": question,
            "retrieved_docs": [],
            "is_relevant": False,
            "retry_count": 0,
            "answer": "",
        }

        # recursion_limit is a safety seatbelt against accidental infinite loops
        final_state = rag_graph.invoke(initial_state, config={"recursion_limit": 15})
        print(f"\nFINAL ANSWER (after {final_state['retry_count']} rewrite(s)):")
        print(final_state["answer"])


if __name__ == "__main__":
    main()