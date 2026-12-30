import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Load secret keys from RAG/.env into environment variables
RAG_DIR = Path(__file__).resolve().parents[2]    # 01_rag/ (holds data/ and vector_store/)
REPO_ROOT = Path(__file__).resolve().parents[3]  # monorepo root (holds .env)
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found! Check your RAG/.env file.")

# 2. Load the SAME embedding model and persisted FAISS index from Module 4
INDEX_DIR = RAG_DIR / "vector_store" / "faiss_index"
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store = FAISS.load_local(
    folder_path=str(INDEX_DIR),
    embeddings=embeddings,
    allow_dangerous_deserialization=True,
)

# 3. Turn the Vector Store into a standardized Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

# 4. Initialize the LLM (Groq)
# temperature=0 keeps answers factual and deterministic (low creativity)
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

# 5. Build a strict grounded Prompt Template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful, factual assistant. Answer the user's question ONLY using "
        "the provided context below. If the answer is not in the context, say: "
        "'I do not have enough information in the provided documents to answer that.'\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])


# Helper function: combines a list of Document chunks into one clean text block
def format_docs(docs):
    return "\n\n---\n\n".join(
        f"\n{doc.page_content}"
        for doc in docs
    )


# ============================================================
# APPROACH A: Explicit Step-by-Step (Zero Magic, Easy to Debug)
# ============================================================
def ask_rag_explicit(question: str):
    # Step 1: Retrieve top-k relevant Document chunks
    retrieved_docs = retriever.invoke(question)

    # Step 2: Format retrieved Documents into a single context string
    context_text = format_docs(retrieved_docs)

    # Step 3: Augment (fill in {context} and {question} inside the prompt)
    final_messages = prompt.invoke({"context": context_text, "question": question})

    # Step 4: Generate (send prompt to Groq LLM)
    ai_message = llm.invoke(final_messages)

    return ai_message.content, retrieved_docs


# ============================================================
# APPROACH B: Modern LCEL Chain (Same Logic, Production Style)
# ============================================================
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


if __name__ == "__main__":
    # Test 1: Answerable from your documents (Approach A)
    q1 = "Which frameworks make Python great for building production RAG pipelines?"
    answer, sources = ask_rag_explicit(q1)
    print("=== TEST 1 (Explicit Step-by-Step) ===")
    print("Question:", q1)
    print("Answer  :", answer)
    print("Sources :", list({Path(d.metadata["source"]).name for d in sources}))

    # Test 2: Answerable via LCEL Chain (Approach B)
    q2 = "How does RAG handle private company data without retraining the model?"
    print("\n=== TEST 2 (Modern LCEL Chain) ===")
    print("Question:", q2)
    print("Answer  :", rag_chain.invoke(q2))

    # Test 3: Hallucination / Grounding Check (NOT in your documents!)
    q3 = "What is the capital of France?"
    print("\n=== TEST 3 (Grounding Test - Should Refuse!) ===")
    print("Question:", q3)
    print("Answer  :", rag_chain.invoke(q3))