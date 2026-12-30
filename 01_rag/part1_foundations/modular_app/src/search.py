import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore

# search.py -> src -> modular_app -> part1_foundations -> 01_rag -> repo root
RAG_DIR = Path(__file__).resolve().parents[3]    # 01_rag/ (holds data/ and vector_store/)
REPO_ROOT = Path(__file__).resolve().parents[4]  # monorepo root (holds .env)


class RAGSearch:
    """End-to-end orchestrator connecting DataLoader, Embeddings, FAISS, and Groq LLM."""

    def __init__(
        self,
        data_dir: str | Path = RAG_DIR / "data",
        persist_dir: str | Path = RAG_DIR / "vector_store" / "faiss_index",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama-3.3-70b-versatile",
        rebuild_index: bool = False,
    ):
        # 1. Load environment variables (.env)
        load_dotenv(REPO_ROOT / ".env")
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY missing. Check your RAG/.env file.")

        # 2. Initialize Embedding Pipeline & Vector Store
        self.embedding_pipeline = EmbeddingPipeline(model_name=embedding_model)
        self.vector_store = FaissVectorStore(
            persist_dir=persist_dir,
            embeddings=self.embedding_pipeline.embeddings,
        )

        # 3. Smart Caching: Load from disk if available, otherwise build from scratch
        if self.vector_store.exists() and not rebuild_index:
            self.vector_store.load()
        else:
            raw_docs = load_all_documents(data_dir)
            chunks = self.embedding_pipeline.chunk_documents(raw_docs)
            self.vector_store.build_and_save(chunks)

        # 4. Initialize LLM + Strict Grounded Prompt
        self.llm = ChatGroq(model=llm_model, temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a factual assistant. Answer the user's question ONLY using "
                "the provided context below. If the context does not contain the answer, "
                "say: 'I do not have enough information in the provided documents to answer that.'\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ])

    def search_and_summarize(self, query: str, top_k: int = 3) -> dict:
        """Retrieve relevant chunks and generate a grounded LLM response with sources."""
        results = self.vector_store.query(query, top_k=top_k)

        if not results:
            return {"answer": "No relevant documents found.", "sources": []}

        # Build context block & collect unique source citations
        context_parts = []
        sources = []
        for doc, score in results:
            source_name = Path(doc.metadata.get("source", "unknown")).name
            page = doc.metadata.get("page")
            label = f"{source_name} (page {page + 1})" if page is not None else source_name
            context_parts.append(f"\n{doc.page_content}")
            sources.append({"source": label, "l2_distance": round(float(score), 4)})

        context_text = "\n\n---\n\n".join(context_parts)

        # Augment prompt and call LLM
        messages = self.prompt.invoke({"context": context_text, "question": query})
        response = self.llm.invoke(messages)

        return {
            "answer": response.content,
            "sources": sources,
        }