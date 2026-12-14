from pathlib import Path
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


class FaissVectorStore:
    """Manages building, saving, loading, and querying a local FAISS vector index."""

    def __init__(self, persist_dir: str | Path, embeddings: HuggingFaceEmbeddings):
        self.persist_dir = Path(persist_dir)
        self.embeddings = embeddings
        self.store: FAISS | None = None

    def exists(self) -> bool:
        """Check whether a saved FAISS index already exists on disk."""
        return (self.persist_dir / "index.faiss").exists() and (
            self.persist_dir / "index.pkl"
        ).exists()

    def build_and_save(self, chunks: list[Document]) -> None:
        """Embed chunks into a new FAISS index and persist it to disk."""
        if not chunks:
            raise ValueError("Cannot build FAISS index from an empty chunk list.")

        print(f"[VectorStore] Building FAISS index from {len(chunks)} chunk(s)...")
        self.store = FAISS.from_documents(chunks, self.embeddings)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(self.persist_dir))
        print(f"[VectorStore] Saved index to {self.persist_dir}")

    def load(self) -> None:
        """Load an existing FAISS index directly from disk."""
        if not self.exists():
            raise FileNotFoundError(f"No FAISS index found in {self.persist_dir}")

        print(f"[VectorStore] Loading existing index from {self.persist_dir}")
        self.store = FAISS.load_local(
            folder_path=str(self.persist_dir),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def query(self, query_text: str, top_k: int = 3) -> list[tuple[Document, float]]:
        """Run semantic similarity search and return top_k (Document, L2_score) pairs."""
        if self.store is None:
            raise RuntimeError("Vector store not initialized. Call load() or build_and_save() first.")

        return self.store.similarity_search_with_score(query_text, k=top_k)