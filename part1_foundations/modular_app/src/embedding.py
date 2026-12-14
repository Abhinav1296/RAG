from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingPipeline:
    """Handles document chunking and manages the HuggingFace embedding model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[EmbeddingPipeline] Loading model: {self.model_name}")
        self.embeddings = HuggingFaceEmbeddings(model_name=self.model_name)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Split raw Documents into overlapping chunks while preserving metadata."""
        chunks = self.splitter.split_documents(documents)
        print(f"[EmbeddingPipeline] Split {len(documents)} doc(s) into {len(chunks)} chunk(s)")
        return chunks