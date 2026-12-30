# Modular RAG Pipeline — Beginner's Demo Guide

Instead of dumping all your code into one giant file, software engineers use **Separation of Concerns**: a design rule where each file has **one clear job**. 

Think of it like a restaurant kitchen—one station chops vegetables, another cooks, and another plates the food. If you want to swap your database or AI model later, you only edit **one file**, and the rest of your app stays untouched.

---

## 1. Project Folder Structure

```text
RAG/
├── .env                         # Stores your secret GROQ_API_KEY
├── .venv/                       # Your Python virtual environment
├── data/                        # Drop your .txt and .pdf files here
├── src/                         # Modular RAG package (each file = 1 job)
│   ├── __init__.py              # Marks src/ as a Python package
│   ├── data_loader.py           # Reads .txt and .pdf files from disk
│   ├── embedding.py             # Splits text into chunks & loads embedding model
│   ├── vectorstore.py           # Builds, saves, loads, and searches FAISS
│   └── search.py                # Connects FAISS to the LLM with guardrails
├── vector_store/
│   └── faiss_index/             # Auto-created & reused across runs
├── app.py                       # Main entry point to run the chat app
└── requirements.txt
```

---

## 2. Setup

Open your terminal in the `RAG/` root folder with your virtual environment (`(.venv)`) active, and create the `src` folder:

```bash
mkdir src
```

---

## 3. Building Each File

### File 1: `src/__init__.py`
Create an **empty** file named `__init__.py` inside `RAG/src/`.

**Why it matters:**  
`__init__.py` is a special Python marker file. Even when completely empty, it tells Python: *"Treat this `src/` folder as a **Package**."* This allows you to import code cleanly across your project using dot notation (e.g., `from src.search import RAGSearch`).

---

### File 2: `src/data_loader.py`
**Job:** Only reads `.txt` and `.pdf` files from disk into LangChain `Document` objects.

```python
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader


def load_all_documents(data_dir: str | Path) -> list[Document]:
    """Load all .txt and .pdf files recursively from data_dir into Documents."""
    data_path = Path(data_dir).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    documents: list[Document] = []

    # 1. Load all .txt files if any exist
    if list(data_path.rglob("*.txt")):
        txt_loader = DirectoryLoader(
            path=str(data_path),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        txt_docs = txt_loader.load()
        print(f"[DataLoader] Loaded {len(txt_docs)} .txt Document(s)")
        documents.extend(txt_docs)

    # 2. Load all .pdf files if any exist
    if list(data_path.rglob("*.pdf")):
        pdf_loader = DirectoryLoader(
            path=str(data_path),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        )
        pdf_docs = pdf_loader.load()
        print(f"[DataLoader] Loaded {len(pdf_docs)} .pdf page Document(s)")
        documents.extend(pdf_docs)

    print(f"[DataLoader] Total Documents loaded: {len(documents)}")
    return documents
```

**Beginner Breakdown:**
- **Type Hints (`data_dir: str | Path -> list[Document]`):** Optional labels that tell you (and your code editor) what data goes in (a string or `Path`) and what comes out (a list of `Document` objects).
- **Fail-Fast Check (`if not data_path.exists()`):** Catches a missing folder immediately with a clear error instead of crashing mysteriously later.
- **Recursive Glob (`rglob("*.txt")`):** Searches the folder *and* all subfolders inside it. Checking this first ensures the code cleanly skips PDF loading if you don't have any PDFs yet.
- **`.extend()`:** Adds every item from `txt_docs` and `pdf_docs` into one flat list (unlike `.append()`, which would accidentally nest a list inside a list).

---

### File 3: `src/embedding.py`
**Job:** Splits documents into smaller chunks and loads the embedding model.

```python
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
```

**Beginner Breakdown:**
- **Class (`class EmbeddingPipeline`):** A reusable blueprint that bundles settings and functions together into one object.
- **Constructor (`__init__`):** The setup function that runs automatically the moment you create an `EmbeddingPipeline`. It sets default values (`chunk_size=500`, `chunk_overlap=100`, `all-MiniLM-L6-v2`) that you can easily override later.
- **Why load the model inside `__init__`?** Loading an AI model into RAM takes 1–2 seconds. Doing it once here means you can ask 100 questions in a row without reloading the model.
- **Method (`chunk_documents`):** A function living inside a class that splits raw documents into smaller overlapping chunks while keeping their metadata (like filename and page number).

---

### File 4: `src/vectorstore.py`
**Job:** Builds, saves, loads, and searches the local FAISS vector database.

```python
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
```

**Beginner Breakdown:**
- **`self.store = None`:** Starts empty until you either build a new database or load an existing one.
- **`exists()`:** Checks if both required FAISS files (`index.faiss` and `index.pkl`) are already on disk so your app can skip slow re-embedding.
- **`build_and_save()` vs `load()`:** `build_and_save()` embeds all chunks and saves them to disk; `load()` reads them back in milliseconds.
- **Defensive Programming (`if self.store is None`):** Prevents cryptic crashes by giving a clear, human-readable error if you try to search before loading the database.

---

### File 5: `src/search.py`
**Job:** Acts as the **Orchestrator** (project manager) connecting the data loader, embeddings, FAISS, and the Groq LLM with strict guardrails.

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore


class RAGSearch:
    """End-to-end orchestrator connecting DataLoader, Embeddings, FAISS, and Groq LLM."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        persist_dir: str | Path = "vector_store/faiss_index",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama-3.3-70b-versatile",
        rebuild_index: bool = False,
    ):
        # 1. Load environment variables (.env)
        load_dotenv()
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

        # Build context block & collect source citations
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
```

**Beginner Breakdown:**
- **Smart Caching (`rebuild_index`):** On normal runs (`rebuild_index=False`), it loads the saved FAISS index immediately. Whenever you add new files to `RAG/data/`, flip `rebuild_index=True` once to re-index everything.
- **Human-Friendly Page Numbers (`page + 1`):** `PyPDFLoader` starts counting at `0` (`page 0` = Page 1). Adding `1` makes citations readable.
- **Clean Numbers (`round(float(score), 4)`):** Converts FAISS's NumPy math format (`np.float32`) into a standard Python float so it prints cleanly and works with JSON/APIs later.
- **Returning a `dict` instead of `print()`:** Returning `{"answer": ..., "sources": ...}` lets you plug this exact same class into a terminal app, a web UI, or a FastAPI backend without changing a single line of `src/`.

---

### File 6: `app.py` (Inside `RAG/` root folder)
**Job:** The **Entry Point**—the single main file you run to start the chat application.

```python
from pathlib import Path
from src.search import RAGSearch


def main():
    base_dir = Path(__file__).resolve().parent

    # Set rebuild_index=True whenever you add/edit files inside RAG/data/
    rag = RAGSearch(
        data_dir=base_dir / "data",
        persist_dir=base_dir / "vector_store" / "faiss_index",
        rebuild_index=True,
    )

    print("\n" + "=" * 55)
    print("RAG Assistant Ready! Type your question (or 'exit' to quit).")
    print("=" * 55)

    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = rag.search_and_summarize(query, top_k=3)

        print("\nAssistant:", result["answer"])
        print("Sources:")
        for s in result["sources"]:
            print(f"  - {s['source']} (L2 distance: {s['l2_distance']})")


if __name__ == "__main__":
    main()
```

**Beginner Breakdown:**
- **`rebuild_index=True` on first run:** Builds your index from `RAG/data/`. After the first run, change it to `False` for instant startup.
- **`while True:` loop:** Creates a simple **CLI (Command-Line Interface)** so you can ask multiple questions in a row without restarting Python or reloading the model.
- **`if __name__ == "__main__":`:** A standard Python guard meaning: *"Only run `main()` if someone executes `python app.py` directly—don't run it if another file imports something from `app.py`."*

---

## 4. Run the Demo

From your `RAG/` root folder with `(.venv)` active:

```bash
python app.py
```

**Quick Tests to Try:**
1. Ask a question directly answered by your `.txt` or `.pdf` files.
2. Ask an unrelated question (e.g., *"What is the capital of France?"*) to verify the guardrail refuses to guess.
3. Type `exit`, change `rebuild_index=False` in `app.py`, and run `python app.py` again to see how fast it starts from the cached index.
