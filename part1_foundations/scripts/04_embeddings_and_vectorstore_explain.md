### Imports (`HuggingFaceEmbeddings`, `FAISS`)
- `HuggingFaceEmbeddings` is LangChain's official connector that wraps `SentenceTransformers` (a Python library for running local open-source embedding models without paying API fees).
- `FAISS` is LangChain's wrapper around Meta's FAISS engine that stores both your vectors and the matching `Document` objects.

### Section 1 (`INDEX_DIR = BASE_DIR / "vector_store" / "faiss_index"`)
- Sets up a clean folder path inside your project root where the saved database files will live.

### Section 2 (Load + Split)
- Reuses your Module 2 & 3 pipeline so `chunks` is ready as a `list[Document]`.

### Section 3 (`HuggingFaceEmbeddings(model_name=...)`)
- Loads `all-MiniLM-L6-v2`, one of the most widely used lightweight bi-encoder embedding models (a model that encodes a chunk or a question independently into a single vector). It runs smoothly on a regular laptop CPU with no GPU required.

### Section 4 (`embeddings.embed_query(...)`)
- Runs the embedding model on a single test string just so you can inspect the raw output. You will see `len(sample_vector)` print `384` and the first 5 decimal numbers (positive and negative floats).

### Section 5 (`FAISS.from_documents(chunks, embeddings)`)
- This single line does three jobs under the hood:
  1. Extracts `page_content` from every chunk.
  2. Passes all of them through `embeddings` to generate 384-dimensional vectors.
  3. Inserts those vectors into a searchable FAISS index while linking each vector ID to its original `Document` (including its metadata).

### Section 6 (`INDEX_DIR.mkdir(...)` & `.save_local(...)`)
- `mkdir(parents=True, exist_ok=True)` creates `vector_store/faiss_index/` automatically if it doesn't exist yet (and doesn't crash if it already exists).
- `save_local()` writes two files to disk:
  - `index.faiss` → the pure binary math index containing all the vectors.
  - `index.pkl` → a pickle file (Python's format for saving Python objects to disk) storing the actual text (`page_content`) and metadata linked to each vector ID.

### Section 7 (`FAISS.load_local(..., allow_dangerous_deserialization=True)`)
- Reloads both files back into memory without re-running the embedding model on your documents.
- **Why `allow_dangerous_deserialization=True`?** Deserialization (reconstructing Python objects from a saved `.pkl` file) can run malicious code if you load an untrusted `.pkl` file downloaded from a stranger on the internet. LangChain forces you to set this flag to `True` as a safety check confirming *"Yes, I created this `.pkl` file myself and I trust it."*
- Notice you still pass `embeddings=embeddings` into `load_local()`—not to re-embed your documents, but so `reloaded_store` knows which model to use to embed future user queries.

### Section 8 (`similarity_search_with_score(query, k=2)`)
- Embeds `query` into 384 numbers, searches the FAISS index for the `k=2` closest chunks (top-k retrieval, meaning "fetch the top k nearest matches"), and returns a list of `(doc, score)` tuples (paired values).
- `{score:.4f}` formats the decimal number to 4 decimal places. Because FAISS uses L2 distance by default, the lower the score, the stronger the match.