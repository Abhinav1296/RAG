from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Define clean paths inside RAG/
RAG_DIR = Path(__file__).resolve().parents[2]  # 01_rag/ (holds data/ and vector_store/)
TEXT_DIR = RAG_DIR / "data" / "text_files"
INDEX_DIR = RAG_DIR / "vector_store" / "faiss_index"

# 2. Load and chunk documents (Modules 2 & 3)
loader = DirectoryLoader(
    path=str(TEXT_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
raw_docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=30,
)
chunks = splitter.split_documents(raw_docs)
print(f"Loaded {len(raw_docs)} doc(s) -> Split into {len(chunks)} chunk(s)")

# 3. Initialize a free local Embedding Model (runs on your CPU)
print("\nLoading embedding model (first run downloads ~90MB once)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Peek inside ONE raw embedding vector so you can see what it actually looks like
sample_vector = embeddings.embed_query("What is RAG?")
print(f"Vector dimensions (length): {len(sample_vector)}")
print(f"First 5 numbers of vector : {sample_vector[:5]}")

# 5. Embed all chunks & store them in a FAISS Vector Store
vector_store = FAISS.from_documents(chunks, embeddings)

# 6. Persist (save) the vector store to disk so we don't have to rebuild it every time
INDEX_DIR.mkdir(parents=True, exist_ok=True)
vector_store.save_local(str(INDEX_DIR))
print(f"\nSaved FAISS index to: {INDEX_DIR}")

# 7. Simulate a fresh run: Reload the saved vector store directly from disk
reloaded_store = FAISS.load_local(
    folder_path=str(INDEX_DIR),
    embeddings=embeddings,
    allow_dangerous_deserialization=True,
)
print("Reloaded FAISS index from disk successfully!")

# 8. Run a Semantic Similarity Search (top-k retrieval)
query = "How does RAG answer private company questions without retraining?"
results = reloaded_store.similarity_search_with_score(query, k=2)

print(f"\n=== Query: '{query}' ===")
for rank, (doc, score) in enumerate(results, start=1):
    print(f"\nResult #{rank} | L2 Distance Score: {score:.4f} (lower = closer match)")
    print("Matched Chunk:", doc.page_content)
    print("Source File  :", Path(doc.metadata["source"]).name)