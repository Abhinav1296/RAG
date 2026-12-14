from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Locate RAG/data reliably
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TEXT_DIR = DATA_DIR / "text_files"

# 2. Load the text files from Module 2
loader = DirectoryLoader(
    path=str(TEXT_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
raw_docs = loader.load()
print(f"Loaded {len(raw_docs)} raw Document(s) from text_files/")

# 3. Configure RecursiveCharacterTextSplitter
# Using small sizes (120 / 30) here ONLY so you can visibly see our short sample files split.
# For real PDFs/articles, typical defaults are chunk_size=1000, chunk_overlap=200.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=30,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)

# 4. Split Documents into smaller chunk Documents
chunks = text_splitter.split_documents(raw_docs)
print(f"Split into {len(chunks)} chunk Document(s)\n")

# 5. Inspect every chunk, its length, overlap, and inherited metadata
for idx, chunk in enumerate(chunks, start=1):
    print(f"--- Chunk {idx} (len={len(chunk.page_content)}) ---")
    print("Text    :", repr(chunk.page_content))
    print("Metadata:", chunk.metadata)

# 6. Bonus: If you placed a PDF in RAG/data/, test realistic production chunk sizes on it
pdf_files = list(DATA_DIR.glob("*.pdf"))
if pdf_files:
    pdf_docs = PyPDFLoader(str(pdf_files[0])).load()
    prod_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    pdf_chunks = prod_splitter.split_documents(pdf_docs)
    print(f"\n=== PDF Test ({pdf_files[0].name}) ===")
    print(f"Original pages: {len(pdf_docs)} -> Total chunks: {len(pdf_chunks)}")
    print("Sample Chunk 1 Metadata:", pdf_chunks[0].metadata)