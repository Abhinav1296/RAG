from pathlib import Path
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)

# Resolve RAG/data reliably regardless of current working directory
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TEXT_DIR = DATA_DIR / "text_files"

# 1. Load a single .txt file
print("=== 1. TextLoader (Single File) ===")
txt_loader = TextLoader(str(TEXT_DIR / "python_intro.txt"), encoding="utf-8")
txt_docs = txt_loader.load()
print(f"Loaded {len(txt_docs)} document(s)")
print("Content:", txt_docs[0].page_content[:120], "...")
print("Metadata:", txt_docs[0].metadata)

# 2. Load an entire directory of .txt files using DirectoryLoader
print("\n=== 2. DirectoryLoader (All .txt files recursively) ===")
dir_loader = DirectoryLoader(
    path=str(TEXT_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
dir_docs = dir_loader.load()
print(f"Loaded {len(dir_docs)} document(s) from folder")
for i, doc in enumerate(dir_docs, start=1):
    print(f"  Doc {i} | Source: {doc.metadata['source']} | Chars: {len(doc.page_content)}")

# 3. Memory-safe streaming with lazy_load()
print("\n=== 3. lazy_load() (Generator Pattern) ===")
for doc in dir_loader.lazy_load():
    print(f"  Streamed: {Path(doc.metadata['source']).name} ({len(doc.page_content)} chars)")

# 4. Load a PDF file (1 Document per page) if you placed any .pdf in data/
pdf_files = list(DATA_DIR.glob("*.pdf"))
if pdf_files:
    print(f"\n=== 4. PyPDFLoader ({pdf_files[0].name}) ===")
    pdf_loader = PyPDFLoader(str(pdf_files[0]))
    pdf_docs = pdf_loader.load()
    print(f"Total pages loaded as Documents: {len(pdf_docs)}")
    print("Page 1 Metadata:", pdf_docs[0].metadata)
    print("Page 1 Preview:", pdf_docs[0].page_content[:200].replace("\n", " "))
else:
    print("\n=== 4. PyPDFLoader ===")
    print("No .pdf found in RAG/data/. Drop any small PDF there and re-run to inspect page-wise Documents.")
