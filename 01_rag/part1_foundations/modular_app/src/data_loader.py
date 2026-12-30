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