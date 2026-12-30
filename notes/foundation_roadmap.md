# RAG Foundation: Study Roadmap

| Module | Topic | What You Will Build / Master |
| :--- | :--- | :--- |
| **1** | **RAG Basics & Document Structure** | Why AIs make things up, the 2-pipeline setup, and LangChain's `Document` object (`page_content` + `metadata`). |
| **2** | **Loading Your Data (Loaders)** | Reading `.txt`, `.pdf`, and full folders into standard `Document` lists (`TextLoader`, `PyPDFLoader`, `DirectoryLoader`). |
| **3** | **Chunking Strategies** | Splitting large files with `RecursiveCharacterTextSplitter` and tuning `chunk_size` vs. `chunk_overlap`. |
| **4** | **Embeddings & Vector Stores** | Turning chunks into numbers (vectors) and saving/reloading a vector index (`ChromaDB` & `FAISS`). |
| **5** | **Retrieval, Augmentation & Generation** | Running similarity search, pasting context into prompts, and generating accurate answers with an LLM (Groq / any OpenAI-compatible API). |
| **6** | **Clean Project Structure (`src/` + `app.py`)** | Turning messy notebook code into clean, separate files: `data_loader.py`, `embedding.py`, `vectorstore.py`, `search.py`, and `app.py`. |
