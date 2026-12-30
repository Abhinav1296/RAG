# Production RAG: Study Roadmap

| Module | Topic | What You Will Build / Master |
| :--- | :--- | :--- |
| **1** | **Debugging Basic RAG & Hybrid Search** | Figuring out why RAG gave a bad answer, combining **BM25** (exact keyword search) + **Dense Vectors** (meaning search), and merging both results using **Reciprocal Rank Fusion (RRF)**. |
| **2** | **Reranking & Token Budgeting** | Using a **Cross-Encoder Reranker** (a strict judge model) to re-score the top chunks, removing duplicate chunks, and setting token limits to keep costs and wait times low. |
| **3** | **Observability & Tracing (LangSmith)** | Seeing inside your pipeline—tracking every retrieved chunk, prompt, slow step, and token count for every single request. |
| **4** | **Production Vector Databases (Supabase / PGVector)** | Moving off local FAISS files to a real PostgreSQL vector database with metadata filtering, and understanding how costs scale. |
| **5** | **Security Guardrails & FastAPI Deployment** | Blocking **Prompt Injection** (sneaky user tricks), checking inputs/outputs, and launching your RAG system as a clean FastAPI backend. |
| **6** | **Modern Advanced RAG (2025–2026)** | Contextual Retrieval, Late Chunking, Self-Correcting Agentic RAG, GraphRAG, and Multimodal RAG. |