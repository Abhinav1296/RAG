# Part 2 — Production RAG

Roadmap: [notes/production_roadmap.md](../notes/production_roadmap.md). Concept guide: [notes/05_part2_production_rag_guide.md](../notes/05_part2_production_rag_guide.md). Shared at the repo root: `.venv/`, `.env`, `requirements.txt`. Local data lives in `01_rag/data/` and `01_rag/vector_store/`.

| # | Module | Script (`scripts/`) | Walkthrough (`explain/`) | Needs in `.env` |
|---|--------|---------------------|--------------------------|-----------------|
| 1 | Debugging naive RAG & hybrid search (BM25 + dense + RRF) | `01_debugging_and_hybrid_search.py` | [01](explain/01_debugging_and_hybrid_search.md) | — (local only) |
| 2 | Reranking & token budgeting | `02_reranking_and_token_budgeting.py` | [02](explain/02_reranking_and_token_budgeting.md) | — (local only) |
| 3 | Observability & tracing (LangSmith) | `03_observability_langsmith.py` | [03](explain/03_observability_langsmith.md) | `GROQ_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` |
| 4 | Production vector DB (Supabase / pgvector) | `04_pgvector_supabase.py` | [04](explain/04_pgvector_supabase.md) | `DATABASE_URL` |
| 5 | Security guardrails & FastAPI | `05_security_and_fastapi.py` | [05](explain/05_security_and_fastapi.md) | `GROQ_API_KEY` |
| 6 | Modern advanced RAG (contextual retrieval, agentic RAG with LangGraph) | `06_advanced_agentic_rag.py` | [06](explain/06_advanced_agentic_rag.md) | `GROQ_API_KEY` |

Run from the repo root with `.venv` active (paths resolve from each file's location, so any directory works):

```powershell
python 01_rag/part2_production/scripts/01_debugging_and_hybrid_search.py
```

Module 5 starts a local API server on `http://127.0.0.1:8000`; stop it with Ctrl+C.
