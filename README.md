# RAG — Revision Dashboard

Part 1 (Foundations) lives in `part1_foundations/`; Part 2 (Production RAG) in `part2_production/`.
Study roadmaps: [foundation](notes/foundation_roadmap.md) · [production](notes/production_roadmap.md).
Shared at the root: `.venv/`, `.env` (needs `GROQ_API_KEY`), `data/`, `vector_store/`, `requirements.txt`.

## Part 1 — Foundations

Scripts in `part1_foundations/scripts/`, walkthroughs in `part1_foundations/explain/`.

| # | Note | Script (in `part1_foundations/scripts/`) | Walkthrough |
|---|------|------------------------------------------|-------------|
| 1 | [What is RAG](notes/01_what_is_rag.md) | — | — |
| 2 | [What is LangChain](notes/02_what_is_langchain.md) | `01_document_basics.py` | — |
| 3 | [Part 1 RAG guide](notes/03_part1_rag_guide.md) | `02_data_loaders.py` | [explain](part1_foundations/explain/02_data_loaders.md) |
| 3 | (same guide) | `03_chunking.py` | [explain](part1_foundations/explain/03_chunking.md) |
| 3 | (same guide) | `04_embeddings_and_vectorstore.py` | [explain](part1_foundations/explain/04_embeddings_and_vectorstore.md) |
| 3 | (same guide) | `05_rag_generation.py` (needs `GROQ_API_KEY` + index from script 04) | [explain](part1_foundations/explain/05_rag_generation.md) |
| 4 | [Modular app demo notes](notes/04_demo_notes.md) | `modular_app/app.py` | — |

> Note: `notes/04_demo_notes.md` was written before the reorganisation, so its paths (`src/`, `app.py`) mean `part1_foundations/modular_app/src` and `.../app.py`.

## Part 2 — Production RAG

Concept guide: [notes/05_part2_production_rag_guide.md](notes/05_part2_production_rag_guide.md). Scripts in `part2_production/scripts/`, walkthroughs in `part2_production/explain/`. Full table (with required `.env` keys): [part2_production/README.md](part2_production/README.md).

| # | Module | Script | Walkthrough |
|---|--------|--------|-------------|
| 1 | Hybrid search (BM25 + dense + RRF) | `01_debugging_and_hybrid_search.py` | [explain](part2_production/explain/01_debugging_and_hybrid_search.md) |
| 2 | Reranking & token budgeting | `02_reranking_and_token_budgeting.py` | [explain](part2_production/explain/02_reranking_and_token_budgeting.md) |
| 3 | Observability (LangSmith) | `03_observability_langsmith.py` | [explain](part2_production/explain/03_observability_langsmith.md) |
| 4 | Supabase / pgvector | `04_pgvector_supabase.py` | [explain](part2_production/explain/04_pgvector_supabase.md) |
| 5 | Security & FastAPI | `05_security_and_fastapi.py` | [explain](part2_production/explain/05_security_and_fastapi.md) |
| 6 | Advanced agentic RAG (LangGraph) | `06_advanced_agentic_rag.py` | [explain](part2_production/explain/06_advanced_agentic_rag.md) |

## Run commands

From the `RAG/` root, with `.venv` activated (`.\.venv\Scripts\Activate.ps1`):

```powershell
python part1_foundations/scripts/01_document_basics.py
python part1_foundations/scripts/02_data_loaders.py
python part1_foundations/scripts/03_chunking.py
python part1_foundations/scripts/04_embeddings_and_vectorstore.py
python part1_foundations/scripts/05_rag_generation.py
python part1_foundations/modular_app/app.py
python part2_production/scripts/01_debugging_and_hybrid_search.py
python part2_production/scripts/02_reranking_and_token_budgeting.py
python part2_production/scripts/03_observability_langsmith.py
python part2_production/scripts/04_pgvector_supabase.py
python part2_production/scripts/05_security_and_fastapi.py
python part2_production/scripts/06_advanced_agentic_rag.py
```

Paths resolve from each file's own location, so these also work from any other directory.
`app.py` is interactive (type `exit` to quit) and currently rebuilds the index on every start (`rebuild_index=True`).
