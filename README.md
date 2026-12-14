# RAG — Revision Dashboard

Part 1 (Foundations) is archived in `part1_foundations/`; Part 2 (Production RAG) goes in `part2_production/`.
Shared at the root: `.venv/`, `.env` (needs `GROQ_API_KEY`), `data/`, `vector_store/`, `requirements.txt`.

## Revision Roadmap

| # | Note | Script (in `part1_foundations/scripts/`) | Walkthrough |
|---|------|------------------------------------------|-------------|
| 1 | [What is RAG](notes/01_what_is_rag.md) | — | — |
| 2 | [What is LangChain](notes/02_what_is_langchain.md) | `01_document_basics.py` | — |
| 3 | [Part 1 RAG guide](notes/03_part1_rag_guide.md) | `02_data_loaders.py` | [explain](part1_foundations/scripts/02_data_loaders_explain.md) |
| 3 | (same guide) | `03_chunking.py` | [explain](part1_foundations/scripts/03_chunking_explain.md) |
| 3 | (same guide) | `04_embeddings_and_vectorstore.py` | [explain](part1_foundations/scripts/04_embeddings_and_vectorstore_explain.md) |
| 3 | (same guide) | `05_rag_generation.py` (needs `GROQ_API_KEY` + index from script 04) | [explain](part1_foundations/scripts/05_rag_generation_explain.md) |
| 4 | [Modular app demo notes](notes/04_demo_notes.md) | `modular_app/app.py` | — |

> Note: `notes/04_demo_notes.md` was written before the reorganisation, so its paths (`src/`, `app.py`) mean `part1_foundations/modular_app/src` and `.../app.py`.

## Run commands

From the `RAG/` root, with `.venv` activated (`.\.venv\Scripts\Activate.ps1`):

```powershell
python part1_foundations/scripts/01_document_basics.py
python part1_foundations/scripts/02_data_loaders.py
python part1_foundations/scripts/03_chunking.py
python part1_foundations/scripts/04_embeddings_and_vectorstore.py
python part1_foundations/scripts/05_rag_generation.py
python part1_foundations/modular_app/app.py
```

Paths resolve from each file's own location, so these also work from any other directory.
`app.py` is interactive (type `exit` to quit) and currently rebuilds the index on every start (`rebuild_index=True`).
