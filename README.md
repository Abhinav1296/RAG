# AI Engineering Monorepo — Master Roadmap

One repo, one shared environment. `.venv/`, `.env` and `requirements.txt` live at the root; each topic gets its own numbered folder.

| # | Folder | Topic | Status |
|---|--------|-------|--------|
| 1 | [`01_rag/`](01_rag/README.md) | Retrieval-Augmented Generation: foundations + production (hybrid search, reranking, LangSmith, pgvector, FastAPI, agentic RAG) | ✅ Completed |
| 2 | [`02_langchain/`](02_langchain/README.md) | LangChain in depth: LCEL, streaming and batching, structured outputs, tool calling, `create_agent`, memory and middleware | 🚧 In progress (modules 1–4 done) |
| 3 | [`03_langgraph/`](03_langgraph/README.md) | LangGraph: state and reducers, routing, parallel branches, ReAct agent from scratch | 🚧 In progress (modules 1–2 done) |
| 4 | [`04_mcp/`](04_mcp/README.md) | Model Context Protocol servers and clients | ⏳ Planned |
| 5 | [`05_multi_agent/`](05_multi_agent/README.md) | Multi-agent systems | ⏳ Planned |
| 6 | [`06_enterprise_capstone/`](06_enterprise_capstone/README.md) | Enterprise capstone project combining everything | ⏳ Planned |

## What's in `01_rag/`

| Part | Modules | Start here |
|------|---------|------------|
| Part 1 — Foundations | documents, loaders, chunking, embeddings + FAISS, grounded generation, modular app | [`01_rag/part1_foundations`](01_rag/part1_foundations) |
| Part 2 — Production RAG | hybrid search, reranking, observability, pgvector, security + FastAPI, agentic RAG | [`01_rag/part2_production`](01_rag/part2_production/README.md) |

Study notes and roadmaps: [`01_rag/notes/`](01_rag/notes). Full module tables and run commands: [`01_rag/README.md`](01_rag/README.md).

## Setup

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and fill in your own keys (`GROQ_API_KEY`, the `LANGSMITH_*` values and `DATABASE_URL`). `.env`, `.venv/`, vector indexes and personal PDFs are git-ignored.
