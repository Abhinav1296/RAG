# 02 — LangChain (modules 1–4 done)

Modern LangChain building blocks, using Groq. `.venv/`, `.env` and `requirements.txt` are shared at the repo root. Every script needs `GROQ_API_KEY` in the root `.env`; LangSmith tracing turns on automatically if the `LANGSMITH_*` values are set.

| # | Module | Script (`scripts/`) | Walkthrough (`explain/`) |
|---|--------|---------------------|--------------------------|
| 1 | LCEL, streaming & batching: `init_chat_model`, `.stream()`, `.batch()`, `RunnableLambda`, `RunnableParallel` | `01_lcel_streaming_batching.py` | [01](explain/01_lcel_streaming_batching.md) |
| 2 | Structured outputs: Pydantic schemas with `.with_structured_output()` | `02_structured_outputs.py` | [02](explain/02_structured_outputs.md) |
| 3 | Tool calling: `@tool`, `args_schema` and a manual tool loop | `03_tool_calling.py` | [03](explain/03_tool_calling.md) |
| 4 | `create_agent`, short-term memory and middleware (PII redaction, call limit, tool retry, audit logger) | `04_agents_memory_middleware.py` | [04](explain/04_agents_memory_middleware.md) |

Study notes: [`notes/langchain_roadmap.md`](notes/langchain_roadmap.md) (roadmap) and [`notes/01_modern_langchain_guide.md`](notes/01_modern_langchain_guide.md) (concept guide for modules 1–4).

Run from the repo root with `.venv` active (paths resolve from each file's location, so any directory works):

```powershell
python 02_langchain/scripts/01_lcel_streaming_batching.py
python 02_langchain/scripts/02_structured_outputs.py
python 02_langchain/scripts/03_tool_calling.py
python 02_langchain/scripts/04_agents_memory_middleware.py
```
