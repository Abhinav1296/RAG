# 03 — LangGraph (modules 1–2 done)

LangGraph is the engine under LangChain's `create_agent()`: explicit state, nodes, edges, loops and parallel branches. `.venv/`, `.env` and `requirements.txt` are shared at the repo root. Every script needs `GROQ_API_KEY` in the root `.env`.

| # | Module | Script (`scripts/`) | Walkthrough (`explain/`) |
|---|--------|---------------------|--------------------------|
| 1 | State, reducers & routing: overwrite vs `operator.add` fields, conditional edges, parallel fan-out / fan-in, Mermaid diagrams | `01_state_reducers_routing.py` | [01](explain/01_state_reducers_routing.md) |
| 2 | ReAct agent from scratch: `add_messages`, `ToolNode`, `tools_condition`, checkpointer memory, `recursion_limit`, `stream_mode="updates"` | `02_react_agent_from_scratch.py` | [02](explain/02_react_agent_from_scratch.md) |

Study notes: [`notes/langgraph_roadmap.md`](notes/langgraph_roadmap.md) (roadmap) and [`notes/01_langgraph_guide.md`](notes/01_langgraph_guide.md) (concept guide for modules 1–2).

```powershell
python 03_langgraph/scripts/01_state_reducers_routing.py
python 03_langgraph/scripts/02_react_agent_from_scratch.py
```
