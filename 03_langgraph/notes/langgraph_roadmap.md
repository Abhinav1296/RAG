# LangGraph: Study Roadmap

| Module | Topic | What You Will Build / Master | Status |
| :--- | :--- | :--- | :--- |
| **1** | **State, Reducers & Routing** | Designing the shared `State` (a `TypedDict`), the difference between overwrite fields and **reducer** fields (`Annotated[list, operator.add]`), conditional routing, **parallel fan-out / fan-in**, and exporting your graph as a Mermaid diagram. Built as a support-ticket workflow. | ✅ Done |
| **2** | **A ReAct Agent From Scratch** | Building the agent loop yourself: the `add_messages` reducer, an `agent` node + prebuilt `ToolNode`, `tools_condition` routing, the `tools → agent` cycle, a custom `llm_steps` counter, `InMemorySaver` + `thread_id` memory, `recursion_limit`, and `stream_mode="updates"`. Built as a DevOps incident assistant. | ✅ Done |
| **3** | **Persistence & Time Travel** *(suggested next)* | Real checkpointers (SQLite / Postgres), inspecting saved state, and replaying or forking from an earlier step. | ⏳ Planned |
| **4** | **Human-in-the-Loop** *(suggested next)* | Pausing a graph with `interrupt()` for approval, then resuming it with a human's answer. | ⏳ Planned |
| **5** | **Subgraphs & Multi-Agent Patterns** *(suggested next)* | Graphs inside graphs, a supervisor that routes work to specialist agents (leads into `05_multi_agent/`). | ⏳ Planned |
| **6** | **Streaming & Deployment** *(suggested next)* | The other stream modes (`values`, `messages`), and serving a graph behind an API. | ⏳ Planned |

> The "suggested next" rows are a proposed plan, not a fixed syllabus. Edit them as the course moves.

## How the 2 finished modules connect

```text
Module 1: the building blocks
          State (whiteboard) + Nodes (workers) + Edges (arrows)
          + Reducers (how simultaneous writes are merged)
      │
Module 2: use those same blocks to build a LOOP
          agent ──► tools ──► agent ──► ... ──► END
          (this is exactly what LangChain's create_agent() builds for you)
```

## Run the scripts

Every script reads `GROQ_API_KEY` from the root `.env` (LangSmith tracing turns on automatically if the `LANGSMITH_*` values are set).

```powershell
python 03_langgraph/scripts/01_state_reducers_routing.py
python 03_langgraph/scripts/02_react_agent_from_scratch.py
```
