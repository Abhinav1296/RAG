# LangChain: Study Roadmap

| Module | Topic | What You Will Build / Master | Status |
| :--- | :--- | :--- | :--- |
| **1** | **Universal Models, Streaming, Batching & LCEL** | `init_chat_model()` (swap AI providers by changing one string), the 3 ways to run a chain (`.invoke()` / `.stream()` / `.batch()`), plugging plain Python into a pipe with `RunnableLambda`, and running chains side by side with `RunnableParallel`. | ✅ Done |
| **2** | **Production Structured Outputs** | Forcing an LLM to return clean Pydantic objects with `.with_structured_output()`: `Literal` dropdowns, number limits (`ge` / `le`), nested objects, field descriptions as mini-prompts, and the crash-proof `include_raw=True` mode. | ✅ Done |
| **3** | **Tool Calling (Giving LLMs Hands)** | `@tool`, `args_schema` validation, `bind_tools()`, and the manual 4-step tool loop (`tool_calls` → run locally → `ToolMessage` with the matching `tool_call_id` → final answer) with a step limit and error feedback. | ✅ Done |
| **4** | **`create_agent`, Short-Term Memory & Middleware** | Replacing the manual loop with `create_agent()`, remembering conversations with `InMemorySaver` + `thread_id`, and adding plug-in checkpoints: `PIIMiddleware`, `ModelCallLimitMiddleware`, `ToolRetryMiddleware` and a custom `@wrap_tool_call` audit logger. | ✅ Done |
| **5** | **Context Engineering & Long Chats** *(suggested next)* | `SummarizationMiddleware` for 50+ turn chats, dynamic prompts and tool selection, and the other middleware hooks (`@before_model`, `@after_model`, `@wrap_model_call`). | ⏳ Planned |
| **6** | **Human-in-the-Loop & Long-Term Memory** *(suggested next)* | Pausing an agent for human approval before risky tools, and saving facts across conversations (not just within one thread). | ⏳ Planned |
| **7** | **Agents + RAG Together** *(suggested next)* | Turning the `01_rag` retriever into an agent tool, so the agent decides when to search the documents. | ⏳ Planned |

> The "suggested next" rows are a proposed plan, not a fixed syllabus. Edit them as the course moves.

## How the 4 finished modules connect

```text
Module 1: one way to talk to ANY model, and chain steps with  |
      │
Module 2: make the model's reply a strict Python object (Pydantic)
      │
Module 3: let the model ask Python to run tools (the manual loop)
      │
Module 4: create_agent() automates that loop, and middleware adds
          memory, safety limits, retries and logging around it
```

## Run the scripts

Every script reads `GROQ_API_KEY` from the root `.env` (LangSmith tracing turns on automatically if the `LANGSMITH_*` values are set).

```powershell
python 02_langchain/scripts/01_lcel_streaming_batching.py
python 02_langchain/scripts/02_structured_outputs.py
python 02_langchain/scripts/03_tool_calling.py
python 02_langchain/scripts/04_agents_memory_middleware.py
```
