### Line-by-Line Explanation of `06_advanced_agentic_rag.py`

#### Part A — `RAW_DOCUMENTS_WITH_PARENT` & `build_contextual_chunks(...)`
- Look closely at `FIN-01`: its raw `chunk_text` only says `"Revenue grew by 14%..."`—if you embedded that alone, a search for `"NovaTech Q2 2026"` would struggle because neither `"NovaTech"` nor `"Q2 2026"` exists in the chunk.
- `build_contextual_chunks()` runs offline (once at indexing time), asks the LLM to write a 1-sentence header using `parent_summary`, and glues `Context: ...` right on top of `Content: ...` before FAISS embeds it. That single trick is **Anthropic's Contextual Retrieval**.

#### `class AgenticRAGState(TypedDict):`
- A `TypedDict` (a Python dictionary with strict named keys and expected types) acting as our graph's shared clipboard.
- Notice we store both `original_question` (never modified, so the final answer always answers what the user actually asked) and `current_query` (gets rewritten if retrieval fails).

#### `class RelevanceGrade(BaseModel):` & `llm.with_structured_output(RelevanceGrade)`
- **Structured Output** (forcing the LLM to reply as a strict Pydantic object with guaranteed fields like `is_relevant: bool` instead of unpredictable chat text).
- We wrap it inside `try/except` (**Graceful Degradation** — falling back cleanly to a backup rule instead of crashing the whole app if an API hiccups).

#### The 5 Graph Nodes (`retrieve_node`, `grade_docs_node`, `rewrite_query_node`, `generate_node`, `fallback_refusal_node`)
- Notice every node accepts `state: AgenticRAGState` and returns a partial dictionary (e.g., `return {"retrieved_docs": docs}`). LangGraph automatically merges those updated keys onto the shared clipboard while keeping all other keys intact.

#### `route_after_grading(state)` & `workflow.add_conditional_edges(...)`
- `Literal["generate", "rewrite_query", "fallback_refusal"]` is a **Type Hint** (stating the function can *only* return one of those exact 3 route names).
- This is the brain of **Self-Correcting RAG**:
  - Chunks are good → jump to `"generate"`.
  - Chunks are bad AND we tried fewer than 2 rewrites → jump to `"rewrite_query"`.
  - Chunks are still bad after 2 rewrites → jump to `"fallback_refusal"` so the agent doesn't loop forever.

#### `workflow.add_edge("rewrite_query", "retrieve")`
- This single line creates a **Cycle** (a loop pointing backwards in the graph)—something linear LangChain `|` pipes cannot do, and the exact reason LangGraph exists.

#### `rag_graph.invoke(initial_state, config={"recursion_limit": 15})`
- `workflow.compile()` freezes our blueprint into a runnable graph.
- `recursion_limit: 15` is a built-in **Loop Seatbelt** (automatically stops execution with an error if a buggy agent ever gets trapped in an infinite loop).
