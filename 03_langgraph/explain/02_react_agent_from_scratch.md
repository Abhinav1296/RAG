### Line-by-Line Explanation of `03_langgraph/scripts/02_react_agent_from_scratch.py`

#### Section 1 (`class AgentState(TypedDict)`)
- `messages: Annotated[list[AnyMessage], add_messages]` uses LangGraph's dedicated message reducer (`AnyMessage` is a union type accepting `SystemMessage`, `HumanMessage`, `AIMessage`, and `ToolMessage`).
- `llm_steps: int` shows why building your own `StateGraph` beats black-box `create_agent()`: you can effortlessly track custom metrics (LLM step counts, user roles, total cost, or RAG chunks) right inside the same state whiteboard.

#### Section 3 (`agent_node`)
- `full_messages = [SYSTEM_PROMPT] + state["messages"]`: Notice we do not save `SYSTEM_PROMPT` inside `state["messages"]`. Prepending it dynamically inside `agent_node` keeps your saved checkpoint history clean and ensures you can tweak the system prompt later without polluting old threads.
- `state.get("llm_steps", 0) + 1`: Safely defaults to `0` on the very first turn (since Turn 1 only passed `{"messages": [...]}` without initializing `llm_steps`), then increments by `1` on every single LLM call across the thread.

#### Section 3 (`ToolNode` + `tools_condition`)
- `tool_node = ToolNode(tools=tools)` replaces the entire manual tool-dispatch loop. If Groq requests both `get_service_health("checkout-api")` AND `get_oncall_owner("checkout-api")` in the exact same step (parallel tool calling), `ToolNode` runs both automatically and returns two `ToolMessage`s in one list.
- `workflow.add_conditional_edges("agent", tools_condition)`: Why didn't we pass a mapping dictionary here? Because our tool node is named `"tools"`, which matches the exact string `"tools"` (and `END`) that `tools_condition` returns by default.
- `workflow.add_edge("tools", "agent")`: This single line closes the ReAct loop—forcing tool outputs back to the LLM so it can inspect them and decide whether to run another tool (like `calculate_scaling_instances`) or finish.

#### Section 4 (`app.stream(..., stream_mode="updates")`)
- Every time a node completes, `app.stream` emits a tiny dictionary like `{"agent": {"messages": [AIMessage], "llm_steps": 1}}` or `{"tools": {"messages": [ToolMessage1, ToolMessage2]}}`.
- Notice the inner loop `for tool_msg in update["messages"]:`—printing all returned `ToolMessage`s ensures you see every parallel tool call fire in Turn 1.
- In Turn 2, because we passed the exact same `thread_id="incident-room-42"`, `InMemorySaver` restores the entire Turn 1 conversation (including `checkout-api` metrics and `llm_steps`) automatically.
