# LangGraph: Study Guide (Modules 1–2)

In `02_langchain` you used `create_agent()` and it just worked. LangGraph is the engine **underneath** it. Learning it means `create_agent()` stops being magic, and you can build workflows that a single prebuilt agent cannot: branches, parallel steps, loops with custom rules.

---

# Module 1: State, Reducers & Routing

## 1. Why a Graph? (The Office Whiteboard Analogy)

A normal LCEL chain (`prompt | llm | parser`) is a **straight conveyor belt**: step 1, step 2, step 3, done. Real workflows need more: *"if it's a bug, do X; if it's billing, do Y; and sometimes do two things at once."*

LangGraph models your app like an office:

| LangGraph Piece | Office Analogy | In Code |
| :--- | :--- | :--- |
| **State** | A shared **whiteboard** every worker can read and write | `class TicketState(TypedDict)` |
| **Node** | A **worker** who reads the whiteboard, does one job, writes back | a normal Python function `def classify_ticket(state) -> dict` |
| **Edge** | An **arrow** saying "when this worker finishes, that worker goes next" | `workflow.add_edge("a", "b")` |
| **Conditional Edge** | A **traffic light** that picks the next worker by looking at the whiteboard | `workflow.add_conditional_edges(...)` |
| **`START` / `END`** | The front door and the exit | `from langgraph.graph import START, END` |

> **Key habit:** a node never returns the whole state. It returns only the **partial dict of fields it changed**. LangGraph keeps every other field safe on the whiteboard automatically.

## 2. Overwrite Fields vs. Reducer Fields (The Most Important Idea)

Every field in the State has a rule for **what happens when a node writes to it**:

| Field Type | Declared As | What a Write Does | Use It For |
| :--- | :--- | :--- | :--- |
| **Overwrite** *(default)* | `category: str` | The new value **replaces** the old one | Single answers: a category, a final report |
| **Reducer** | `audit_log: Annotated[list[str], operator.add]` | The new value is **combined** with the old one (`old + new`) | Lists that grow: logs, report sections, messages |

`operator.add` is just Python's built-in `+`, so for lists it appends. That is why even a single string must be wrapped as `["..."]`: Python can add `list + list` but not `list + str`.

**Why reducers exist:** when two nodes run **at the same time** and both write to `report_sections`, an overwrite field would let one erase the other (LangGraph actually raises an `InvalidUpdateError` instead of silently losing data). A reducer tells LangGraph exactly how to merge both writes safely.

## 3. Conditional Routing (The Traffic Light)

A **router function** reads the State and returns the *name of the next node*:

```python
def route_by_category(state) -> Literal["bug_fanout_hub", "handle_billing"]:
    return "bug_fanout_hub" if state["category"] == "bug" else "handle_billing"
```

To make the routing decision reliable, node 1 (`classify_ticket`) uses **`.with_structured_output()`** from LangChain Module 2 with `category: Literal["bug", "billing"]`. The LLM can only answer with one of two exact words, so the router never receives a surprise value.

## 4. Parallel Fan-Out & Fan-In

```text
                         ┌──► analyze_root_cause ───┐
classify ──► bug_hub ────┤                          ├──► compile_final_report ──► END
                         └──► draft_customer_update ┘
classify ──► handle_billing ──────────────────────────► compile_final_report
```

* **Fan-out:** two `add_edge` calls leaving the same node (`bug_fanout_hub`) make both target nodes run **in the same step**, so two LLM calls happen at once.
* **Fan-in:** both edges point to `compile_final_report`. LangGraph **waits for both** to finish, merges their `report_sections` with the reducer, and runs the final node **once**.
* **Under the hood (BSP):** LangGraph runs in **supersteps** (*Bulk Synchronous Parallel*). All nodes that are ready run together, their writes are merged, then the next superstep starts. This is why results are predictable even when work is parallel.

## 5. Free Diagrams with Mermaid

`app.get_graph().draw_mermaid()` prints your compiled graph as **Mermaid** text. GitHub and VS Code render it as a flowchart, so your documentation always matches the real code.

---

# Module 2: A ReAct Agent From Scratch

## 1. What is ReAct?

**ReAct = Reason + Act.** The agent repeats a loop until it can answer:

1. **Reason:** the LLM looks at the conversation and decides what to do next.
2. **Act:** if it needs information, it asks for a tool; Python runs the tool.
3. **Observe:** the tool result goes back to the LLM, and the loop repeats.

This is the exact same 4-step tool loop you wrote by hand in LangChain Module 3, but now drawn as a **graph with a cycle**:

```text
START ──► agent ──(has tool_calls?)── yes ──► tools ──┐
            ▲                                         │
            └─────────────────────────────────────────┘
            │
            └── no ──► END
```

## 2. The Building Blocks

| Piece | What It Does |
| :--- | :--- |
| **`messages: Annotated[list[AnyMessage], add_messages]`** | The chat history field. `add_messages` is a built-in reducer that **appends** new Human / AI / Tool messages instead of overwriting the list. |
| **`agent` node** | Calls the LLM (with tools attached via `bind_tools`) on the whole history and returns the new `AIMessage`. |
| **`ToolNode(tools)`** | A prebuilt node that reads the `tool_calls` on the last AI message, **runs every requested tool**, and returns the `ToolMessage`s with the correct `tool_call_id`s. It replaces your whole manual dispatch loop. |
| **`tools_condition`** | A prebuilt router: returns `"tools"` if the last message has `tool_calls`, otherwise `END`. Because our node is named exactly `"tools"`, no mapping dict is needed. |
| **`add_edge("tools", "agent")`** | The one line that closes the loop and sends tool results back to the LLM. |

## 3. Custom State = Your Superpower

Our `AgentState` has an extra field, `llm_steps: int` (an overwrite field) that counts LLM calls. A black-box `create_agent()` can't do that easily, but with your own graph you can track **anything** on the whiteboard: cost, user role, retrieved RAG chunks, retry counts.

**System prompt tip:** the system message is **prepended inside `agent_node`** (`[SYSTEM_PROMPT] + state["messages"]`) instead of being stored in the State. That keeps saved history clean, and you can change the prompt later without polluting old conversations.

## 4. Memory and Safety

* **`InMemorySaver` + `thread_id`:** the checkpointer snapshots the State after every step. A second turn on the same `thread_id` automatically remembers the first (in our demo, Turn 2 knew about `checkout-api` and the on-call engineer without being told again).
* **`recursion_limit`** *(we set 12)*: a **seatbelt for loops**. If the agent keeps calling tools forever, LangGraph stops with a `GraphRecursionError` instead of burning your API bill.

## 5. Watching the Graph Run (`stream_mode="updates"`)

`app.stream(..., stream_mode="updates")` emits a tiny dictionary **after every node finishes**, such as `{"agent": {...}}` then `{"tools": {...}}`. It's how you can print each step live:

```text
[NODE: agent | LLM Call #1] Requested tools -> get_service_health(...)
[NODE: tools] Result from `get_service_health` -> status=degraded, CPU=94%
[NODE: agent | LLM Call #2] Requested tools -> get_oncall_owner(...)
...
[NODE: agent | LLM Call #4] Final Answer
```

## 6. How This Connects to LangChain's `create_agent()`

| | `create_agent()` (LangChain) | Your `StateGraph` (LangGraph) |
| :--- | :--- | :--- |
| **Effort** | ~5 lines | ~40 lines |
| **Control** | Middleware hooks | Total: custom state, custom routes, parallel branches |
| **Under the hood** | A LangGraph graph just like the one you built | The graph itself |
| **Use when** | A standard tool-using agent is enough | You need custom flow, branching, or extra state |
