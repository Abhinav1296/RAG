### Line-by-Line Explanation of `02_langchain/scripts/03_tool_calling.py`

#### Section 1 — Two Ways to Define `@tool`
- **Way A (`@tool def get_order_status(order_id: str) -> str:`):** The quickest way for simple 1-argument tools. LangChain automatically reads the function name, the Python type hint (`order_id: str`), and the docstring (`"""Look up..."""`) to build the tool's JSON menu entry.
- **Way B (`@tool(args_schema=DiscountInput)`):** The production way for multi-argument or sensitive tools. Passing a Pydantic `BaseModel` enforces strict bounds (`gt=0`, `ge=0`, `le=90`) and gives the LLM per-field description hints so it doesn't accidentally pass `-50` or `"fifteen percent"`.

#### Section 2 — `run_manual_tool_loop(...)`
- `messages = [SystemMessage(...), HumanMessage(...)]`: Every chat LLM is **Stateless** (it has zero built-in memory of past API calls), so we maintain a growing `messages` list and pass the entire list on every loop turn.
- `for step in range(1, max_steps + 1):`: A **Loop Guardrail** (just like `recursion_limit` in LangGraph) so a confused LLM cannot call tools endlessly and drain your API credits.
- `ai_msg = llm_with_tools.invoke(messages)` & `messages.append(ai_msg)`: Crucial detail! You must append `ai_msg` (which contains the LLM's `tool_calls` order slip) into `messages` *before* appending the `ToolMessage` result—otherwise the API rejects the orphan `ToolMessage`.
- `if not ai_msg.tool_calls: return ai_msg.content`: This is the **Stop Condition** (how the loop knows the agent is done). As soon as the LLM replies with normal text and an empty `tool_calls` list, we return the final answer immediately.
- `for call in ai_msg.tool_calls:`: Loops over all requested tool calls in that turn. Modern LLMs support **Parallel Tool Calling** (requesting 2+ independent tools in a single response—for example, checking `ORD-101` and `ORD-102` at the same time), and this `for` loop handles both 1 call and multiple calls cleanly.
- `try / except Exception as exc:`: **Graceful Error Feedback**—instead of letting a bad argument crash your Python server, we catch the exception and feed `"Tool execution error: ..."` back to the LLM inside a `ToolMessage` so the LLM can read the mistake and retry with valid inputs.
- `ToolMessage(content=tool_output, tool_call_id=tool_call_id)`: Links our tool output back to the exact `id` on the LLM's order slip.

#### Section 3 — `main()` & Test 3
- `tools_by_name = {t.name: t for t in tools}` builds a fast dictionary mapping `"get_order_status"` → the actual tool object so we can dispatch calls cleanly by string name.
- Watch **Test 3** in your terminal (and in LangSmith!): because the LLM does not know the price of `ORD-102` upfront, it automatically chains two sequential steps:
  1. **Step 1:** Calls `get_order_status("ORD-102")` → gets `$340.00`.
  2. **Step 2:** Reads `$340.00` from the `ToolMessage`, then calls `calculate_discounted_price(340.0, 15.0)` → gets `$289.00`.
  3. **Step 3:** Sees `tool_calls == []` and writes the final human answer.
