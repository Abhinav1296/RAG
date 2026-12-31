### Line-by-Line Explanation of `03_langgraph/scripts/01_state_reducers_routing.py`

#### Section 1 (`class TicketState(TypedDict)`)
- `raw_ticket`, `category`, and `final_report` have no reducer, so returning `{"category": "bug"}` cleanly overwrites the old `""` value.
- `report_sections` and `audit_log` use `Annotated[list[str], operator.add]` (`operator.add` is Python's built-in `+` function). When `analyze_root_cause` returns `["[ENGINEERING...]"]` and `draft_customer_update` returns `["[CUSTOMER...]"]` at the exact same time, LangGraph computes `old_list + branch1_list + branch2_list` automatically.

#### Notice Every Node Returns a Partial `dict`
- Inside `analyze_root_cause`, we only return `{"report_sections": [...], "audit_log": [...]}`. We do not return `raw_ticket` or `category`—LangGraph keeps untouched fields safe on the whiteboard automatically.
- Even when adding just one string to a reducer list, you must wrap it in a list (`["..."]`), because Python's `+` (`operator.add`) can only add `list + list` (not `list + str`).

#### Parallel Fan-Out (`bug_fanout_hub` → 2 Edges)
- Calling `workflow.add_edge("bug_fanout_hub", "analyze_root_cause")` AND `workflow.add_edge("bug_fanout_hub", "draft_customer_update")` tells LangGraph's **BSP Runtime** (Bulk Synchronous Parallel — executing parallel nodes together in one synchronized "superstep" tick) to fire both Groq LLM calls concurrently.
- Then both edges point to `"compile_final_report"`. LangGraph waits until both parallel nodes finish their superstep, merges both lists into `state["report_sections"]`, and runs `compile_final_report` once.

#### `app.get_graph().draw_mermaid()`
- Automatically exports your live compiled graph as **Mermaid syntax** (a text-based flowchart code that GitHub READMEs and VS Code Markdown Preview render directly into visual diagrams).

#### LangSmith Bonus
- Open your LangSmith dashboard right after running—you'll see Ticket #1 fork visually into `analyze_root_cause` and `draft_customer_update` running side-by-side at the same timestamp.
