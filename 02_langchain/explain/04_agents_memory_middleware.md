### Line-by-Line Explanation of `02_langchain/scripts/04_agents_memory_middleware.py`

#### Section 1 (`check_warehouse_stock` & `WAREHOUSE_ATTEMPTS`)
- Intentionally raises a fake `ConnectionError("Temporary Warehouse API timeout (503)")` the first time it is called, then succeeds on call `#2`. This lets you watch `ToolRetryMiddleware` save your agent automatically in real time.

#### Section 2 (`@wrap_tool_call def audit_tool_calls(request, handler):`)
- `request.tool_call` gives you the exact dictionary (`{"name": ..., "args": ..., "id": ...}`) that the LLM requested.
- `handler(request)` is the **Next-Step Callback** (calling the actual tool—or the next inner middleware—and returning its `ToolMessage` result).
- Wrapping `handler(request)` in `try / except` lets us log both successful runs and failed runs along with exact milliseconds (`elapsed_ms`), then `raise` re-throws the failure so `ToolRetryMiddleware` outside it knows to retry.

#### Section 3 (`create_agent(...)` & Middleware Ordering)
- Notice the order inside `middleware=[...]`:
  - `PIIMiddleware("email", strategy="redact", apply_to_input=True)` runs before the model sees the message—scrubbing `jane.doe@example.com` into `[REDACTED_EMAIL]`.
  - `ModelCallLimitMiddleware(run_limit=5, exit_behavior="end")` acts as your cost circuit-breaker per user turn.
  - `ToolRetryMiddleware(...)` sits outside `audit_tool_calls`. Because wrap middleware nests like Russian dolls (first in list = outermost layer), putting `ToolRetryMiddleware` before `audit_tool_calls` means you see `audit_tool_calls` print:
    1. Attempt 1 → `!! FAILED: Temporary Warehouse API timeout (503)`
    2. *(0.5s pause)*
    3. Attempt 2 → `<- succeeded!`
- `checkpointer=InMemorySaver()` automatically saves every message (user prompts, AI tool requests, tool outputs, and final replies) under whatever `thread_id` you pass in `config`.

#### Tests 1 → 4
- **Test 1:** Sends an email address + `ORD-102` on `thread_a`. Look at `[PII Check]` in your terminal—the email address was scrubbed before reaching Groq.
- **Test 2:** Sends only `"Apply a 20% discount to that order's price"` on `thread_a` (we do *not* pass previous messages manually). `InMemorySaver` loads Turn 1's history automatically, sees `ORD-102` was `$340.00`, and calls `calculate_discount(340.0, 20.0)`.
- **Test 3:** Asks about `"that item"` on `thread_a`. The agent remembers it's a `"4K Monitor"`, calls `check_warehouse_stock`, hits the simulated `503` failure, retries automatically after `0.5s`, and replies smoothly with `"14 units available"`.
- **Test 4:** Switches to `thread_b`. Because `thread_id` changed, `InMemorySaver` starts a brand-new blank history—proving Customer B cannot see Customer A's chat.
