### Line-by-Line Explanation of `02_langchain/scripts/02_structured_outputs.py`

#### Section 1 (`class ActionItem` & `class SupportTicketTriage`)
- Both inherit from `BaseModel` (Pydantic's base class that automatically validates types and converts raw JSON into Python objects).
- `ActionItem` is nested inside `SupportTicketTriage` via `action_items: list[ActionItem]`. That proves structured outputs aren't limited to flat key-value pairs—you can extract deeply nested objects cleanly.
- `Literal["low", "medium", "high", "critical"]` restricts the LLM to those exact 4 strings. Because it's guaranteed, downstream code like `if ticket.severity == "critical": page_oncall_engineer()` won't break on unexpected phrasing like `"Very High!"`.
- `Optional[str] = Field(default=None, ...)` allows the field to be `None` (`null` in JSON) when the user didn't mention an error code—stopping the LLM from hallucinating a fake code like `"N/A"` or `"ERR-0000"`.
- `ge=0.0`, `le=1.0` and `min_length=1`, `max_length=3` are **Validation Constraints** (automatic guardrails checked by Pydantic after the LLM responds).

#### Demo 1 (`llm.with_structured_output(SupportTicketTriage, method="function_calling")`)
- Wraps `llm` into a new `Runnable` whose output is no longer an `AIMessage`—it outputs an actual `SupportTicketTriage` instance.
- Notice we do not put `| StrOutputParser()` at the end of `triage_chain = triage_prompt | structured_llm`, because we want the structured Python object, not a plain string.
- `ticket.model_dump_json(indent=2)` (Pydantic v2's built-in JSON serializer) converts the validated Python object into pretty, standards-compliant JSON ready to store in PostgreSQL or send over an API.

#### Demo 2 (`include_raw=True` + `.batch()`)
- Setting `include_raw=True` changes the return value from `SupportTicketTriage` to a dictionary: `{"raw": AIMessage, "parsed": SupportTicketTriage | None, "parsing_error": Exception | None}`.
- `if error is not None or parsed is None:` lets your production server catch a malformed output cleanly (log it, retry once, or route to a human) instead of crashing the whole batch job.
- `getattr(raw_msg, "usage_metadata", {})` pulls out the exact `input_tokens`, `output_tokens`, and `total_tokens` from the raw `AIMessage`—something you lose access to if you don't set `include_raw=True`.
- Piping `safe_chain.batch(...)` proves structured outputs combine seamlessly with Module 1's `.batch()` and `max_concurrency`.
