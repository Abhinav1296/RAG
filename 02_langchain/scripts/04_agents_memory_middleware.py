import os
import time
from pathlib import Path
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (activates Groq + LangSmith tracing)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import (
    PIIMiddleware,
    ModelCallLimitMiddleware,
    ToolRetryMiddleware,
    wrap_tool_call,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# ==================================================================
# 1. DEFINE TOOLS (Including 1 Intentionally Flaky Tool to Test Retries!)
# ==================================================================
FAKE_ORDERS_DB = {
    "ORD-101": {"item": "Mechanical Keyboard", "status": "Delivered", "price_usd": 120.0},
    "ORD-102": {"item": "4K Monitor", "status": "Shipped - Arriving Tomorrow", "price_usd": 340.0},
}

# Counter used ONLY to simulate a temporary network hiccup on the 1st warehouse call
WAREHOUSE_ATTEMPTS = {"count": 0}


@tool
def get_order_status(order_id: str) -> str:
    """Look up live shipping status, item name, and USD price for an order_id like 'ORD-102'."""
    order = FAKE_ORDERS_DB.get(order_id.strip().upper())
    if not order:
        return f"Order '{order_id}' not found."
    return (
        f"Order {order_id.upper()}: item='{order['item']}', "
        f"status='{order['status']}', price=${order['price_usd']:.2f}"
    )


@tool
def calculate_discount(original_price: float, discount_percent: float) -> str:
    """Calculate the final USD price after applying a percentage discount."""
    final_price = round(original_price * (1 - discount_percent / 100.0), 2)
    return f"Original=${original_price:.2f}, Discount={discount_percent}%, Final=${final_price:.2f}"


@tool
def check_warehouse_stock(item_name: str) -> str:
    """Check how many replacement units of an item are currently in stock at the warehouse."""
    WAREHOUSE_ATTEMPTS["count"] += 1
    if WAREHOUSE_ATTEMPTS["count"] == 1:
        # Simulate a temporary API timeout on the very first attempt!
        raise ConnectionError("Temporary Warehouse API timeout (503). Please retry.")
    return f"Warehouse stock for '{item_name}': 14 units available for immediate dispatch."


# ==================================================================
# 2. CUSTOM MIDDLEWARE (@wrap_tool_call Audit & Timing Logger)
# ==================================================================
@wrap_tool_call
def audit_tool_calls(request, handler):
    """Runs automatically right BEFORE and AFTER every tool execution."""
    tool_name = request.tool_call["name"]
    tool_args = request.tool_call["args"]
    start = time.perf_counter()
    print(f"  [Middleware: Audit] -> Calling `{tool_name}` with args={tool_args}")

    try:
        result = handler(request)  # Actually executes the tool (or inner middleware)
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"  [Middleware: Audit] <- `{tool_name}` succeeded in {elapsed_ms:.1f}ms")
        return result
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"  [Middleware: Audit] !! `{tool_name}` FAILED in {elapsed_ms:.1f}ms: {exc}")
        raise


def main():
    # Initialize universal chat model (same pattern from Module 1)
    model = init_chat_model(
        model="openai/gpt-oss-20b",
        model_provider="groq",
        temperature=0,
    )

    # ==================================================================
    # 3. BUILD PRODUCTION AGENT (Tools + Short-Term Memory + Middleware!)
    # ==================================================================
    agent = create_agent(
        model=model,
        tools=[get_order_status, calculate_discount, check_warehouse_stock],
        system_prompt=(
            "You are a concise e-commerce support agent. "
            "Always use tools for order lookups, discounts, and warehouse stock. "
            "Keep final replies to 2-3 clear sentences."
        ),
        checkpointer=InMemorySaver(),  # Enables multi-turn Short-Term Memory per thread_id!
        middleware=[
            # 1. Scrub user email addresses BEFORE they reach Groq
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            # 2. Cost circuit-breaker: cap at max 5 LLM calls per single user turn
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
            # 3. Automatically retry flaky tools up to 2 times with exponential backoff
            ToolRetryMiddleware(max_retries=2, backoff_factor=1.5, initial_delay=0.5),
            # 4. Our custom tool-execution logger (placed inside retry so we see each attempt!)
            audit_tool_calls,
        ],
    )

    # Thread A = Customer 1's ongoing conversation
    thread_a = {"configurable": {"thread_id": "customer-session-A"}}
    # Thread B = A completely separate customer's conversation
    thread_b = {"configurable": {"thread_id": "customer-session-B"}}

    # ------------------------------------------------------------------
    # TEST 1: Turn 1 on Thread A (PII Redaction + Order Lookup)
    # ------------------------------------------------------------------
    print("=" * 74)
    print("TEST 1 (Thread A - Turn 1): Email PII Redaction + Order Lookup")
    print("=" * 74)
    res1 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Hi, my email is jane.doe@example.com. What is the status of ORD-102?",
                }
            ]
        },
        config=thread_a,
    )
    print("Agent:", res1["messages"][-1].content)

    # Verify PII was actually redacted in the saved message history!
    first_user_msg = res1["messages"][0].content
    print(f"[PII Check] Stored user message seen by LLM: '{first_user_msg}'")

    # ------------------------------------------------------------------
    # TEST 2: Turn 2 on Thread A (Short-Term Memory — NO order ID repeated!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("TEST 2 (Thread A - Turn 2): Memory Follow-Up (No Order ID Mentioned!)")
    print("=" * 74)
    res2 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Apply a 20% discount to that order's price and tell me the new total.",
                }
            ]
        },
        config=thread_a,
    )
    print("Agent:", res2["messages"][-1].content)

    # ------------------------------------------------------------------
    # TEST 3: Turn 3 on Thread A (Flaky Tool Auto-Rescued by ToolRetryMiddleware!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("TEST 3 (Thread A - Turn 3): Flaky Warehouse Tool + Auto-Retry Middleware")
    print("=" * 74)
    res3 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Also check if you have replacement stock in the warehouse for that item.",
                }
            ]
        },
        config=thread_a,
    )
    print("Agent:", res3["messages"][-1].content)

    # ------------------------------------------------------------------
    # TEST 4: Thread B (Memory Isolation — Separate User Knows Nothing About Thread A!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("TEST 4 (Thread B - Turn 1): Memory Isolation Check")
    print("=" * 74)
    res4 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Which order number were we just discussing?",
                }
            ]
        },
        config=thread_b,
    )
    print("Agent:", res4["messages"][-1].content)


if __name__ == "__main__":
    main()