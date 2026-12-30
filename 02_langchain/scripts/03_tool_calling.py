import os
from pathlib import Path
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (activates Groq + LangSmith tracing)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool


# ==================================================================
# SECTION 1: TWO WAYS TO DEFINE A TOOL
# ==================================================================
# Fake order database (stands in for a real SQL/API lookup)
ORDERS = {
    "ORD-101": {"status": "Shipped", "total": 120.00},
    "ORD-102": {"status": "Processing", "total": 340.00},
}


# Way A: quickest for simple 1-argument tools. LangChain builds the tool's JSON
# "menu entry" from the function name, the type hint and the docstring.
@tool
def get_order_status(order_id: str) -> str:
    """Look up the status and total price of an order by its order ID (e.g. 'ORD-101')."""
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"No order found with ID {order_id}."
    return f"Order {order_id}: status={order['status']}, total=${order['total']:.2f}"


# Way B: production style for multi-argument or sensitive tools. A Pydantic schema
# enforces strict bounds and gives the LLM per-field hints.
class DiscountInput(BaseModel):
    price: float = Field(gt=0, description="Original price in dollars. Must be greater than 0.")
    discount_percent: float = Field(
        ge=0, le=90, description="Discount percentage between 0 and 90 (e.g. 15 for 15% off)."
    )


@tool(args_schema=DiscountInput)
def calculate_discounted_price(price: float, discount_percent: float) -> str:
    """Calculate the final price after applying a percentage discount."""
    final_price = price * (1 - discount_percent / 100)
    return f"${final_price:.2f}"


# ==================================================================
# SECTION 2: THE MANUAL TOOL LOOP (what agent frameworks do for you)
# ==================================================================
def run_manual_tool_loop(llm_with_tools, tools_by_name: dict, user_question: str, max_steps: int = 5) -> str:
    # Chat LLMs are stateless: keep a growing message list and resend it every turn.
    messages = [
        SystemMessage(content="You are a helpful order-support assistant. Use the tools to get exact facts."),
        HumanMessage(content=user_question),
    ]

    # Loop guardrail so a confused LLM cannot call tools forever and drain API credits.
    for step in range(1, max_steps + 1):
        ai_msg = llm_with_tools.invoke(messages)
        # Append the AI message (it holds the tool_calls "order slip") BEFORE any ToolMessage.
        messages.append(ai_msg)

        # Stop condition: plain text reply and no tool calls means the agent is done.
        if not ai_msg.tool_calls:
            return ai_msg.content

        # The LLM may request several independent tools at once (parallel tool calling).
        for call in ai_msg.tool_calls:
            tool_name, tool_args, tool_call_id = call["name"], call["args"], call["id"]
            print(f"  [Step {step}] LLM calls {tool_name}({tool_args})")
            try:
                tool_output = str(tools_by_name[tool_name].invoke(tool_args))
            except Exception as exc:
                # Feed the error back so the LLM can read the mistake and retry.
                tool_output = f"Tool execution error: {exc}"
            print(f"  [Step {step}] Tool result: {tool_output}")
            messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call_id))

    return f"Stopped after {max_steps} steps without a final answer."


# ==================================================================
# SECTION 3: RUN THE DEMOS
# ==================================================================
def main():
    llm = init_chat_model(
        model="llama-3.3-70b-versatile",
        model_provider="groq",
        temperature=0,
    )

    tools = [get_order_status, calculate_discounted_price]
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    print("=" * 60)
    print("What the LLM sees: JSON schema built from each tool")
    print("=" * 60)
    for t in tools:
        print(f"- {t.name}: args = {list(t.args.keys())}")

    tests = [
        ("TEST 1: One tool call", "What is the status of order ORD-101?"),
        ("TEST 2: Parallel tool calls", "Compare the status of ORD-101 and ORD-102."),
        (
            "TEST 3: Chained tool calls",
            "Order ORD-102 qualifies for a 15% discount. What would its discounted price be?",
        ),
    ]
    for title, question in tests:
        print("\n" + "=" * 60)
        print(title)
        print("Question:", question)
        print("=" * 60)
        print("Answer  :", run_manual_tool_loop(llm_with_tools, tools_by_name, question))


if __name__ == "__main__":
    main()
