import os
from pathlib import Path
from typing import Annotated, TypedDict
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (activates Groq + LangSmith tracing)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver


# ==================================================================
# 1. DEFINE CUSTOM STATE (Chat History + Custom Metadata Counter!)
# ==================================================================
class AgentState(TypedDict):
    # `add_messages` reducer appends new Human/AI/Tool messages instead of overwriting
    messages: Annotated[list[AnyMessage], add_messages]
    # Standard overwrite field tracking how many times the LLM Brain was called
    llm_steps: int


# ==================================================================
# 2. DEFINE TOOLS (The Agent's Hands)
# ==================================================================
SERVER_METRICS_DB = {
    "auth-api": {"cpu_percent": 28, "memory_percent": 45, "status": "healthy"},
    "checkout-api": {"cpu_percent": 94, "memory_percent": 89, "status": "degraded"},
    "search-worker": {"cpu_percent": 61, "memory_percent": 52, "status": "healthy"},
}

SERVICE_OWNERS_DB = {
    "auth-api": "Team Identity (on-call: Priya)",
    "checkout-api": "Team Payments (on-call: Rahul)",
    "search-worker": "Team Discovery (on-call: Arjun)",
}


@tool
def get_service_health(service_name: str) -> str:
    """Fetch live CPU usage, memory usage, and health status for a backend microservice (e.g., 'checkout-api')."""
    svc = SERVER_METRICS_DB.get(service_name.strip().lower())
    if not svc:
        available = ", ".join(SERVER_METRICS_DB.keys())
        return f"Service '{service_name}' not found. Available services: {available}"
    return (
        f"Service '{service_name.lower()}': status={svc['status']}, "
        f"CPU={svc['cpu_percent']}%, Memory={svc['memory_percent']}%"
    )


@tool
def get_oncall_owner(service_name: str) -> str:
    """Look up which engineering team and on-call engineer owns a specific microservice."""
    owner = SERVICE_OWNERS_DB.get(service_name.strip().lower())
    if not owner:
        return f"No on-call owner registered for '{service_name}'."
    return f"Owner of '{service_name.lower()}': {owner}"


@tool
def calculate_scaling_instances(current_cpu: int, target_cpu: int, current_instances: int) -> str:
    """Calculate how many server instances are needed to bring CPU down to target_cpu."""
    if target_cpu <= 0 or current_instances <= 0:
        return "Error: target_cpu and current_instances must be positive integers."
    needed = max(1, round((current_cpu / target_cpu) * current_instances))
    return (
        f"To reduce CPU from {current_cpu}% to ~{target_cpu}% "
        f"(currently {current_instances} instances), scale to {needed} instance(s)."
    )


# ==================================================================
# 3. BUILD THE REACT GRAPH FROM SCRATCH
# ==================================================================
SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a DevOps incident assistant. Always use tools to check live service health, "
        "find on-call owners, and calculate scaling numbers. Never guess metrics. "
        "Give a crisp, actionable final answer."
    )
)


def build_react_agent():
    tools = [get_service_health, get_oncall_owner, calculate_scaling_instances]

    llm = init_chat_model(
        model="openai/gpt-oss-20b",
        model_provider="groq",
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(tools)

    # --- NODE 1: The Brain (Calls LLM with full message history) ---
    def agent_node(state: AgentState) -> dict:
        # Prepend SYSTEM_PROMPT dynamically so we never duplicate it inside saved state
        full_messages = [SYSTEM_PROMPT] + state["messages"]
        ai_response = llm_with_tools.invoke(full_messages)
        return {
            "messages": [ai_response],
            "llm_steps": state.get("llm_steps", 0) + 1,
        }

    # --- NODE 2: The Hands (Prebuilt ToolNode handles execution & ToolMessages) ---
    tool_node = ToolNode(tools=tools)

    # --- WIRE THE CYCLIC GRAPH ---
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")

    # Built-in router: checks last message -> routes to "tools" if tool_calls exist, else END
    workflow.add_conditional_edges("agent", tools_condition)

    # The ReAct Cycle: tool results ALWAYS loop back to the Brain!
    workflow.add_edge("tools", "agent")

    # Attach InMemorySaver so multi-turn follow-ups work across thread_id
    return workflow.compile(checkpointer=InMemorySaver())


# ==================================================================
# 4. HELPER: STREAM NODE-BY-NODE EXECUTION LIVE
# ==================================================================
def stream_agent_turn(app, user_text: str, thread_id: str):
    print("\n" + "=" * 74)
    print(f"USER ({thread_id}): {user_text}")
    print("=" * 74)

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,  # Loop safety seatbelt
    }

    # stream_mode="updates" emits {node_name: node_output_dict} after every step!
    for event in app.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, update in event.items():
            last_msg = update["messages"][-1]

            if node_name == "agent":
                step_num = update.get("llm_steps", "?")
                if last_msg.tool_calls:
                    calls = [f"{c['name']}({c['args']})" for c in last_msg.tool_calls]
                    print(f"  [NODE: agent | LLM Call #{step_num}] Requested tools -> {', '.join(calls)}")
                else:
                    print(f"  [NODE: agent | LLM Call #{step_num}] Final Answer:\n\n{last_msg.content}")

            elif node_name == "tools":
                for tool_msg in update["messages"]:
                    print(f"  [NODE: tools] Result from `{tool_msg.name}` -> {tool_msg.content}")


def main():
    app = build_react_agent()

    print("=== MERMAID DIAGRAM OF YOUR CUSTOM REACT GRAPH ===")
    print(app.get_graph().draw_mermaid())

    # Turn 1: Multi-step reasoning -> check health + owner, THEN calculate scaling!
    stream_agent_turn(
        app,
        user_text=(
            "Check checkout-api health and who owns it. If CPU is over 80%, "
            "calculate how many instances we need to bring CPU down to 50% (we currently run 2)."
        ),
        thread_id="incident-room-42",
    )

    # Turn 2: Follow-up on SAME thread -> remembers checkout-api & Rahul without repeating!
    stream_agent_turn(
        app,
        user_text="Compare that with auth-api health and tell me if we need to page auth-api's on-call too.",
        thread_id="incident-room-42",
    )


if __name__ == "__main__":
    main()