import os
import operator
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (activates Groq + LangSmith tracing)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END


# ==================================================================
# 1. DEFINE SHARED STATE (Overwrite Fields vs. Reducer Fields!)
# ==================================================================
class TicketState(TypedDict):
    # Standard fields (NO reducer -> default Overwrite behavior)
    raw_ticket: str
    category: str
    final_report: str

    # Reducer fields (Annotated + operator.add -> APPEND instead of overwrite!)
    # Crucial for parallel fan-out so simultaneous nodes never collide.
    report_sections: Annotated[list[str], operator.add]
    audit_log: Annotated[list[str], operator.add]


# Pydantic schema for rock-solid classification inside Node 1
class TicketClassification(BaseModel):
    category: Literal["bug", "billing"] = Field(
        description="Choose 'bug' for software errors/crashes/outages, or 'billing' for payments/refunds/invoices."
    )
    reason: str = Field(description="Brief 1-sentence reason for this classification.")


def build_ticket_workflow():
    llm = init_chat_model(
        model="openai/gpt-oss-20b",
        model_provider="groq",
        temperature=0,
    )
    classifier_llm = llm.with_structured_output(
        TicketClassification,
        method="function_calling",
    )

    # --------------------------------------------------------------
    # NODE 1: Classify the incoming ticket
    # --------------------------------------------------------------
    def classify_ticket(state: TicketState) -> dict:
        verdict: TicketClassification = classifier_llm.invoke(
            f"Classify this support ticket:\n\n{state['raw_ticket']}"
        )
        return {
            "category": verdict.category,  # Overwrites `category`
            "audit_log": [f"classify_ticket -> '{verdict.category}' ({verdict.reason})"],
        }

    # --------------------------------------------------------------
    # NODE 2A: Bug Hub (Simple pass-through trigger for Parallel Fan-Out)
    # --------------------------------------------------------------
    def bug_fanout_hub(state: TicketState) -> dict:
        return {
            "audit_log": ["bug_fanout_hub -> Launching engineering & comms nodes IN PARALLEL"]
        }

    # --------------------------------------------------------------
    # NODE 2B (Parallel Branch 1): Engineering Root-Cause Analysis
    # --------------------------------------------------------------
    def analyze_root_cause(state: TicketState) -> dict:
        reply = llm.invoke(
            "You are a senior backend engineer. In 2 concise bullet points, list the likely "
            f"technical root cause and immediate fix for this bug:\n\n{state['raw_ticket']}"
        )
        return {
            "report_sections": [f"[ENGINEERING ANALYSIS]\n{reply.content.strip()}"],
            "audit_log": ["analyze_root_cause -> Completed technical diagnosis"],
        }

    # --------------------------------------------------------------
    # NODE 2C (Parallel Branch 2): Customer Apology Draft
    # --------------------------------------------------------------
    def draft_customer_update(state: TicketState) -> dict:
        reply = llm.invoke(
            "You are a polite support lead. Write a 2-sentence reassuring apology message to "
            f"the customer acknowledging this issue:\n\n{state['raw_ticket']}"
        )
        return {
            "report_sections": [f"[CUSTOMER MESSAGE DRAFT]\n{reply.content.strip()}"],
            "audit_log": ["draft_customer_update -> Drafted customer reply"],
        }

    # --------------------------------------------------------------
    # NODE 2D (Alternative Route): Billing Specialist
    # --------------------------------------------------------------
    def handle_billing(state: TicketState) -> dict:
        reply = llm.invoke(
            "You are a billing specialist. In 2 concise sentences, explain the exact next "
            f"steps to resolve this billing request:\n\n{state['raw_ticket']}"
        )
        return {
            "report_sections": [f"[BILLING RESOLUTION]\n{reply.content.strip()}"],
            "audit_log": ["handle_billing -> Generated billing action plan"],
        }

    # --------------------------------------------------------------
    # NODE 3 (Fan-In Convergence): Assemble the Final Report
    # --------------------------------------------------------------
    def compile_final_report(state: TicketState) -> dict:
        combined_body = "\n\n".join(state["report_sections"])
        report = f"=== TICKET CATEGORY: {state['category'].upper()} ===\n\n{combined_body}"
        return {
            "final_report": report,
            "audit_log": [f"compile_final_report -> Merged {len(state['report_sections'])} section(s)"],
        }

    # --------------------------------------------------------------
    # CONDITIONAL ROUTER (Traffic Light after classify_ticket)
    # --------------------------------------------------------------
    def route_by_category(state: TicketState) -> Literal["bug_fanout_hub", "handle_billing"]:
        if state["category"] == "bug":
            return "bug_fanout_hub"
        return "handle_billing"

    # --------------------------------------------------------------
    # WIRE & COMPILE THE GRAPH
    # --------------------------------------------------------------
    workflow = StateGraph(TicketState)

    # Register all nodes
    workflow.add_node("classify_ticket", classify_ticket)
    workflow.add_node("bug_fanout_hub", bug_fanout_hub)
    workflow.add_node("analyze_root_cause", analyze_root_cause)
    workflow.add_node("draft_customer_update", draft_customer_update)
    workflow.add_node("handle_billing", handle_billing)
    workflow.add_node("compile_final_report", compile_final_report)

    # Entry edge
    workflow.add_edge(START, "classify_ticket")

    # Conditional branch
    workflow.add_conditional_edges(
        "classify_ticket",
        route_by_category,
        {
            "bug_fanout_hub": "bug_fanout_hub",
            "handle_billing": "handle_billing",
        },
    )

    # Parallel Fan-Out (BOTH nodes fire simultaneously in the same superstep!)
    workflow.add_edge("bug_fanout_hub", "analyze_root_cause")
    workflow.add_edge("bug_fanout_hub", "draft_customer_update")

    # Fan-In Convergence (compile_final_report runs ONCE after parallel nodes finish)
    workflow.add_edge("analyze_root_cause", "compile_final_report")
    workflow.add_edge("draft_customer_update", "compile_final_report")
    workflow.add_edge("handle_billing", "compile_final_report")

    # Exit edge
    workflow.add_edge("compile_final_report", END)

    return workflow.compile()


def main():
    app = build_ticket_workflow()

    # Bonus: Print a Mermaid diagram you can paste directly into your Markdown notes!
    print("=" * 74)
    print("AUTO-GENERATED MERMAID GRAPH DIAGRAM")
    print("=" * 74)
    print(app.get_graph().draw_mermaid())

    test_tickets = [
        # Ticket 1 -> Triggers "bug" -> Parallel Fan-Out (2 LLMs at once) -> Fan-In!
        "Checkout crashes with HTTP 502 and Redis timeout ERR-4092 whenever users apply a promo code.",
        # Ticket 2 -> Triggers "billing" -> Single branch straight to report!
        "Hi, I was charged twice on my March invoice #INV-882 and need a refund for the duplicate charge.",
    ]

    for idx, ticket in enumerate(test_tickets, start=1):
        print("\n" + "=" * 74)
        print(f"RUNNING TICKET #{idx}: {ticket}")
        print("=" * 74)

        start = time.perf_counter()
        result = app.invoke({
            "raw_ticket": ticket,
            "category": "",
            "final_report": "",
            "report_sections": [],
            "audit_log": [],
        })
        elapsed = time.perf_counter() - start

        print(f"\n{result['final_report']}")
        print(f"\n--- Audit Trail (Accumulated via operator.add Reducer in {elapsed:.2f}s) ---")
        for step_num, entry in enumerate(result["audit_log"], start=1):
            print(f"  {step_num}. {entry}")


if __name__ == "__main__":
    main()