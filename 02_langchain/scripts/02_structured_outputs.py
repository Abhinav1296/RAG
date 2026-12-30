import os
from pathlib import Path
from typing import Literal, Optional
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (activates Groq + LangSmith tracing)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate


# ==================================================================
# 1. DEFINE STRICT PYDANTIC SCHEMAS (Your "Printed Government Form")
# ==================================================================
class ActionItem(BaseModel):
    owner_team: Literal["backend", "frontend", "billing", "hr", "support"] = Field(
        description="The exact internal team responsible for executing this step."
    )
    task: str = Field(
        description="A concise, actionable next step starting with a verb."
    )


class SupportTicketTriage(BaseModel):
    """Structured triage report extracted from a messy user complaint."""
    summary: str = Field(
        description="One-sentence plain-English summary of the user's core issue."
    )
    category: Literal["bug", "billing", "feature_request", "account_access"] = Field(
        description="Primary category of the ticket."
    )
    severity: Literal["low", "medium", "high", "critical"] = Field(
        description="Urgency level: 'critical' only for outages, payment failures, or security issues."
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Exact error code mentioned by the user (e.g., 'ERR-4092'), or null if none exists.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence in this triage classification between 0.0 and 1.0.",
    )
    action_items: list[ActionItem] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 concrete follow-up tasks assigned to specific teams.",
    )


def main():
    llm = init_chat_model(
        model="llama-3.3-70b-versatile",
        model_provider="groq",
        temperature=0,
    )

    triage_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an automated enterprise support triage engine. "
            "Extract accurate structured fields strictly from the user's message. "
            "Do not invent error codes that were not mentioned.",
        ),
        ("human", "Incoming Message:\n{message}"),
    ])

    # ==================================================================
    # DEMO 1: Clean LCEL Pipe with .with_structured_output()
    # ==================================================================
    print("=" * 72)
    print("DEMO 1: Nested Pydantic Extraction via LCEL (prompt | structured_llm)")
    print("=" * 72)

    # method="function_calling" is rock-solid on Groq Llama models
    structured_llm = llm.with_structured_output(
        SupportTicketTriage,
        method="function_calling",
    )
    triage_chain = triage_prompt | structured_llm

    messy_email = (
        "Hey team!! Our checkout page is completely broken since 10 AM and customers "
        "can't pay at all! Every time someone clicks Pay Now it throws ERR-4092 and "
        "double-charges some cards. Please fix ASAP and refund affected users!"
    )

    ticket: SupportTicketTriage = triage_chain.invoke({"message": messy_email})

    # Notice: `ticket` is a REAL Python Pydantic object — full dot-notation & autocomplete!
    print(f"Python Type : {type(ticket).__name__}")
    print(f"Category    : {ticket.category} | Severity: {ticket.severity.upper()}")
    print(f"Error Code  : {ticket.error_code}")
    print(f"Confidence  : {ticket.confidence:.2f}")
    print(f"Summary     : {ticket.summary}")
    print("Action Items:")
    for i, item in enumerate(ticket.action_items, start=1):
        print(f"  {i}. [{item.owner_team}] {item.task}")

    # Convert directly to JSON string (ready for FastAPI, Postgres JSONB, or REST APIs)
    print("\nSerialized JSON (.model_dump_json()):")
    print(ticket.model_dump_json(indent=2))

    # ==================================================================
    # DEMO 2: Production-Safe Mode (include_raw=True) + Parallel .batch()
    # ==================================================================
    print("\n" + "=" * 72)
    print("DEMO 2: Production Safe Wrapper (include_raw=True) + .batch()")
    print("=" * 72)

    safe_structured_llm = llm.with_structured_output(
        SupportTicketTriage,
        method="function_calling",
        include_raw=True,
    )
    safe_chain = triage_prompt | safe_structured_llm

    incoming_batch = [
        {"message": "Hi, would love a dark mode toggle in the analytics dashboard someday!"},
        {"message": "I forgot my password and the reset link expired twice. Locked out of my account."},
    ]

    results = safe_chain.batch(incoming_batch, config={"max_concurrency": 2})

    for idx, res in enumerate(results, start=1):
        raw_msg = res["raw"]
        parsed: Optional[SupportTicketTriage] = res["parsed"]
        error = res["parsing_error"]
        usage = getattr(raw_msg, "usage_metadata", {})

        print(f"\n--- Batch Ticket #{idx} ---")
        if error is not None or parsed is None:
            print(f"  [PARSING FAILED] Error: {error}")
            continue

        print(f"  Category   : {parsed.category} | Severity: {parsed.severity}")
        print(f"  Error Code : {parsed.error_code} (None means safely not hallucinated!)")
        print(f"  Summary    : {parsed.summary}")
        print(f"  Token Usage: {usage}")


if __name__ == "__main__":
    main()