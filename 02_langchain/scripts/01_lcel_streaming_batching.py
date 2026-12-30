import os
import time
from pathlib import Path
from dotenv import load_dotenv

# 1. Load .env from monorepo root FIRST (so Groq + LangSmith tracing activate cleanly)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing! Check your root .env file.")

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel


def main():
    # ==================================================================
    # DEMO 1: Universal Model Loader (init_chat_model) + Live Streaming
    # ==================================================================
    # Swap model_provider to "openai" or "google_genai" later without rewriting imports!
    llm = init_chat_model(
        model="llama-3.3-70b-versatile",
        model_provider="groq",
        temperature=0,
    )

    explain_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a concise AI engineering mentor. Reply in 3 short sentences max."),
        ("human", "Explain {concept} using one real-world analogy."),
    ])

    explain_chain = explain_prompt | llm | StrOutputParser()

    print("=" * 70)
    print("DEMO 1: Live .stream() (Measuring Time To First Token vs Total Time)")
    print("=" * 70)

    start_time = time.perf_counter()
    first_token_time = None

    print("Streaming reply: ", end="", flush=True)
    for chunk in explain_chain.stream({"concept": "API Rate Limiting"}):
        if first_token_time is None:
            first_token_time = time.perf_counter() - start_time
        print(chunk, end="", flush=True)

    total_time = time.perf_counter() - start_time
    print(f"\n\n[Metrics] TTFT (Time To First Token): {first_token_time:.2f}s | Total Time: {total_time:.2f}s")

    # ==================================================================
    # DEMO 2: Parallel .batch() Processing (With Rate-Limit Safety Cap)
    # ==================================================================
    print("\n" + "=" * 70)
    print("DEMO 2: .batch() — Processing 3 Topics Concurrently")
    print("=" * 70)

    batch_inputs = [
        {"concept": "Vector Embeddings"},
        {"concept": "JSON Web Tokens (JWT)"},
        {"concept": "Docker Containers"},
    ]

    batch_start = time.perf_counter()
    # max_concurrency=3 runs up to 3 requests simultaneously without flooding the API
    batch_outputs = explain_chain.batch(batch_inputs, config={"max_concurrency": 3})
    batch_elapsed = time.perf_counter() - batch_start

    for item, reply in zip(batch_inputs, batch_outputs):
        print(f"\n- {item['concept']}: {reply.strip()}")
    print(f"\n[Metrics] Finished all 3 LLM calls in {batch_elapsed:.2f}s total!")

    # ==================================================================
    # DEMO 3: LCEL Power Tools — RunnableLambda + RunnableParallel
    # ==================================================================
    print("\n" + "=" * 70)
    print("DEMO 3: RunnableLambda (Pre/Post Python) + RunnableParallel (Forking)")
    print("=" * 70)

    # Custom Python preprocessing function (cleans messy whitespace & fixes casing)
    def clean_topic(inputs: dict) -> dict:
        cleaned = inputs["topic"].strip().title()
        print(f"[RunnableLambda: Pre] Cleaned '{inputs['topic']}' -> '{cleaned}'")
        return {"topic": cleaned}

    # Custom Python postprocessing function (calculates word stats on merged output)
    def attach_stats(merged_result: dict) -> dict:
        word_count = len(merged_result["summary"].split()) + len(merged_result["quiz"].split())
        return {**merged_result, "total_words": word_count}

    # Branch A: Short conceptual summary
    summary_prompt = ChatPromptTemplate.from_template(
        "Write a crisp 2-sentence explanation of '{topic}' for a Python developer."
    )
    summary_chain = summary_prompt | llm | StrOutputParser()

    # Branch B: 2 rapid interview questions on the exact same topic
    quiz_prompt = ChatPromptTemplate.from_template(
        "Write exactly 2 short technical interview questions about '{topic}' (numbered 1 and 2)."
    )
    quiz_chain = quiz_prompt | llm | StrOutputParser()

    # Wire the full assembly line: Clean Input -> Fork in Parallel -> Attach Word Count
    study_card_pipeline = (
        RunnableLambda(clean_topic)
        | RunnableParallel(summary=summary_chain, quiz=quiz_chain)
        | RunnableLambda(attach_stats)
    )

    pipe_start = time.perf_counter()
    card = study_card_pipeline.invoke({"topic": "   hybrid search in rag   "})
    pipe_elapsed = time.perf_counter() - pipe_start

    print(f"\n[Branch A - Summary]\n{card['summary']}")
    print(f"\n[Branch B - Interview Quiz]\n{card['quiz']}")
    print(f"\n[RunnableLambda: Post] Total words generated: {card['total_words']} | Time: {pipe_elapsed:.2f}s")


if __name__ == "__main__":
    main()