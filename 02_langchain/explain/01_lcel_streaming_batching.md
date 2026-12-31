### Line-by-Line Explanation of `01_lcel_streaming_batching.py`

#### Lines 7–11 (`REPO_ROOT` & `load_dotenv`)
- `__file__` is `<repo_root>/02_langchain/scripts/01_lcel_streaming_batching.py`. `.parents[2]` (scripts → 02_langchain → repo root) lands cleanly on `<repo_root>/` so it picks up your shared root `.env` (including both `GROQ_API_KEY` and your LangSmith tracing keys).

#### Demo 1 — `init_chat_model(...)`
- Instead of locking your file to `from langchain_groq import ChatGroq`, `init_chat_model` looks up the right installed provider plugin automatically via `model_provider="groq"`.
- Later, you can store `MODEL_PROVIDER=groq` in `.env` and switch AI companies across your entire app without touching a single line of Python.

#### Demo 1 — `.stream(...)` & `flush=True`
- `for chunk in explain_chain.stream(...)` returns a **Generator** (an object that hands you small pieces of text one by one as they arrive over the network).
- `time.perf_counter()` is a high-precision stopwatch built into Python. Recording `first_token_time` on the very first loop iteration measures your exact **TTFT (Time To First Token)**.
- `print(chunk, end="", flush=True)`: `end=""` stops Python from jumping to a new line after every word, and `flush=True` (forces the terminal to draw each word immediately instead of buffering/holding text in memory until the line finishes) creates that smooth ChatGPT typing effect.

#### Demo 2 — `.batch(batch_inputs, config={"max_concurrency": 3})`
- Takes a list of 3 input dictionaries and fires all 3 LLM requests at the same time, returning `batch_outputs` in the exact same order as `batch_inputs` (even if Request #3 finishes before Request #1).
- `config={"max_concurrency": 3}` caps how many requests fly at once. If you ever batch 100 items, setting `max_concurrency: 5` helps prevent Groq/OpenAI from blocking you with a `429 Too Many Requests` error.

#### Demo 3 — `RunnableLambda` + `RunnableParallel`
- `RunnableLambda(clean_topic)` runs first on `"   hybrid search in rag   "`, strips extra spaces, converts it to `"Hybrid Search In Rag"`, and passes `{"topic": "Hybrid Search In Rag"}` down the pipe.
- `RunnableParallel(summary=summary_chain, quiz=quiz_chain)` forks that cleaned dictionary into two simultaneous LLM calls (Branch A and Branch B) and merges their replies into one dictionary: `{"summary": "...", "quiz": "..."}`.
- `RunnableLambda(attach_stats)` receives that merged dictionary, counts total words, and uses `{**merged_result, "total_words": word_count}` (**Dictionary Unpacking** — copying all existing keys into a new dictionary plus adding one extra key).
- *(Bonus: Open LangSmith right after running—you'll visually see `summary_chain` and `quiz_chain` stacked side-by-side running at the same millisecond.)*
