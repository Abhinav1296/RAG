### Section 1 (`load_dotenv(BASE_DIR / ".env")` & `os.getenv(...)`)
- `load_dotenv()` reads your `.env` file and loads `GROQ_API_KEY` into environment variables (OS-level secret key-value pairs stored in memory for the current process).
- The `if not os.getenv(...)` check fails fast with a clear message if you forgot to save `.env` or made a typo in the key name.

### Section 2 (`FAISS.load_local(...)`)
- Notice we did not load `.txt` files or run a splitter at all! We jumped straight into the online pipeline by reloading the index you already built in Module 4.

### Section 3 (`vector_store.as_retriever(...)`)
- Converts the FAISS vector store into a standard LangChain `Runnable` (any LangChain building block that supports `.invoke()`, `.batch()`, and `.stream()`, and can be wired together with `|`).
- `search_kwargs={"k": 3}` tells it to return the top 3 matching chunks every time.

### Section 4 (`ChatGroq(model=..., temperature=0)`)
- `ChatGroq` automatically looks for `GROQ_API_KEY` in your environment variables—you don't even have to pass it manually.
- `temperature=0` (a randomness dial ranging from `0.0` = strictly factual/consistent to `1.0+` = creative/random) is critical in RAG so the model sticks closely to your documents instead of getting "creative."

### Section 5 (`ChatPromptTemplate.from_messages(...)`)
- Creates a structured chat template with two roles:
  - `"system"`: Sets the LLM's behavior and injects `{context}` (a placeholder that gets replaced with your retrieved chunks).
  - `"human"`: Holds `{question}` (a placeholder replaced by whatever the user typed).
- The `"If the answer is not in the context, say..."` line is your hallucination guardrail (an explicit escape hatch so the LLM feels allowed to say "I don't know" instead of guessing).

### `format_docs(docs)` Helper
- The retriever returns a Python `list[Document]`, but a prompt needs a plain string. This function extracts each chunk's filename and `page_content` and joins them with `---` dividers so the LLM can clearly tell where one chunk ends and the next begins.

### Approach A (`ask_rag_explicit`)
- Shows the 4 literal steps of online RAG one by one: `retriever.invoke()` → `format_docs()` → `prompt.invoke()` → `llm.invoke()`.
- `ai_message` is an `AIMessage` object (a wrapper holding both the text reply and extra info like token usage), so `.content` pulls out just the clean reply string.
- Returning both `answer` and `sources` lets you print exact citations (proof of which file the answer came from)—using a Python set (`{...}`) removes duplicate filenames when two chunks come from the same file.

### Approach B (`rag_chain = ... | ...` — LCEL)
- When you run `rag_chain.invoke(q2)`, the string `q2` enters the dictionary at the top in parallel (both keys run using the same input string):
  - `"context": retriever | format_docs` passes `q2` into `retriever`, then immediately pipes the resulting `list[Document]` into `format_docs`.
  - `"question": RunnablePassthrough()` (a pass-through helper that forwards the original input untouched) keeps `q2` intact as `"question"`.
- That dictionary `{"context": "...", "question": "..."}` flows through `| prompt` → `| llm` → `| StrOutputParser()` (a parser that strips away the `AIMessage` wrapper and returns a plain Python string).

### Test 3 (`"What is the capital of France?"`)
- The LLM obviously knows Paris is the capital of France from its training data—so if your system prompt and `temperature=0` worked properly, it should refuse to answer and tell you it's not in the provided documents!