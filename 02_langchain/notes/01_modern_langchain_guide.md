# Module 1: Universal Models, Streaming, Batching & LCEL Power Tools

In RAG, you used basic `|` pipes with `ChatGroq`. Now, let's upgrade to the **four core tools** that every real-world LangChain app uses.

## 1. `init_chat_model()` — The Universal Model Switchboard

Earlier, you imported `ChatGroq` directly. That works fine until your boss says, *"Switch from Groq to OpenAI or Gemini,"* and you have to hunt down and rewrite imports across 10 different files.

**`init_chat_model()`** is LangChain's universal model loader. It lets you swap AI providers by changing **one single string** (like `"groq"` → `"openai"` → `"google_genai"`), without touching the rest of your code.

## 2. `.invoke()` vs. `.stream()` vs. `.batch()` — The 3 Ways to Run a Chain

Every piece in LangChain is a **Runnable**—a standard building block that always supports the exact same three ways to run it:

| Method | How It Works | Best For |
| :--- | :--- | :--- |
| **`.invoke()`** | Waits silently until the **entire** answer is finished, then returns it all at once. | Simple background tasks where no human is staring at a screen. |
| **`.stream()`** | Delivers the answer **live, word-by-word** (just like ChatGPT). | Chatbots & UIs. Instead of a 4-second loading spinner, the user sees the first word in **\~200–400ms** (this is called **TTFT — Time To First Token**). |
| **`.batch()`** | Fires **multiple requests at the same time** (in parallel) instead of one-by-one in a `for` loop. | Bulk jobs (like summarizing 10 customer tickets at once). Finishes **3–5× faster**. |

> **Pro Tip for `.batch()`:** Always set **`max_concurrency`** (a speed cap on how many requests fly at the exact same time) so you don't accidentally hit API rate limits.

## 3. `RunnableLambda` — Plugging Normal Python Into a `|` Pipe

**`RunnableLambda`** is a simple adapter that wraps any normal Python `def` function so it snaps cleanly into a `|` LCEL chain.

It lets you run custom Python code—like cleaning messy user text, counting words, or formatting JSON—right in the middle of your AI pipeline without breaking the pipe.

## 4. `RunnableParallel` — Forking Your Assembly Line

**`RunnableParallel`** is a splitter that sends the exact same input to **2 or more chains at the exact same time**, then merges their results into one clean Python dictionary.

Instead of running Step A and waiting for it to finish before starting Step B, both run side-by-side:

```text
                        ┌──► [summary_chain] ──► "summary"
"vector databases" ──► ─┤                                    ├──► {"summary": ..., "quiz": ...}
   (clean_topic)        └──► [quiz_chain]    ──► "quiz"
```

---

# Module 2: Production Structured Outputs

In real backend apps, AIs don't just chat with humans—they feed data straight into databases, FastAPI JSON replies, SQL queries, and LangGraph routers. If an AI replies with *"Sure! Here is the JSON you asked for: `json ... `"*, calling `json.loads()` crashes your entire server.

**Structured Outputs** force an AI to return guaranteed, clean data objects (like a **Pydantic** model) instead of chatty paragraphs—turning a fuzzy chatbot into a reliable software component.

## 1. Plain Prompts vs. `.with_structured_output()` (The Napkin vs. Form Analogy)

Asking an AI for JSON in a normal text prompt is like asking a friend to write their address on a **blank napkin**: they might forget the PIN code, capitalize `"Priority"` wrong, or write *"Hope this helps!"* at the bottom.

**`.with_structured_output(Schema)`** hands the AI a **printed government form** where every single box has strict rules:

* **Allowed Choices (`Literal`):** A fixed dropdown menu of exact allowed words. For example, forcing `"severity"` to be *only* `"low"`, `"medium"`, `"high"`, or `"critical"`—never `"super urgent"`.
* **Number Limits (`Field(ge=0.0, le=1.0)`):** Sets strict minimum (`ge` = greater than or equal) and maximum (`le` = less than or equal) limits—guaranteeing a confidence score always stays between `0.0` and `1.0`.
* **Nested Objects (`list[ActionItem]`):** Lets you put smaller blueprints inside a bigger blueprint, pulling out clean lists of sub-items in one single pass.
* **Descriptions as Mini-Prompts (`Field(description="...")`):** A secret most beginners miss—LangChain sends your Pydantic field descriptions straight to the AI! Writing clear descriptions massively boosts accuracy.

## 2. How It Works Under the Hood (2 Strategies)

When you call `llm.with_structured_output(MySchema)`, LangChain automatically picks the best method your AI provider supports:

| Strategy | How It Works | When It's Used |
| :--- | :--- | :--- |
| **`method="function_calling"`** *(Tool Calling)* | Tricks the AI by pretending your Pydantic blueprint is a "tool" it must call with exact inputs, then turns those inputs straight into your Python object. | Default on Groq (`openai/gpt-oss-20b`) and supported by almost every modern AI. |
| **`method="json_schema"`** *(Strict JSON / Constrained Decoding)* | Uses a built-in guardrail (**Constrained Decoding**) that mathematically blocks the AI from typing any word or symbol that breaks your JSON rules. | Built natively into models like OpenAI GPT-4o / GPT-5, Gemini, and select Groq models. |

> **Quick Heads-Up:** Later in Module 4 (with LangChain's `create_agent`), these exact same two engines show up under the names **`ToolStrategy`** and **`ProviderStrategy`**.

## 3. The Production Secret Weapon: `include_raw=True`

By default, if an AI ever breaks a Pydantic rule (like returning text where a number was required), `structured_llm.invoke()` throws an error and crashes your code.

Passing **`include_raw=True`** gives you a safe **3-key dictionary** instead of crashing blindly:

* **`"raw"`** → The original `AIMessage` (great for checking exact token usage for billing and monitoring).
* **`"parsed"`** → Your clean, verified Pydantic object (or `None` if it failed).
* **`"parsing_error"`** → `None` if everything worked, or the exact error message so your app can retry or fall back smoothly.

---

# Module 3: Tool Calling (Giving LLMs Hands)

Up until now, your AI could only read text and reply with text. It couldn't check a live database, do exact math, call a weather API, or send an email.

**Tool Calling** (also called *Function Calling*) lets an AI ask your Python code to run outside actions for it. This is the exact bridge between a passive chatbot and an active **AI Agent**—an AI that can pick tools, read their results, and take multiple steps to solve a problem.

## 1. The #1 Myth About Tool Calling (The Restaurant Analogy)

Beginners almost always think: *"When I attach a Python function to Groq, the AI runs my Python code."*

**False!** An AI **never** runs your Python code. Think of it like a **restaurant**:

* **The AI = The Customer** reading a printed menu of available functions (`bind_tools`).
* **Your Python Script = The Kitchen** that actually cooks the food (runs the code).

Here is the exact **4-step back-and-forth loop** that every single agent framework—LangChain, LangGraph, CrewAI, AutoGen, and MCP—runs under the hood:

```text
1. YOU -> AI     : "Here is the user's question + a menu of 3 tools you can ask for."
2. AI  -> YOU    : (No text reply!) Instead, it hands you a JSON order slip:
                   tool_calls = [{"id": "call_abc1", "name": "get_order_status", "args": {"order_id": "ORD-102"}}]
3. YOU (Python)  : Reads the order slip, actually runs get_order_status("ORD-102") locally,
                   and wraps the result in a ToolMessage stamped with tool_call_id="call_abc1".
4. YOU -> AI     : Sends the full chat history (Question + AI Order Slip + ToolMessage result)
                   back to the AI -> AI writes the final clean English reply!
```

> **Why this matters:** Understanding this manual 4-step loop makes Module 4 (`create_agent`) and LangGraph (`ToolNode`) completely clear instead of feeling like magic.

## 2. The 3 Core Building Blocks of Tool Calling

### 1. `@tool` Decorator (Turning Functions into Tools)

A simple `@tool` tag placed above any normal Python function turns it into a LangChain Tool:

* **Docstrings Are Prompts:** In normal Python, a docstring (the triple-quoted note under `def`) is just for humans. In LangChain, **the AI reads your docstring** to decide *when* to pick that tool. A vague docstring = wrong tool calls.
* **Type Hints (`order_id: str`, `discount_pct: float`):** Automatically create a strict blueprint of required inputs so the AI passes the right data types.

### 2. `llm.bind_tools(tools)` (Handing Over the Menu)

Returns a new version of your LLM that knows about your tools.

* The AI is **not forced** to use a tool—if a user just asks *"Explain what a REST API is,"* the AI sees no tool is needed (`tool_calls == []`) and answers normally in 1 step.

### 3. `ToolMessage(content=..., tool_call_id=...)` (Sending the Kitchen's Result Back)

Every tool request from the AI comes with a unique **`tool_call_id`** (like a tracking receipt number, e.g., `call_9x7k`).

* When your Python code runs the function and sends the answer back, you **must** stamp the `ToolMessage` with that exact same `tool_call_id`—otherwise the AI API throws a `400 Bad Request` error because it doesn't know which order slip your answer belongs to.

---

# Module 4: Modern LangChain v1 Agents (`create_agent`), Memory & Middleware

In Module 3, you wrote a manual loop to send messages to the AI, catch `tool_calls`, run functions locally, and send `ToolMessages` back. Now that you know how it works under the hood, you never have to write that loop by hand again.

In **LangChain v1** (the modern setup that replaced old tools like `AgentExecutor` and `create_react_agent`), all of that shrinks down into **`create_agent()`**—built right on top of **LangGraph** so you get memory, streaming, and Middleware out of the box.

## 1. `create_agent()` — The Automated Agent Loop

Just pass in a **model**, a **list of tools**, and a **system prompt**. `create_agent()` builds a complete, automatic loop that calls the AI, runs tools whenever needed, feeds the results back, and stops on its own as soon as the AI has a final answer.

## 2. Short-Term Memory (`InMemorySaver` + `thread_id`)

Remember: **AIs have no memory by default (they are stateless)**—they forget everything the millisecond a request finishes.

To make an agent remember earlier messages in a chat, you attach a **Checkpointer** (a memory saver that takes a snapshot of the conversation after every single step):

* **`InMemorySaver` (For Testing):** Saves chat history right in your computer's RAM while your script is running. *(In a real live app, you swap this 1 line for a PostgreSQL or Redis checkpointer so memory doesn't wipe when the server restarts.)*
* **`thread_id` (Separate WhatsApp Chats):** A unique chat ID (like `"chat-user-1"`) passed inside your config. Think of it like separate WhatsApp chats: **Thread A** remembers you asked about `ORD-102`, while **Thread B** stays 100% separate and knows nothing about Thread A.

## 3. Middleware — The Airport Security Analogy

Think about taking a flight: your main job is flying from City A to City B, while the airport puts helpful checkpoints around the flight—ID check before boarding, bag X-ray at security, and customs after landing.

**Middleware** gives your agent those exact same plug-and-play checkpoints. They run automatically before and after your AI calls and tool calls without cluttering your main code:

| Middleware Type | What It Does | Example |
| :--- | :--- | :--- |
| **`PIIMiddleware`** | Automatically spots and hides private info (emails, credit cards, etc.) *before* it reaches the AI. | `PIIMiddleware("email", strategy="redact", apply_to_input=True)` |
| **`ModelCallLimitMiddleware`** | A **safety cap (circuit breaker)** that stops an agent after *N* AI calls so a stuck loop never drains your API bill. | `ModelCallLimitMiddleware(run_limit=5, exit_behavior="end")` |
| **`ToolRetryMiddleware`** | Automatically retries glitchy tools (like a brief database hiccup), waiting a little longer each time (`0.5s` → `1s` → `2s`). | `ToolRetryMiddleware(max_retries=2, backoff_factor=2.0)` |
| **`SummarizationMiddleware`** | Automatically shrinks old chat messages into a short summary when a long chat gets close to token limits. | Great for 50+ turn customer support bots. |
| **Custom `@wrap_tool_call`** | Your own Python wrapper that runs right before and after every tool call for logging, timing, or custom rules. | Building a custom audit logger. |

> **Bonus Tip:** Middleware also gives you hooks like `@before_agent`, `@before_model`, `@after_model`, `@after_agent`, and `@wrap_model_call`—letting you plug in custom checks at literally any stage of the loop.