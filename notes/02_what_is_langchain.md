LangChain is a Python framework (a structured toolbox of pre-built, standardized building blocks) for connecting LLMs to external data, databases, and tools using one common interface.

LangChain is an open-source framework that gives developers standardized building blocks—like model connectors, document loaders, prompts, vector stores, and tool calling—so we can build LLM apps like RAG pipelines and AI agents quickly without writing raw glue code for every provider.

## What's Actually Inside LangChain?

Instead of writing messy glue code from scratch, LangChain gives you universal plugs for every part of an AI app:

- **Universal Model Plugs:** ChatGroq, ChatOpenAI, and ChatGoogleGenerativeAI all use the exact same `.invoke()` method. Swap 1 line of code, and your entire app switches AI providers without breaking.
- **RAG Building Blocks:** Document loaders, text splitters, embedding wrappers, and vector store connectors (everything you used in Modules 1–6).
- **Prompts & Structured Outputs:** Clean prompt templates (ChatPromptTemplate) and parsers that force an LLM to reply in plain text (StrOutputParser) or strict JSON/Pydantic schemas (rigid data formats like `{"name": str, "age": int}` so your backend code never crashes).
- **Tool Calling (Giving LLMs Hands):** Wiring normal Python functions (like querying a SQL database, calling a weather API, or sending an email) so the LLM can decide when to run them.
- **LCEL (`|` Pipe Syntax):** A clean assembly-line syntax to connect all of the above (retriever | prompt | llm | parser).


