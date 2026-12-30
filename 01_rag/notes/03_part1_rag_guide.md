# Module 1: RAG Basics & The Document Object

## 1. Why RAG Exists: The Open-Book Exam Analogy

Think of a regular **LLM (Large Language Model)** as a super smart student taking a **closed-book exam**. It memorized a huge chunk of the internet up to a certain date. Ask it a general question and it does great—but it hits two big walls:

1. **Outdated Info & Making Things Up (Hallucinations)**
   Ask about recent events that happened after its training date, and instead of saying "I don't know," it guesses words that sound right—confidently making up fake facts.

2. **No Access to Your Private Files**
   It cannot see your company's HR policies, code docs, or personal notes. Retraining the AI every time a file changes is way too slow and expensive.

### How RAG Fixes This

**RAG (Retrieval-Augmented Generation)** turns that closed-book exam into an **open-book exam**.

Before the AI writes a single word, four simple steps happen behind the scenes:

1. **Search (Retrieve):** A fast "librarian" (**Retriever**) searches your private filing cabinet (**Vector Store**).

2. **Pick (Select):** It pulls out only the most helpful snippets (**Context**).

3. **Add (Augment):** It pastes those snippets into the prompt right next to your question.

4. **Answer (Generate):** It tells the AI: *"Answer using ONLY these snippets."*

## 2. The Two-Pipeline Mental Model

Every RAG system—whether it's a tiny 50-line script or a massive company app—splits cleanly into two separate pipelines:

### 1. Offline: The Setup Pipeline (Data Ingestion)

*Runs only when you add or update files.*

`Raw Files (PDF, TXT, HTML, Excel)` → `Read into Documents` → `Split into Small Chunks` → `Turn into Numbers (Embeddings)` → `Save to Vector Store`

### 2. Online: The Q&A Pipeline (Query & Retrieval)

*Runs every time a user asks a question.*

`User Question` → `Turn Question into Numbers` → `Search Vector Store for Best Chunks` → `Send Chunks + Question to AI` → `Accurate Answer`

> **Why split them?** This is what keeps RAG fast and cheap. You only have to process and save your files **once**. After that, you just load the saved database whenever someone asks a question.

# Module 2: Loading Your Data (Document Loaders)

## 1. The Mental Model: Universal Travel Adapters

Real-world data comes in all kinds of messy formats—`.txt`, `.pdf`, `.csv`, `.docx`, web pages, and more. If every next step in your code had to understand every single file type, your code would quickly turn into a giant mess of `if/else` statements.

**Document Loaders** fix this by acting like **universal travel adapters**:

* Whatever file you plug in (a `.txt`, a `.pdf`, or a folder of 50 files), the exact same standard shape comes out: a `list[Document]`.

### Two Simple Rules for LangChain Loaders

1. **Same pattern every time:** Give the loader a file path (or folder path), then call `.load()` to get back a `list[Document]`.

2. **Always a list:** Even if you only load one single file, `.load()` still gives you back a list.

## 2. The Three Main Loaders to Know

| Loader | What It Reads | What You Get Back | Watch Out / Pro Tip | 
| ----- | ----- | ----- | ----- | 
| **`TextLoader`** | Single `.txt` file | 1 `Document` for the whole file | Always add `encoding="utf-8"` on Windows to avoid text errors. | 
| **`PyPDFLoader`** | Single `.pdf` file | 1 `Document` per page (page numbers start at 0) | Great for normal digital PDFs; struggles with scanned images or complex tables. | 
| **`DirectoryLoader`** | Whole folder of files | All `Documents` from matching files | Use `glob="**/*.txt"` or `glob="**/*.pdf"` (`**` checks subfolders too) and tell it which loader to use (`loader_cls`). | 

### Picking the Right PDF Reader

* **Normal text PDFs** → `PyPDFLoader` (uses `pypdf`)

* **PDFs with tables & strict layouts** → `PyMuPDFLoader` (`pymupdf`) or `PDFPlumberLoader`

* **Scanned / image-only PDFs** → Loaders that can read text from images (like `UnstructuredPDFLoader` or OCR tools)

## 3. `.load()` vs `.lazy_load()` (A Good Habit to Build)

* **`.load()` (All at once):** Reads every single file and page into your computer's memory (RAM) at the same time before giving you a list. This is totally fine for 5–20 files, but it will freeze or crash your computer if you try it on 1,000+ PDFs.

* **`.lazy_load()` (One by one):** Works like a conveyor belt. It hands you one `Document` at a time (using a Python generator), keeping your computer's memory usage low even on massive folders.

> **Quick Tip:** `langchain_community` loaders are awesome for learning and quick projects. For big real-world apps, though, it's smart to use smaller standalone packages—or write your own tiny custom loader with `lazy_load()`—so your project stays fast and lightweight.

## 4. What is a "Document" Really? (The Plastic Sleeve Analogy)

Don't let the word **"Document"** trick you into thinking it means "one whole file."

Think of a LangChain `Document` as a **clear plastic folder sleeve** holding one piece of paper, with a **sticky note** stuck to the corner:

* **The paper inside (`page_content`):** Just a plain Python string of text.

* **The sticky note on the corner (`metadata`):** A plain Python dictionary telling you where that paper came from (like the file name or page number).

A `Document` is literally just a tiny Python wrapper that glues those two things together so the sticky note never gets lost as the text moves through your pipeline:

* **`TextLoader`:** Reads a `.txt` file and puts the whole thing into **1 sleeve** → `[Document]`.

* **`PyPDFLoader`:** Reads a 40-page PDF and puts each page into its **own sleeve** → `[Document_p0, Document_p1, ..., Document_p39]`.

* **Next up (Module 3 - Chunking):** We'll take those sleeves, cut the long text into smaller paragraphs, and put each small piece into a brand-new sleeve—copying the original sticky note onto every single one.

# Module 3: Chunking Strategies (Text Splitters)

## 1. Why Can't We Just Embed Whole Documents?

Imagine you have a 100-page PDF manual and a user asks: *"What is the refund deadline?"*

You can't just throw a whole 50-page document into your AI or search system. Here are the three main reasons why:

1. **Strict Size Limits (Token Limits)**
   An **embedding model** (the AI tool that turns text into numbers representing its meaning) can only read so much text at once. This limit is measured in **tokens** (roughly 1 word or \~4 characters in English). Many popular local models stop reading around 256–512 tokens—anything past that gets silently cut off and lost forever.

2. **Blurry Meaning (The Smoothie Problem)**
   An embedding turns a piece of text into a single point on a "meaning map." If one giant chunk mixes HR policies, Wi-Fi passwords, and refund rules all together, its meaning becomes a blended smoothie of all three. When someone asks about refunds, the search tool struggles to find a clean match.

3. **Cost, Speed, and Lost Focus**
   Even if your LLM can read a huge amount of text at once (a big **context window**), stuffing 30 unrelated pages into every question wastes money, slows down the reply, and makes the AI lose focus in the middle of all that extra text.

> **The Fix:** **Chunking** solves all three problems by slicing each big `Document` into small, focused, bite-sized `Documents` before turning them into numbers.

## 2. The Two Main Settings Every Splitter Uses

When you split text into chunks, there are two main dials you control:

### 1. `chunk_size` (How big each piece is)

This sets the maximum length of each chunk (usually counted in characters, or in tokens if you use a token splitter).

* **Too small (e.g., 50 characters):** You get tiny, broken pieces with no meaning (like *"within 14 days."* — 14 days of what?).

* **Too big (e.g., 4,000 characters):** Too many topics mix together and search accuracy drops.

* **Good starting point:** **500 to 1,000 characters** for normal text and PDFs.

### 2. `chunk_overlap` (The safety bridge between pieces)

This sets how many characters from the end of Chunk 1 get repeated at the start of Chunk 2.

* **Why we need it:** Imagine an important sentence gets chopped right in half between Chunk 1 and Chunk 2. Overlap builds a small "bridge" so sentences at the edges stay whole in at least one chunk.

* **Good starting point:** **10% to 20%** of your `chunk_size` (for example, `chunk_size=1000` and `chunk_overlap=200`).

## 3. `CharacterTextSplitter` vs. `RecursiveCharacterTextSplitter`

| Splitter | How It Cuts Text | Verdict | 
| ----- | ----- | ----- | 
| **`CharacterTextSplitter`** | Uses only **one** cutting rule (like `"\n\n"` for paragraphs). If a paragraph is longer than your `chunk_size`, it can't break it nicely and ends up making chunks that are too big. | Too strict for messy, real-world PDFs. | 
| **`RecursiveCharacterTextSplitter`** | Uses a **backup list** of cutting rules in order: first tries `"\n\n"` (paragraphs) → if still too big, tries `"\n"` (new lines) → then `" "` (spaces/words) → finally `""` (single letters). | **The go-to default choice.** Keeps paragraphs and sentences whole whenever possible. | 

### Key Rule: Automatic Sticky Note Copying (Metadata Inheritance)

When you run `splitter.split_documents(docs)`, every new chunk you get back is still a `Document` object. Better yet, it automatically copies the original `metadata` (the sticky note with the file name and page number) onto every single new chunk—so you never lose track of where a piece of text came from.

# Module 4: Embeddings & Vector Stores

## 1. What is an Embedding? (The Grocery Store Map Analogy)

Computers can't "read" English or naturally understand that *"vacation"* and *"paid leave"* mean almost the same thing. They only understand numbers.

An **embedding** solves this by turning a piece of text into a list of decimal numbers (called a **vector**) that represents its meaning.

Think of it like a **giant grocery store map**:

* **Apples** and **Bananas** sit in the same aisle (their map coordinates are super close).

* **Shampoo** sits way across the store (its coordinates are far away).

An **embedding model** (a small, specialized AI built purely to turn text into meaning-coordinates—not to chat) reads each chunk and gives back a list of numbers like `[0.021, -0.418, 0.193, ...]`.

* **Dimensions:** This is just the count of numbers in that list. For example, **`all-MiniLM-L6-v2`** is a fast, free local model that turns every chunk into **384 numbers** (384 dimensions).

* **Why this beats `Ctrl+F`:** Regular `Ctrl+F` search only looks for exact matching words. With embeddings, even if a user asks *"How does RAG avoid retraining?"* and your note says *"updates knowledge without fine-tuning,"* both sentences still land in the exact same neighborhood on the map—so the search finds it anyway.

## 2. How Similarity Search Finds the Best Chunks

When a user asks a question, your Q&A pipeline turns that question into a 384-number vector too. Then, it uses simple math to measure how close the question is to every saved chunk on the map:

* **L2 / Euclidean Distance:** Measures the straight-line distance between two points on the map. **A smaller number means a closer, better match.** (This is what **FAISS** uses by default.)

* **Cosine Similarity:** Measures the angle between two arrows pointing from the center of the map. **Closer to `1.0` means a better match.**

> **The Golden Rule of Embeddings:** You **must** use the exact same embedding model when saving your chunks (offline) and when searching them (online). Mixing two different models is like taking a GPS coordinate from Google Maps and trying to look it up on a map of Mars—the numbers won't line up at all.

## 3. What is a Vector Store? (FAISS vs. ChromaDB)

If you have 100,000 chunks, looping through every single one in plain Python to calculate distances is way too slow. A **vector store** is a special database built just to store vectors and find the closest matches in milliseconds.

| Vector Store | What It Is | Best For | 
| ----- | ----- | ----- | 
| **`FAISS`** *(Facebook AI Similarity Search)* | A super-fast local search engine (built by Meta) that saves directly to two files on your computer (`index.faiss` + `index.pkl`). | Fast local pipelines and lightweight setups. | 
| **`ChromaDB`** | A lightweight local database that stores your vectors, text, and sticky notes (`metadata`) all together with built-in filtering. | Quick prototypes when you want easy tag filtering (like filtering by `department="HR"` before searching). | 

*(Note: For big production apps, teams also use tools like **PGVector**, which adds vector search right inside a regular PostgreSQL database.)*

### Why Saving to Disk (Persistence) Matters

Turning 500 PDFs into embeddings takes time—and costs money if you use a paid API. **Persistence** just means saving your finished vector store permanently to your hard drive/SSD. That way, you only build it **once**, and every time you run your app later, it reloads in under a second.

# Module 5: Retrieval, Augmentation & Generation (Full End-to-End RAG)

Up to Module 4, you basically have a smart search engine—it finds and returns raw matching chunks. Now, you plug in an **LLM** (the AI that writes answers) to turn that search engine into a **full RAG pipeline** that reads the facts and writes a clean, human-friendly answer.

## The 3 Final Pieces of the Online Pipeline

### 1. Retriever (`.as_retriever()`)

Instead of manually calling `similarity_search()` every time, LangChain lets you wrap your vector store (like FAISS) into a **Retriever**. It's a simple, standard wrapper: you hand it a question using `.invoke()`, and it hands back a `list[Document]`.

You can choose how it searches:

* **`search_type="similarity"`:** Simply grabs the top `k` closest chunks.

* **`search_type="mmr"` (Maximal Marginal Relevance):** A smarter search mode that picks chunks that are both **relevant** to the question AND **different** from each other. This stops your top 3 results from being 3 nearly identical overlapping paragraphs.

### 2. Augmentation (`ChatPromptTemplate` + Grounding)

**Augmentation** just means pasting the matching chunks into the prompt right alongside the user's question. This is the exact step where you stop the AI from making things up (hallucinating).

You give the AI a strict **system prompt** (a hidden rulebook sent before the user's question) that enforces **grounding**—telling the AI: *"Answer ONLY using the text provided below. If the answer isn't there, just say 'I don't know.'"*

### 3. Generation & LCEL (LangChain Expression Language)

**LCEL** is LangChain's clean, modern way of connecting steps together using the pipe symbol (`|`). Think of it like a **factory assembly line**: whatever comes out of Step 1 flows straight into Step 2.

```text
User Question ──► Retriever ──► Format Chunks ──► Prompt Template ──► LLM ──► Clean Text Answer
```

Once everything is wired up like this, a user asks a question, the retriever grabs the right facts, the prompt wraps them with strict rules, and the LLM generates a reliable, accurate answer.