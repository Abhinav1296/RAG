### Import (`langchain_text_splitters`)
- LangChain separated splitters into their own lightweight package so you can use them without loading heavy LLM libraries.

### Section 2 (`loader.load()`)
- Reuses your Module 2 `DirectoryLoader` to pull `python_intro.txt` and `rag_notes.txt` into `raw_docs` (a list of 2 `Document` objects).

### Section 3 (`RecursiveCharacterTextSplitter(...)`)
- `chunk_size=120`: Targets a maximum of 120 characters per chunk (intentionally small here because our two sample `.txt` files are short—this lets you actually see the split and overlap happen in your terminal).
- `chunk_overlap=30`: Repeats up to 30 characters from the end of one chunk at the start of the next so meaning isn't cut cleanly in half.
- `length_function=len`: Tells the splitter to measure chunk size using Python's built-in `len()` (counting characters). Later in production, you can swap this for a tokenizer function (a function that counts AI tokens instead of raw characters).
- `separators=["\n\n", "\n", " ", ""]`: The exact fallback order—try cutting at blank lines (paragraphs) first, then single newlines, then spaces between words, and only slice mid-word (`""`) as an absolute last resort.

### Section 4 (`text_splitter.split_documents(raw_docs)`)
- Takes your `list[Document]` and outputs a longer `list[Document]`.
- *(Note: There is also a `.split_text(str)` method for raw strings, but in RAG pipelines you almost always use `.split_documents(docs)` because it preserves metadata automatically.)*

### Section 5 (`repr(chunk.page_content)`)
- `repr()` (Python's "raw representation" function) prints hidden characters like `\n` explicitly and wraps the string in quotes, making it super easy to spot the exact overlapping words shared between Chunk 1 and Chunk 2.
- Printing `chunk.metadata` proves metadata inheritance: even though 1 file turned into multiple chunks, every single chunk still knows its exact source file.

### Section 6 (PDF Production Test)
- Uses realistic production numbers (`chunk_size=1000`, `chunk_overlap=200`) if a PDF is present in `RAG/data/`, showing how e.g. a 10-page PDF might expand into ~35–45 chunks while keeping each chunk's `page` number intact.