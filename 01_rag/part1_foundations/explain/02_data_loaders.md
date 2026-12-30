### Imports (`from pathlib import Path` & `document_loaders`)
- `Path` comes from `pathlib` (Python's built-in library for handling file and folder paths cleanly across Windows, Mac, and Linux without messing up `\` vs `/` slashes).
- `TextLoader`, `PyPDFLoader`, and `DirectoryLoader` are wrappers (helper classes that hide messy file-reading logic behind one simple `.load()` method).

### `DATA_DIR = Path(__file__).resolve().parents[2] / "data"`
- `__file__` is the path to the current script (`.../RAG/01_rag/part1_foundations/scripts/02_data_loaders.py`).
- `.resolve()` converts it to a full absolute path (the complete path starting from `C:\...`).
- `.parents[2]` walks up the folder tree from the script: `parents[0]` is `scripts/`, `parents[1]` is `part1_foundations/`, and `parents[2]` is the `01_rag/` folder. Then `/ "data"` joins `data` onto it. That guarantees the script finds `01_rag/data/` no matter which folder your terminal is currently inside.

### Block 1 (`TextLoader`)
- `TextLoader(str(...), encoding="utf-8")` prepares the loader. `encoding="utf-8"` (the standard text character map covering English, symbols, and international characters) prevents Windows from crashing on special characters.
- `.load()` reads the file and returns a `list[Document]` (here, a list of length 1).
- `txt_docs[0].page_content[:120]` grabs the first item in the list and slices its first 120 characters just for a clean terminal preview.

### Block 2 (`DirectoryLoader`)
- `glob="**/*.txt"` uses a glob pattern (a wildcard search rule). `**` means "look inside this folder AND any subfolders inside it," and `*.txt` means "only match files ending in `.txt`."
- `loader_cls=TextLoader` tells `DirectoryLoader` which underlying loader to use for each matched file, and `loader_kwargs={"encoding": "utf-8"}` passes extra keyword arguments (named settings) down to `TextLoader`.
- `enumerate(dir_docs, start=1)` loops through the list while giving you a counter `i` starting at `1`.

### Block 3 (`lazy_load()`)
- Instead of building a full list in RAM first, `dir_loader.lazy_load()` returns a generator (a Python object that yields one item at a time on demand during a `for` loop, then discards it unless you save it).
- `Path(doc.metadata['source']).name` extracts just the filename (like `python_intro.txt`) instead of printing the whole `C:\Users\...` path.

### Block 4 (`PyPDFLoader`)
- `list(DATA_DIR.glob("*.pdf"))` checks if any `.pdf` files exist directly inside `RAG/data/`.
- If found, `PyPDFLoader` reads the first PDF and creates 1 `Document` per page, automatically filling metadata with `source` and `page`.
- `.replace("\n", " ")` replaces line breaks with spaces so the 200-character preview prints cleanly on one line.