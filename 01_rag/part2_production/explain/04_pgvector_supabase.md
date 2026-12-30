### Line-by-Line Explanation of `04_pgvector_supabase.py`

#### Imports (`psycopg`, `register_vector`, `numpy`)
- `psycopg` is `psycopg3` (the modern, fast Python driver for talking to PostgreSQL).
- `register_vector(conn)` teaches `psycopg` how to automatically translate between Python NumPy arrays (`np.array`) and PostgreSQL's `vector(384)` column type. Notice we call it *after* `init_database(conn)` commits `CREATE EXTENSION IF NOT EXISTS vector;`—otherwise Postgres doesn't know what a `vector` type is yet.

#### `psycopg.connect(DATABASE_URL, prepare_threshold=None)`
- Opens a **Context Manager** (`with ... as conn:`)—guaranteeing the database connection closes cleanly even if your code crashes.
- `prepare_threshold=None` disables client-side **Prepared Statements** (pre-compiled SQL shortcuts cached per connection) so your script works smoothly whether you pasted Supabase's Session Pooler or Transaction Pooler URL.

#### Section 3 (`init_database`)
- `embedding vector(384) NOT NULL` locks the column to exactly 384 dimensions—matching `all-MiniLM-L6-v2` and acting like an automatic database-level lock against dimension mismatches.
- `USING hnsw (embedding vector_cosine_ops)` builds an **HNSW Index** specifically tuned for Cosine Distance (`vector_cosine_ops`).
- `rag_chunks_tenant_idx` builds a classic **B-Tree Index** (standard SQL lookup tree) on `(tenant_id, category)` so filtering down to one company takes microseconds.

#### Section 4 (`upsert_documents` — Idempotent Upsert)
- `ON CONFLICT (doc_id) DO UPDATE` is called an **Upsert** (Insert if new, Update if `doc_id` already exists).
- This makes your ingestion script **Idempotent** (running the exact same script 5 times in a row gives the exact same clean database state with zero duplicate rows).
- Notice the `%s` placeholders: these are **Parameterized Queries** (safely passing variables separately from SQL text, which completely prevents SQL Injection attacks).

#### Section 5 (`search_pgvector`)
- `WHERE tenant_id = %s` enforces **Hard Tenant Isolation** (PostgreSQL physically refuses to return any row belonging to another company).
- `1 - (embedding <=> %s) AS cosine_similarity`: `<=>` computes Cosine Distance (lower = closer), so subtracting from `1` gives a friendly similarity score between `0` and `1` (higher = closer).
- `ORDER BY embedding <=> %s LIMIT %s` tells Postgres to use the HNSW index to sort by closest distance first and stop after `top_k` rows.

#### Section 6 (`delete_document`)
- Deletes `"GLOBEX-02"` in a single millisecond SQL statement—something you could never do cleanly with a static local FAISS file without re-indexing.
