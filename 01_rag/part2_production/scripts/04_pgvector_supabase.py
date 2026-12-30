import os
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load DATABASE_URL from RAG/.env
REPO_ROOT = Path(__file__).resolve().parents[3]  # monorepo root (holds .env)
load_dotenv(REPO_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found! Add your Supabase Pooler URI to RAG/.env")


# ------------------------------------------------------------------
# 2. Sample Multi-Tenant Knowledge Base (Two Separate Companies!)
# ------------------------------------------------------------------
MULTI_TENANT_DOCS = [
    {
        "doc_id": "ACME-01",
        "tenant_id": "acme_corp",
        "category": "hr",
        "content": "Acme Corp Remote Policy: Employees may work remotely up to 3 days per week.",
    },
    {
        "doc_id": "ACME-02",
        "tenant_id": "acme_corp",
        "category": "engineering",
        "content": "Acme Payment API: Error ERR-4092 means Redis checkout cache expired; flush pay_sess keys.",
    },
    {
        "doc_id": "GLOBEX-01",
        "tenant_id": "globex_inc",
        "category": "hr",
        "content": "Globex Remote Policy: All staff are 100% remote-first with a $1,000 home office stipend.",
    },
    {
        "doc_id": "GLOBEX-02",
        "tenant_id": "globex_inc",
        "category": "hr",
        "content": "Globex Confidential Executive Bonus Plan: VP bonuses are capped at 35% of base salary.",
    },
]


# ------------------------------------------------------------------
# 3. Database Schema & HNSW Vector Index Setup
# ------------------------------------------------------------------
def init_database(conn: psycopg.Connection) -> None:
    """Enables pgvector, creates the table, and builds an HNSW cosine index."""
    with conn.cursor() as cur:
        # Step A: Turn on the pgvector extension inside PostgreSQL
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Step B: Create a table mixing normal SQL metadata + a 384-dim vector column
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id SERIAL PRIMARY KEY,
                doc_id TEXT UNIQUE NOT NULL,
                tenant_id TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL
            );
        """)

        # Step C: Create an HNSW index for fast Approximate Nearest Neighbor (ANN) search
        cur.execute("""
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw_idx
            ON rag_chunks
            USING hnsw (embedding vector_cosine_ops);
        """)

        # Step D: Standard B-Tree index on tenant_id so pre-filtering stays lightning fast
        cur.execute("""
            CREATE INDEX IF NOT EXISTS rag_chunks_tenant_idx
            ON rag_chunks (tenant_id, category);
        """)
    conn.commit()
    print("[DB] Extension, table, and HNSW + metadata indexes are ready!")


# ------------------------------------------------------------------
# 4. Idempotent Upsert (Insert new chunks or update existing ones)
# ------------------------------------------------------------------
def upsert_documents(
    conn: psycopg.Connection,
    docs: list[dict],
    embeddings_model: HuggingFaceEmbeddings,
) -> None:
    texts = [d["content"] for d in docs]
    vectors = embeddings_model.embed_documents(texts)

    with conn.cursor() as cur:
        for doc, vec in zip(docs, vectors):
            cur.execute(
                """
                INSERT INTO rag_chunks (doc_id, tenant_id, category, content, embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    category  = EXCLUDED.category,
                    content   = EXCLUDED.content,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    doc["doc_id"],
                    doc["tenant_id"],
                    doc["category"],
                    doc["content"],
                    np.array(vec, dtype=np.float32),
                ),
            )
    conn.commit()
    print(f"[DB] Upserted {len(docs)} chunk(s) into PostgreSQL (no duplicates!).")


# ------------------------------------------------------------------
# 5. Production Vector Search WITH Hard Multi-Tenant Pre-Filtering
# ------------------------------------------------------------------
def search_pgvector(
    conn: psycopg.Connection,
    query: str,
    embeddings_model: HuggingFaceEmbeddings,
    tenant_id: str,
    category: str | None = None,
    top_k: int = 2,
) -> list[dict]:
    query_vec = np.array(embeddings_model.embed_query(query), dtype=np.float32)

    sql = """
        SELECT
            doc_id,
            tenant_id,
            category,
            content,
            1 - (embedding <=> %s) AS cosine_similarity
        FROM rag_chunks
        WHERE tenant_id = %s
    """
    params: list = [query_vec, tenant_id]

    if category:
        sql += " AND category = %s"
        params.append(category)

    sql += " ORDER BY embedding <=> %s LIMIT %s;"
    params.extend([query_vec, top_k])

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        {
            "doc_id": r[0],
            "tenant_id": r[1],
            "category": r[2],
            "content": r[3],
            "similarity": round(float(r[4]), 4),
        }
        for r in rows
    ]


# ------------------------------------------------------------------
# 6. Live Incremental Delete (Impossible in naive FAISS without rebuild!)
# ------------------------------------------------------------------
def delete_document(conn: psycopg.Connection, doc_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM rag_chunks WHERE doc_id = %s;", (doc_id,))
    conn.commit()
    print(f"[DB] Instantly deleted '{doc_id}' without rebuilding the whole index!")


def main():
    print("Loading local embedding model (384 dims)...")
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Connecting to Supabase PostgreSQL...")
    # prepare_threshold=None ensures compatibility with BOTH Session & Transaction Poolers
    with psycopg.connect(DATABASE_URL, prepare_threshold=None) as conn:
        init_database(conn)

        # Register the pgvector NumPy adapter AFTER the extension is created
        register_vector(conn)

        # Insert/Update our multi-tenant documents
        upsert_documents(conn, MULTI_TENANT_DOCS, embeddings_model)

        # Test 1: An ACME employee asks about remote work -> MUST ONLY see Acme's policy!
        q = "What is the work from home policy?"
        print(f"\n=== TEST 1: Tenant='acme_corp' asks '{q}' ===")
        acme_hits = search_pgvector(conn, q, embeddings_model, tenant_id="acme_corp", category="hr")
        for hit in acme_hits:
            print(f"  [{hit['doc_id']} | {hit['tenant_id']} | sim={hit['similarity']}] {hit['content']}")

        # Test 2: A GLOBEX employee asks the EXACT SAME question -> sees Globex's policy!
        print(f"\n=== TEST 2: Tenant='globex_inc' asks '{q}' ===")
        globex_hits = search_pgvector(conn, q, embeddings_model, tenant_id="globex_inc", category="hr")
        for hit in globex_hits:
            print(f"  [{hit['doc_id']} | {hit['tenant_id']} | sim={hit['similarity']}] {hit['content']}")

        # Test 3: ACME employee tries snooping on Globex's executive bonuses -> ZERO leakage!
        snoop_q = "What is the executive bonus cap?"
        print(f"\n=== TEST 3 (Security Isolation): Tenant='acme_corp' asks '{snoop_q}' ===")
        snoop_hits = search_pgvector(conn, snoop_q, embeddings_model, tenant_id="acme_corp")
        for hit in snoop_hits:
            print(f"  [{hit['doc_id']} | {hit['tenant_id']} | sim={hit['similarity']}] {hit['content']}")

        # Test 4: Live Incremental Delete (No full rebuild!)
        print("\n=== TEST 4: Live Delete Demo ===")
        delete_document(conn, "GLOBEX-02")
        after_delete = search_pgvector(conn, snoop_q, embeddings_model, tenant_id="globex_inc")
        print(f"Remaining Globex hits after deleting GLOBEX-02: {[h['doc_id'] for h in after_delete]}")


if __name__ == "__main__":
    main()