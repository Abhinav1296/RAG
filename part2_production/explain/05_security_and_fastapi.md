### Line-by-Line Explanation of `05_security_and_fastapi.py`

#### Section 1 (`API_KEY_TO_TENANT`, `INJECTION_PATTERNS`, `redact_pii`)
- `API_KEY_TO_TENANT` maps each secret key directly to an organization (`acme_corp` or `globex_inc`). Notice `AskRequest` does not even have a `tenant_id` field—users cannot fake which company they belong to.
- `INJECTION_PATTERNS` uses **Regex** (pattern-matching rules) to catch common jailbreak phrases like `"ignore previous instructions"` or `"reveal your system prompt"` in microseconds with zero AI cost.
- `redact_pii()` runs `EMAIL_PATTERN.sub(...)` and `PHONE_PATTERN.sub(...)` (`.sub()` = substitute/replace every match with a safe tag) and returns a boolean telling us whether PII was found and scrubbed.

#### Section 3 (`@asynccontextmanager async def lifespan(app: FastAPI)`)
- Everything above `yield` runs **once** when you start the server—loading `all-MiniLM-L6-v2`, `CrossEncoder`, FAISS, BM25, and `ChatGroq` into `APP_STATE` memory.
- Everything below `yield` runs **once** when you press `Ctrl + C` to shut down cleanly.

#### Section 4 (`verify_api_key_and_rate_limit` + `Depends(...)`)
- **Dependency Injection (`Depends(...)`)**: A FastAPI feature that automatically runs a security/helper function before your endpoint code executes and passes its return value into your endpoint. Every call to `/ask` automatically runs `verify_api_key_and_rate_limit` first.
- **HTTP Status Codes** (standardized web response numbers):
  - `401 Unauthorized` → Bad/missing API key.
  - `429 Too Many Requests` → Hit the rate limit (5 requests / 60 seconds).
  - `400 Bad Request` → Caught a prompt injection attack.
  - `200 OK` → Passed all checks and returned a clean answer.
- **Sliding Window Rate Limiter:** Keeps a list of Unix timestamps (`time.time()`) for each key, drops any timestamp older than 60 seconds, and blocks the request if 5 or more timestamps remain. *(In a multi-server cloud setup, you'd store those timestamps in Redis instead of a Python dictionary so all servers share the same counter.)*

#### Section 5 (`AskRequest` & `AskResponse` — Pydantic Schemas)
- `Field(..., min_length=3, max_length=500)` automatically rejects empty questions or 50,000-character token-bomb attacks with `422 Unprocessable Entity` before your code even runs.
- `response_model=AskResponse` guarantees your API always returns the exact promised JSON structure.

#### Section 7 (`@app.get("/health")` & `@app.post("/ask")`)
- `/health` is a lightweight **Health Check Endpoint** (a quick ping URL that cloud platforms like Azure, AWS, or Render hit every 30 seconds to verify your server hasn't crashed).
- `/ask` executes all 3 layers of **Defense in Depth**:
  1. **Input Guardrails** (Auth + Rate Limit + Injection + Input PII)
  2. **Isolated Hybrid RAG + Reranking**
  3. **Output Guardrail** (Output PII)
