# MiniRAG

Small, production-minded Retrieval-Augmented Generation (RAG) app built with **FastAPI** and **Streamlit**. Users paste or upload text, chunks are stored in **Qdrant Cloud**, and queries run **top-k retrieval → MMR → Cohere Rerank → grounded Gemini answer** with inline `[1]`, `[2]` citations, latency breakdown, and rough token/cost estimates.

- **Live URL (Streamlit UI):** `TBD — add after deploying`
- **Live API (FastAPI):** `TBD — add after deploying`
- **Resume Link:** `TBD — add your resume URL`

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>(frontend/app.py)"] -->|POST /ingest, /query| API["FastAPI Backend<br/>(backend/app/main.py)"]
    API -->|chunk + SHA-256 UUID| EMB["Gemini Embeddings<br/>gemini-embedding-001 (768d)"]
    EMB -->|upsert / search| QDR["Qdrant Cloud<br/>minirag_chunks (Cosine)"]
    QDR -->|top-12 + vectors| MMR["MMR Diversifier<br/>(lambda=0.7 -> top-8)"]
    MMR -->|top-8 passages| RR["Cohere Rerank<br/>rerank-v3.5 (top-4)"]
    RR -->|score >= 0.15| LLM["Gemini 3.5 Flash Lite<br/>Grounded [1][2] Answer"]
    RR -->|score < 0.15| NOA["Graceful No-Answer"]
```

## Vector DB & Index Config

| Setting | Value |
| --- | --- |
| Provider | Qdrant Cloud (hosted) |
| Collection Name | `minirag_chunks` |
| Dimensionality | `768` (`outputDimensionality=768`) |
| Distance Metric | `Cosine` |
| Upsert Strategy | Deterministic UUIDv5 ID from `source \| title \| position \| SHA-256(chunk)` — re-ingesting identical text overwrites in place (idempotent) |

## Chunking, Retriever & Reranker Settings

| Parameter | Default | Notes |
| --- | --- | --- |
| Embedding Model | `gemini-embedding-001` | Google AI Studio REST API |
| Chunk Size | `900` tokens (~3,600 chars) | Prefers `\n\n`, `. `, `\n`, space boundaries |
| Chunk Overlap | `12%` (~108 tokens) | Preserves cross-boundary context |
| Citation Metadata | `source`, `title`, `position`, `total_chunks`, `char_start`, `char_end`, `content_hash` | Stored in Qdrant payload |
| Vector Top-k | `12` | Retrieved with payload & vectors |
| MMR Top-k / `lambda` | `8` / `0.7` | Reduces near-duplicate chunks |
| Reranker | `rerank-v3.5` (Cohere) | Selects top `4` passages |
| No-Answer Gate | `MIN_RERANK_SCORE=0.15` | Skips LLM call when context is weak or empty |
| LLM | `gemini-3.5-flash-lite` | Temperature `0.2`, inline `[1]`, `[2]` citations |

## Providers & Environment Variables

All provider keys stay **server-side** in FastAPI. Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Required backend env vars: `QDRANT_URL`, `QDRANT_API_KEY`, `GEMINI_API_KEY`, `COHERE_API_KEY`.
Frontend env/secret: `API_BASE_URL` (defaults to `http://localhost:8000`).

## Quick Start (Local)

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env      # fill in your API keys
```

Run FastAPI backend:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Run Streamlit frontend (new terminal):

```bash
streamlit run frontend/app.py
```

Run unit & API tests (offline, mocked HTTP):

```bash
pytest -v
```

## Free Hosting

- **FastAPI Backend (Render / HF Spaces / Fly.io):** Deploy using the included `Dockerfile`. Set `QDRANT_URL`, `QDRANT_API_KEY`, `GEMINI_API_KEY`, `COHERE_API_KEY`, and optionally `CORS_ORIGINS` as server secrets.
- **Streamlit UI (Streamlit Community Cloud):** Point to `frontend/app.py` and set `API_BASE_URL` in Streamlit Secrets to your deployed FastAPI URL.

## Evaluation (5-Q/A Gold Set)

Included under `eval/`:
- `eval/sample_doc.md` — concise MiniRAG handbook reference document.
- `eval/gold_set.json` — 5 Q/A pairs (4 in-scope with expected keywords + 1 out-of-scope testing graceful `no_answer: true`).
- `eval/run_eval.py` — ingests `sample_doc.md`, queries `/query`, and reports keyword recall, citation presence, and overall pass rate.

Run against a live backend:

```bash
python eval/run_eval.py --base-url http://localhost:8000
```

| ID | Focus | Expected Behavior |
| --- | --- | --- |
| `q1` | Vector DB config | Cites `minirag_chunks`, `768`, `Cosine` |
| `q2` | Idempotent upsert | Explains deterministic SHA-256 UUID IDs |
| `q3` | Chunking params | States `900` tokens and `12%` overlap |
| `q4` | No-answer gate | Explains skipping LLM below `0.15` |
| `q5` | Out-of-scope pricing | Returns `no_answer: true`, 0 citations |

*Live precision/recall run not executed yet (requires your cloud API keys). Update this table after running `eval/run_eval.py`.*

## Remarks (Limits, Trade-offs & Next Steps)

- **Free-tier limits:** Gemini AI Studio, Cohere Rerank trial keys, and Qdrant free tier enforce RPM/token quotas; `/query` maps upstream `429` cleanly without leaking keys.
- **Token/cost estimates:** Uses a `4 chars ≈ 1 token` heuristic for embeddings/fallback plus public list pricing constants — avoids adding a tokenizer dependency, so treat dollar figures as rough estimates.
- **Dense + MMR vs Hybrid:** No BM25/sparse keyword fusion yet; exact IDs or rare acronyms may rank lower than semantic phrasing.
- **Auth & CORS:** No user auth or per-user Qdrant namespace isolation yet; `CORS_ORIGINS` defaults to `*` for easy setup and should be restricted in production.
- **Next steps:** Add PDF parsing (`pypdf`), optional hybrid search (Qdrant sparse vectors), per-session namespaces, and automated CI eval runs.
