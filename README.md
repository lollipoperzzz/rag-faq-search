# RAG FAQ search

FastAPI service for **FAQ-style retrieval**: MongoDB Atlas **vector search** returns candidate passages, **Voyage AI** reranks them, and the API returns structured results plus a **`context_for_prompt`** string for your chat layer to paste into an LLM prompt.

## Prerequisites

- **MongoDB Atlas** cluster with **Vector Search** enabled on the target collection (Community Edition does not provide Atlas Vector Search).
- **Voyage AI** API key ([API key docs](https://docs.voyageai.com/docs/api-key-and-installation)).
- Embeddings in Atlas must match your chosen embedding model. Defaults use **`voyage-3-lite`** (**512 dimensions**, cosine). If you change `VOYAGE_EMBED_MODEL`, recreate embeddings and update the vector index definition accordingly.

## Atlas vector index

1. In Atlas, open **Search** → create a **vector search** index on the same database/collection as `FAQ_COLLECTION_NAME` (default `faq_chunks`).
2. Set the index name to match `VECTOR_INDEX_NAME` (default `faq_vector_index`).
3. Use the JSON in [docs/atlas_vector_index.json](docs/atlas_vector_index.json) as the index definition (512 dimensions for `voyage-3-lite`).

## Configuration

Copy [.env.example](.env.example) to `.env` and set at least `MONGODB_URI` and `VOYAGE_API_KEY`. For **`POST /v1/answer`**, also set **`OPENAI_API_KEY`** (or point **`OPENAI_BASE_URL`** at another OpenAI-compatible API).

Optional: set `RAG_API_KEY` so callers must send `Authorization: Bearer <RAG_API_KEY>` or `X-API-Key: <RAG_API_KEY>`.

## Install and run

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=. python3 -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Ingest FAQ data

Input is a JSON **array** of objects with a `text` field and optional `metadata` object. You may also wrap the array in `{ "items": [ ... ] }`.

- If `metadata.faq_id` is set, documents are **upserted** on that key.
- Otherwise a new document is **inserted** with a generated `_id`. You may supply your own `_id` (24-hex string) to upsert by id.

```bash
PYTHONPATH=. python3 scripts/ingest_faq.py --input data/sample_faq.json
```

### Ingest FAQ PDF (HTTP)

`POST /v1/ingest/pdf` accepts **multipart/form-data**: a PDF file plus optional fields **`faq_id`** (stable id for upserts; if omitted, a slug is derived from the filename) and **`title`**. The whole PDF is stored as **one** searchable chunk (plain text extracted with [pypdf](https://pypdf.readthedocs.io/)); image-only PDFs need OCR first.

If you set **`RAG_API_KEY`**, send `Authorization: Bearer …` or `X-API-Key` (same as `/v1/search`).

Example (Docker Compose default host port **8001**; change host/port if yours differs):

```bash
curl -s -X POST "http://127.0.0.1:8001/v1/ingest/pdf" \
  -F "file=@/absolute/path/to/your-faq.pdf" \
  -F "faq_id=product-faq-2025" \
  -F "title=Product FAQ" | jq .
```

With API key protection:

```bash
curl -s -X POST "http://127.0.0.1:8001/v1/ingest/pdf" \
  -H "Authorization: Bearer YOUR_RAG_API_KEY" \
  -F "file=@/absolute/path/to/your-faq.pdf" \
  -F "faq_id=product-faq-2025" | jq .
```

### Search API

`POST /v1/search`

```json
{
  "query": "Where do I download invoices?",
  "vector_candidate_k": 50,
  "rerank_top_n": 5
}
```

Response:

- `results`: reranked `{ "text", "score", "metadata" }[]`.
- `context_for_prompt`: single string (numbered blocks, optional title/URL lines) sized up to `MAX_CONTEXT_CHARS`.

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I reset my password?","vector_candidate_k":20,"rerank_top_n":3}' | jq .
```

### Answer API (LLM, plain text)

`POST /v1/answer` uses the same JSON body as `/v1/search` (at minimum `query`). It runs retrieval + rerank, then calls an **OpenAI-compatible** chat completion. The **HTTP response body is only the assistant’s text** (`Content-Type: text/plain`), not JSON.

Configure **`OPENAI_API_KEY`** (and optionally **`OPENAI_BASE_URL`**, **`OPENAI_MODEL`**, **`LLM_SYSTEM_PROMPT`**, **`MAX_LLM_CONTEXT_CHARS`**, **`LLM_TEMPERATURE`** — see [.env.example](.env.example)).

Example:

```bash
curl -s -X POST "http://127.0.0.1:8001/v1/answer" \
  -H "Content-Type: application/json" \
  -d '{"query":"Why does the standards development process take so long?"}'
```

## Reference system prompt (chat / LLM layer)

Use a system instruction that **grounds** answers in `context_for_prompt`. Example (adapt tone and product name):

> You are a support assistant for **OurProduct**. Answer the user using **only** the information in the **Context** section below. If the context does not contain enough information, say that you do not know and suggest contacting support or linking to the relevant doc URL when present. Prefer clear step-by-step instructions when the context describes a procedure. Do not invent features or policies not stated in the context.

Message layout:

1. System: text above + empty line + `Context:\n` + `context_for_prompt` from the API.
2. User: the user’s question (same string you used for `query`, unless you intentionally rewrite queries).

## Docker

Create a **project root** `.env` file (same directory as `docker-compose.yml`) with your cluster and Voyage credentials. Compose reads it for variable substitution and passes values into the container:

- **`MONGODB_URI`** — connection string for your configured MongoDB cluster (Atlas `mongodb+srv://…` or other).
- **`VOYAGE_API_KEY`** — [Voyage API key](https://docs.voyageai.com/docs/api-key-and-installation).

All other variables use the same defaults as [.env.example](.env.example); you can override them in the same `.env` if needed.

```bash
docker compose up --build
```

With Compose, the API is on **http://localhost:8001** by default (host port **`HOST_PORT`**, container still uses 8000). If that port is busy, set e.g. `HOST_PORT=8080` in your project `.env`. Ingest from the container (optional):

```bash
docker compose run --rm api python scripts/ingest_faq.py --input data/sample_faq.json
```

Image-only run without Compose:

```bash
docker build -t rag-faq-search .
docker run --rm -p 8000:8000 \
  -e MONGODB_URI="mongodb+srv://..." \
  -e VOYAGE_API_KEY="..." \
  -e MONGODB_DB_NAME=rag_faq \
  -e FAQ_COLLECTION_NAME=faq_chunks \
  -e VECTOR_INDEX_NAME=faq_vector_index \
  -e VECTOR_PATH=embedding \
  rag-faq-search
```

## Development tests

```bash
python3 -m pip install -r requirements-dev.txt
PYTHONPATH=. python3 -m pytest tests/ -v
```

## Layout

| Path | Role |
|------|------|
| [app/main.py](app/main.py) | FastAPI app: `/health`, `/v1/search`, `/v1/answer`, `/v1/ingest/pdf` |
| [app/llm_answer.py](app/llm_answer.py) | OpenAI-compatible chat completion for `/v1/answer` |
| [app/search.py](app/search.py) | Embed query → `$vectorSearch` → Voyage rerank |
| [app/prompt_context.py](app/prompt_context.py) | Builds `context_for_prompt` |
| [scripts/ingest_faq.py](scripts/ingest_faq.py) | Batch embeddings + Mongo upsert/insert |
