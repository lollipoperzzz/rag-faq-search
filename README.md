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

Copy [.env.example](.env.example) to `.env` and set at least `MONGODB_URI` and `VOYAGE_API_KEY`.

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

## Reference system prompt (chat / LLM layer)

Use a system instruction that **grounds** answers in `context_for_prompt`. Example (adapt tone and product name):

> You are a support assistant for **OurProduct**. Answer the user using **only** the information in the **Context** section below. If the context does not contain enough information, say that you do not know and suggest contacting support or linking to the relevant doc URL when present. Prefer clear step-by-step instructions when the context describes a procedure. Do not invent features or policies not stated in the context.

Message layout:

1. System: text above + empty line + `Context:\n` + `context_for_prompt` from the API.
2. User: the user’s question (same string you used for `query`, unless you intentionally rewrite queries).

## Docker

```bash
docker build -t rag-faq-search .
docker run --env-file .env -p 8000:8000 rag-faq-search
```

## Development tests

```bash
python3 -m pip install -r requirements-dev.txt
PYTHONPATH=. python3 -m pytest tests/ -v
```

## Layout

| Path | Role |
|------|------|
| [app/main.py](app/main.py) | FastAPI app, `/health`, `/v1/search` |
| [app/search.py](app/search.py) | Embed query → `$vectorSearch` → Voyage rerank |
| [app/prompt_context.py](app/prompt_context.py) | Builds `context_for_prompt` |
| [scripts/ingest_faq.py](scripts/ingest_faq.py) | Batch embeddings + Mongo upsert/insert |
