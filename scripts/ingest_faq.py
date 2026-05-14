#!/usr/bin/env python3
"""Ingest FAQ JSON into MongoDB with Voyage embeddings (run from repo root: PYTHONPATH=. python3 scripts/ingest_faq.py --input data/faq.json)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bson import ObjectId
from pymongo import InsertOne, MongoClient, UpdateOne

# Repo root on path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import voyageai  # noqa: E402

from app.config import clear_settings_cache, get_settings  # noqa: E402


def _load_items(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "items" in raw:
        raw = raw["items"]
    if not isinstance(raw, list):
        raise SystemExit("Input must be a JSON array or an object with key 'items'")
    out: list[dict] = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise SystemExit(f"Item {i} must be an object")
        if "text" not in row:
            raise SystemExit(f"Item {i} missing 'text'")
        out.append(row)
    return out


def _embed_batch(
    client: voyageai.Client,
    texts: list[str],
    model: str,
    batch_size: int,
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        res = client.embed(texts=chunk, model=model, input_type="document")
        embeddings.extend(res.embeddings)
    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FAQ chunks into MongoDB")
    parser.add_argument("--input", type=Path, required=True, help="Path to FAQ JSON")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Embedding batch size (Voyage supports up to 128 texts per request)",
    )
    args = parser.parse_args()

    clear_settings_cache()
    settings = get_settings()
    items = _load_items(args.input)

    vo = voyageai.Client(
        api_key=settings.voyage_api_key,
        max_retries=2,
        timeout=settings.http_client_timeout_sec,
    )
    texts = [str(row["text"]) for row in items]
    vectors = _embed_batch(vo, texts, settings.voyage_embed_model, args.batch_size)

    mongo = MongoClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=int(settings.http_client_timeout_sec * 1000),
    )
    coll = mongo[settings.mongodb_db_name][settings.faq_collection_name]

    operations: list[InsertOne | UpdateOne] = []
    for row, emb in zip(items, vectors, strict=True):
        meta = row.get("metadata")
        if meta is not None and not isinstance(meta, dict):
            raise SystemExit("metadata must be an object when present")
        meta = dict(meta or {})
        doc = {"text": str(row["text"]), "metadata": meta, "embedding": emb}

        faq_id = meta.get("faq_id")
        if faq_id is not None:
            operations.append(
                UpdateOne(
                    {"metadata.faq_id": faq_id},
                    {"$set": doc},
                    upsert=True,
                )
            )
        elif row.get("_id"):
            oid = ObjectId(str(row["_id"]))
            operations.append(UpdateOne({"_id": oid}, {"$set": doc}, upsert=True))
        else:
            operations.append(InsertOne({**doc, "_id": ObjectId()}))

    if operations:
        coll.bulk_write(operations, ordered=False)
    mongo.close()
    print(f"Ingested {len(operations)} document(s) into {settings.faq_collection_name}")


if __name__ == "__main__":
    main()
