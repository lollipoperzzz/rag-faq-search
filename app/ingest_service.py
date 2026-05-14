from __future__ import annotations

import asyncio
from typing import Any

import voyageai
from motor.motor_asyncio import AsyncIOMotorCollection

from app.config import Settings


async def embed_document_vector(settings: Settings, text: str) -> list[float]:
    client = voyageai.Client(
        api_key=settings.voyage_api_key,
        max_retries=2,
        timeout=settings.http_client_timeout_sec,
    )

    def _run() -> list[float]:
        out = client.embed(
            texts=[text],
            model=settings.voyage_embed_model,
            input_type="document",
        )
        return out.embeddings[0]

    return await asyncio.to_thread(_run)


async def upsert_faq_document(
    collection: AsyncIOMotorCollection,
    *,
    text: str,
    embedding: list[float],
    metadata: dict[str, Any],
) -> None:
    faq_id = metadata.get("faq_id")
    doc = {"text": text, "metadata": metadata, "embedding": embedding}
    if faq_id is not None:
        await collection.update_one(
            {"metadata.faq_id": faq_id},
            {"$set": doc},
            upsert=True,
        )
    else:
        from bson import ObjectId

        await collection.insert_one({**doc, "_id": ObjectId()})
