from __future__ import annotations

import asyncio
import logging
from typing import Any

import voyageai
from motor.motor_asyncio import AsyncIOMotorCollection

from app.config import Settings
from app.models import SearchResultItem
from app.prompt_context import build_context_for_prompt

logger = logging.getLogger(__name__)


def _num_candidates(limit: int) -> int:
    return min(10_000, max(limit, limit * 20))


async def embed_query_vector(settings: Settings, query: str) -> list[float]:
    client = voyageai.Client(
        api_key=settings.voyage_api_key,
        max_retries=2,
        timeout=settings.http_client_timeout_sec,
    )

    def _run() -> list[float]:
        out = client.embed(
            texts=[query],
            model=settings.voyage_embed_model,
            input_type="query",
        )
        return out.embeddings[0]

    return await asyncio.to_thread(_run)


async def vector_search_candidates(
    collection: AsyncIOMotorCollection,
    settings: Settings,
    query_vector: list[float],
    limit: int,
) -> list[dict[str, Any]]:
    pipeline: list[dict[str, Any]] = [
        {
            "$vectorSearch": {
                "index": settings.vector_index_name,
                "path": settings.vector_path,
                "queryVector": query_vector,
                "numCandidates": _num_candidates(limit),
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 1,
                "text": 1,
                "metadata": 1,
                "vector_score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    cursor = collection.aggregate(pipeline)
    return await cursor.to_list(length=limit)


async def voyage_rerank(
    settings: Settings,
    query: str,
    documents: list[str],
    top_k: int,
) -> list[tuple[int, float]]:
    client = voyageai.Client(
        api_key=settings.voyage_api_key,
        max_retries=2,
        timeout=settings.http_client_timeout_sec,
    )

    def _run():
        return client.rerank(
            query=query,
            documents=documents,
            model=settings.voyage_rerank_model,
            top_k=top_k,
        )

    rr = await asyncio.to_thread(_run)
    return [(r.index, r.relevance_score) for r in rr.results]


async def run_faq_search(
    collection: AsyncIOMotorCollection,
    settings: Settings,
    query: str,
    vector_candidate_k: int,
    rerank_top_n: int,
    *,
    context_max_chars: int | None = None,
) -> tuple[list[SearchResultItem], str]:
    if len(query) > settings.max_query_length:
        raise ValueError("query exceeds max length")

    capped_k = min(vector_candidate_k, settings.max_vector_candidate_k)
    capped_n = min(rerank_top_n, settings.max_rerank_top_n, capped_k)

    qvec = await embed_query_vector(settings, query)
    candidates = await vector_search_candidates(collection, settings, qvec, capped_k)
    if not candidates:
        return [], ""

    texts: list[str] = []
    for c in candidates:
        t = c.get("text") or ""
        texts.append(t if isinstance(t, str) else str(t))

    order_scores = await voyage_rerank(settings, query, texts, top_k=capped_n)

    results: list[SearchResultItem] = []
    for idx, score in order_scores:
        if idx < 0 or idx >= len(candidates):
            logger.warning("rerank index out of range: %s", idx)
            continue
        doc = candidates[idx]
        raw_text = doc.get("text") or ""
        meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
        results.append(
            SearchResultItem(
                text=raw_text if isinstance(raw_text, str) else str(raw_text),
                score=float(score),
                metadata=dict(meta),
            )
        )

    cap = context_max_chars if context_max_chars is not None else settings.max_context_chars
    context = build_context_for_prompt(results, cap)
    return results, context
