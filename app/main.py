from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection

from app.config import Settings, get_settings
from app.models import SearchRequest, SearchResponse
from app.search import run_faq_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    client = AsyncIOMotorClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=int(settings.http_client_timeout_sec * 1000),
    )
    app.state.mongo_client = client
    app.state.db = client[settings.mongodb_db_name]
    yield
    client.close()


app = FastAPI(title="RAG FAQ Search", version="0.1.0", lifespan=lifespan)


def get_settings_dep() -> Settings:
    return get_settings()


def verify_optional_api_key(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    if not settings.rag_api_key:
        return
    token: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if x_api_key and not token:
        token = x_api_key.strip()
    if token != settings.rag_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")


def get_faq_collection(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AsyncIOMotorCollection:
    return request.app.state.db[settings.faq_collection_name]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/search", response_model=SearchResponse)
async def search(
    body: SearchRequest,
    _: Annotated[None, Depends(verify_optional_api_key)],
    collection: Annotated[AsyncIOMotorCollection, Depends(get_faq_collection)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
):
    if len(body.query) > settings.max_query_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"query exceeds max length of {settings.max_query_length}",
        )
    vk = min(body.vector_candidate_k, settings.max_vector_candidate_k)
    rn = min(body.rerank_top_n, settings.max_rerank_top_n, vk)
    try:
        results, context = await run_faq_search(
            collection,
            settings,
            body.query,
            vector_candidate_k=vk,
            rerank_top_n=rn,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except Exception as e:
        logger.exception("search failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream search failed",
        ) from e

    return SearchResponse(results=results, context_for_prompt=context)
