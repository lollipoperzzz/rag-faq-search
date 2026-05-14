from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import PlainTextResponse
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection

from app.config import Settings, get_settings
from app.ingest_service import embed_document_vector, upsert_faq_document
from app.llm_answer import generate_answer
from app.models import IngestPdfResponse, SearchRequest, SearchResponse
from app.pdf_ingest import extract_text_from_pdf, slug_faq_id_from_filename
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


@app.post(
    "/v1/answer",
    response_class=PlainTextResponse,
    response_model=None,
    summary="RAG answer (plain text)",
)
async def answer(
    body: SearchRequest,
    _: Annotated[None, Depends(verify_optional_api_key)],
    collection: Annotated[AsyncIOMotorCollection, Depends(get_faq_collection)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
):
    """Run vector search + rerank, then call an OpenAI-compatible chat model. Response body is only the model text."""
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured",
        )
    if len(body.query) > settings.max_query_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"query exceeds max length of {settings.max_query_length}",
        )
    vk = min(body.vector_candidate_k, settings.max_vector_candidate_k)
    rn = min(body.rerank_top_n, settings.max_rerank_top_n, vk)
    try:
        _results, context = await run_faq_search(
            collection,
            settings,
            body.query,
            vector_candidate_k=vk,
            rerank_top_n=rn,
            context_max_chars=settings.max_llm_context_chars,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except Exception:
        logger.exception("search failed during /v1/answer")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream search failed",
        ) from None

    try:
        text = await generate_answer(settings, body.query, context)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        ) from e
    except Exception:
        logger.exception("llm answer failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM request failed",
        ) from None

    return text


@app.post("/v1/ingest/pdf", response_model=IngestPdfResponse)
async def ingest_pdf(
    _: Annotated[None, Depends(verify_optional_api_key)],
    collection: Annotated[AsyncIOMotorCollection, Depends(get_faq_collection)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File(description="FAQ PDF file")],
    faq_id: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
):
    if not file.filename or not str(file.filename).lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must have a .pdf extension",
        )
    data = await file.read()
    if len(data) > settings.max_pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PDF exceeds max size of {settings.max_pdf_bytes} bytes",
        )
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")

    try:
        text = extract_text_from_pdf(data)
    except Exception as e:
        logger.exception("pdf parse failed")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read PDF",
        ) from e

    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No extractable text in PDF",
        )

    fid = (faq_id or "").strip() or slug_faq_id_from_filename(file.filename)
    meta_title = (title or "").strip() or file.filename

    metadata: dict[str, Any] = {
        "faq_id": fid,
        "title": meta_title,
        "source": "pdf-upload",
        "filename": file.filename,
    }

    try:
        emb = await embed_document_vector(settings, text)
        await upsert_faq_document(
            collection,
            text=text,
            embedding=emb,
            metadata=metadata,
        )
    except Exception as e:
        logger.exception("pdf ingest failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding or database write failed",
        ) from e

    return IngestPdfResponse(
        faq_id=fid,
        title=meta_title,
        filename=file.filename,
        text_chars=len(text),
    )
