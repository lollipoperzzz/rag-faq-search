from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    vector_candidate_k: int = Field(50, ge=1, le=200)
    rerank_top_n: int = Field(5, ge=1, le=20)


class SearchResultItem(BaseModel):
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResultItem]
    context_for_prompt: str


class IngestPdfResponse(BaseModel):
    faq_id: str
    title: str | None = None
    filename: str | None = None
    text_chars: int
    upserted: bool = True
