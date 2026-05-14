from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.config import clear_settings_cache
from app.main import app
from app.models import SearchResultItem


class _FakeMotorClient:
    def __init__(self, *a, **k):
        pass

    def close(self):
        pass

    def __getitem__(self, _name):
        return _FakeDB()


class _FakeDB:
    def __getitem__(self, _name):
        return _FakeColl()


class _FakeColl:
    async def update_one(self, *args, **kwargs):
        return None


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
    monkeypatch.setenv("VOYAGE_API_KEY", "dummy-key-for-tests")
    clear_settings_cache()
    yield
    clear_settings_cache()


def test_health(monkeypatch):
    monkeypatch.setattr("app.main.AsyncIOMotorClient", _FakeMotorClient)
    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_search_endpoint(monkeypatch):
    monkeypatch.setattr("app.main.AsyncIOMotorClient", _FakeMotorClient)

    async def fake_run(coll, settings, query, vector_candidate_k, rerank_top_n):
        return (
            [SearchResultItem(text="snippet", score=0.42, metadata={"title": "FAQ"})],
            "[1]\nTitle: FAQ\nsnippet",
        )

    monkeypatch.setattr("app.main.run_faq_search", fake_run)

    with TestClient(app) as client:
        r = client.post(
            "/v1/search",
            json={"query": "How to install?", "vector_candidate_k": 20, "rerank_top_n": 3},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["text"] == "snippet"
    assert "snippet" in body["context_for_prompt"]


def test_search_requires_auth_when_configured(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "secret")
    clear_settings_cache()
    monkeypatch.setattr("app.main.AsyncIOMotorClient", _FakeMotorClient)

    async def fake_run(*a, **k):
        return [], ""

    monkeypatch.setattr("app.main.run_faq_search", fake_run)

    with TestClient(app) as client:
        r = client.post("/v1/search", json={"query": "x"})
    assert r.status_code == 401

    with TestClient(app) as client:
        r = client.post(
            "/v1/search",
            json={"query": "x"},
            headers={"Authorization": "Bearer secret"},
        )
    assert r.status_code == 200

    monkeypatch.delenv("RAG_API_KEY", raising=False)
    clear_settings_cache()


def test_answer_plain_text(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    clear_settings_cache()
    monkeypatch.setattr("app.main.AsyncIOMotorClient", _FakeMotorClient)

    async def fake_search(*a, context_max_chars=None, **k):
        return [], "Context snippet about ISO."

    async def fake_answer(settings, query, context):
        return f"Plain answer for: {query}"

    monkeypatch.setattr("app.main.run_faq_search", fake_search)
    monkeypatch.setattr("app.main.generate_answer", fake_answer)

    with TestClient(app) as client:
        r = client.post(
            "/v1/answer",
            json={"query": "Why so long?"},
        )
    assert r.status_code == 200
    assert r.headers.get("content-type", "").startswith("text/plain")
    assert r.text == "Plain answer for: Why so long?"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clear_settings_cache()


def test_ingest_pdf(monkeypatch):
    monkeypatch.setattr("app.main.AsyncIOMotorClient", _FakeMotorClient)
    monkeypatch.setattr("app.main.extract_text_from_pdf", lambda _data: "Extracted FAQ body.")
    monkeypatch.setattr("app.main.embed_document_vector", AsyncMock(return_value=[0.0] * 512))

    with TestClient(app) as client:
        r = client.post(
            "/v1/ingest/pdf",
            files={"file": ("my-faq.pdf", b"%PDF-1.4 fake", "application/pdf")},
            data={"faq_id": "doc-001", "title": "My FAQ"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["faq_id"] == "doc-001"
    assert body["text_chars"] == len("Extracted FAQ body.")
