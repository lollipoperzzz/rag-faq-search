import pytest

from app.config import clear_settings_cache, get_settings
from app.models import SearchResultItem
from app.search import run_faq_search


class _FakeCursor:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    async def to_list(self, length=None):
        return list(self._rows)


class _FakeCollection:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def aggregate(self, pipeline):
        return _FakeCursor(self._rows)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
    monkeypatch.setenv("VOYAGE_API_KEY", "dummy-key-for-tests")
    clear_settings_cache()
    yield
    clear_settings_cache()


@pytest.mark.asyncio
async def test_run_faq_search_applies_rerank_order(monkeypatch):
    settings = get_settings()
    candidates = [
        {"_id": 1, "text": "low rank", "metadata": {"faq_id": "1"}},
        {"_id": 2, "text": "high rank", "metadata": {"faq_id": "2"}},
    ]
    coll = _FakeCollection(candidates)

    async def fake_embed(*a, **k):
        return [0.1] * 512

    async def fake_rerank(*a, **k):
        return [(1, 0.99), (0, 0.1)]

    monkeypatch.setattr("app.search.embed_query_vector", fake_embed)
    monkeypatch.setattr("app.search.voyage_rerank", fake_rerank)

    results, ctx = await run_faq_search(
        coll, settings, "how do I reset?", vector_candidate_k=10, rerank_top_n=2
    )
    assert len(results) == 2
    assert results[0].text == "high rank"
    assert results[0].score == pytest.approx(0.99)
    assert "[1]" in ctx and "high rank" in ctx


@pytest.mark.asyncio
async def test_run_faq_search_empty_candidates(monkeypatch):
    settings = get_settings()
    coll = _FakeCollection([])

    async def fake_embed(*a, **k):
        return [0.0] * 512

    monkeypatch.setattr("app.search.embed_query_vector", fake_embed)

    results, ctx = await run_faq_search(coll, settings, "q", vector_candidate_k=5, rerank_top_n=3)
    assert results == [] and ctx == ""
