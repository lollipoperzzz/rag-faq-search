import pytest

from app.config import clear_settings_cache, get_settings
from app.models import SearchResultItem
from app.prompt_context import build_context_for_prompt


def test_build_context_numbered_and_metadata():
    results = [
        SearchResultItem(
            text="First answer body.",
            score=0.9,
            metadata={"title": "A", "url": "https://example.com/a"},
        ),
        SearchResultItem(text="Second.", score=0.8, metadata={}),
    ]
    out = build_context_for_prompt(results, max_chars=10_000)
    assert "[1]" in out and "Title: A" in out and "URL: https://example.com/a" in out
    assert "[2]" in out and "Second." in out


def test_build_context_truncates_by_max_chars():
    long_text = "x" * 500
    results = [
        SearchResultItem(text=long_text, score=1.0, metadata={}),
        SearchResultItem(text="should not appear", score=0.5, metadata={}),
    ]
    out = build_context_for_prompt(results, max_chars=120)
    assert "should not appear" not in out
    assert long_text[:100] in out or len(out) <= 120
