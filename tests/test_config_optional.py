from app.config import Settings, clear_settings_cache, get_settings


def test_openai_base_url_empty_string_becomes_none(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
    monkeypatch.setenv("VOYAGE_API_KEY", "x")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    clear_settings_cache()
    s = Settings()
    assert s.openai_base_url is None
    clear_settings_cache()
