from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mongodb_uri: str = Field(..., alias="MONGODB_URI")
    mongodb_db_name: str = Field("rag_faq", alias="MONGODB_DB_NAME")
    faq_collection_name: str = Field("faq_chunks", alias="FAQ_COLLECTION_NAME")
    vector_index_name: str = Field("faq_vector_index", alias="VECTOR_INDEX_NAME")
    vector_path: str = Field("embedding", alias="VECTOR_PATH")

    voyage_api_key: str = Field(..., alias="VOYAGE_API_KEY")
    voyage_embed_model: str = Field("voyage-3-lite", alias="VOYAGE_EMBED_MODEL")
    voyage_rerank_model: str = Field("rerank-2.5-lite", alias="VOYAGE_RERANK_MODEL")

    rag_api_key: str | None = Field(None, alias="RAG_API_KEY")

    http_client_timeout_sec: float = Field(30.0, alias="HTTP_CLIENT_TIMEOUT_SEC")
    max_query_length: int = Field(4000, alias="MAX_QUERY_LENGTH")
    max_vector_candidate_k: int = Field(200, alias="MAX_VECTOR_CANDIDATE_K")
    max_rerank_top_n: int = Field(20, alias="MAX_RERANK_TOP_N")
    max_context_chars: int = Field(12000, alias="MAX_CONTEXT_CHARS")
    max_pdf_bytes: int = Field(25_000_000, alias="MAX_PDF_BYTES")

    # OpenAI-compatible chat API (https://platform.openai.com/docs/api-reference/chat)
    openai_api_key: str | None = Field(None, alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(None, alias="OPENAI_BASE_URL")
    openai_model: str = Field("gpt-4o-mini", alias="OPENAI_MODEL")
    llm_system_prompt: str | None = Field(None, alias="LLM_SYSTEM_PROMPT")
    max_llm_context_chars: int = Field(48_000, alias="MAX_LLM_CONTEXT_CHARS")
    llm_temperature: float = Field(0.2, alias="LLM_TEMPERATURE")

    @field_validator("openai_base_url", "openai_api_key", "rag_api_key", "llm_system_prompt", mode="before")
    @classmethod
    def strip_empty_optional_str(cls, v: object) -> object:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v.strip() if isinstance(v, str) else v


@lru_cache
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
