"""OpenAI-compatible chat completion for grounded FAQ answers."""

from __future__ import annotations

import logging

from openai import AsyncOpenAI

from app.config import Settings

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are a concise support assistant. Answer using ONLY the information in the "
    "Context section of the user message. If the context does not contain enough "
    "information to answer the question, say clearly that the provided documents do "
    "not cover this topic. Do not invent facts, organizations, or standards. Prefer "
    "short, readable prose; use bullet steps when the context describes a procedure."
)


async def generate_answer(settings: Settings, query: str, context_for_prompt: str) -> str:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set")

    ctx = (context_for_prompt or "").strip()
    if not ctx:
        ctx = "(No matching passages were retrieved from the knowledge base.)"

    system = (settings.llm_system_prompt or _DEFAULT_SYSTEM).strip()

    kwargs: dict = {
        "api_key": settings.openai_api_key,
        "timeout": settings.http_client_timeout_sec,
    }
    if settings.openai_base_url:
        u = settings.openai_base_url.strip().rstrip("/")
        if not u.startswith(("http://", "https://")):
            raise ValueError(
                "OPENAI_BASE_URL must be a full URL starting with http:// or https:// "
                "(leave unset to use the default OpenAI API host)"
            )
        kwargs["base_url"] = u

    client = AsyncOpenAI(**kwargs)
    user_content = (
        "Use only the following context to answer the question.\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question:\n{query.strip()}"
    )

    resp = await client.chat.completions.create(
        model=settings.openai_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )
    choice = resp.choices[0].message
    text = (choice.content or "").strip()
    if not text:
        logger.warning("LLM returned empty content")
    return text
