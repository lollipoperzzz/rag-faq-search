from typing import Any

from app.models import SearchResultItem


def build_context_for_prompt(
    results: list[SearchResultItem],
    max_chars: int,
) -> str:
    """Format ranked passages for LLM context injection (numbered blocks, optional source lines)."""
    parts: list[str] = []
    total = 0
    for i, item in enumerate(results, start=1):
        meta = _metadata_lines(item.metadata)
        body = item.text.strip()
        block_lines = [f"[{i}]"] + meta + [body]
        block = "\n".join(line for line in block_lines if line)
        sep = "\n\n" if parts else ""
        candidate_len = len(sep) + len(block)
        if total + candidate_len > max_chars:
            if not parts:
                return block[:max_chars]
            break
        parts.append(block)
        total += candidate_len
    return "\n\n".join(parts)


def _metadata_lines(metadata: dict[str, Any]) -> list[str]:
    if not metadata:
        return []
    title = metadata.get("title")
    url = metadata.get("url")
    source = metadata.get("source")
    faq_id = metadata.get("faq_id")
    lines: list[str] = []
    if title:
        lines.append(f"Title: {title}")
    if url:
        lines.append(f"URL: {url}")
    if source:
        lines.append(f"Source: {source}")
    if faq_id is not None:
        lines.append(f"FAQ ID: {faq_id}")
    return lines
