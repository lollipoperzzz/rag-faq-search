"""Extract text from PDF bytes for FAQ ingestion."""

from __future__ import annotations

import re
from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            parts.append(t)
    return "\n\n".join(parts).strip()


def slug_faq_id_from_filename(filename: str | None) -> str:
    base = (filename or "upload").rsplit(".", 1)[0].strip() or "upload"
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("_")[:120]
    return f"pdf:{slug or 'untitled'}"
