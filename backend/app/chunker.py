from __future__ import annotations

import hashlib
import uuid

from backend.app.models import ChunkRecord

# shortcut: 4 chars/token approximation avoids tokenizer dependency; swap for tiktoken if exact budgets matter.
_CHARS_PER_TOKEN = 4
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _find_split_end(text: str, start: int, target_end: int) -> int:
    if target_end >= len(text):
        return len(text)
    search_from = start + int((target_end - start) * 0.6)
    for sep in ("\n\n", ". ", ".\n", "\n", " "):
        idx = text.rfind(sep, search_from, target_end)
        if idx != -1:
            return idx + len(sep)
    return target_end


def chunk_text(
    text: str,
    source: str,
    title: str,
    chunk_size_tokens: int = 900,
    overlap_ratio: float = 0.12,
) -> list[ChunkRecord]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    target_chars = max(100, chunk_size_tokens * _CHARS_PER_TOKEN)
    overlap_chars = min(int(target_chars * overlap_ratio), target_chars // 2)
    step = max(1, target_chars - overlap_chars)

    raw_slices: list[tuple[int, int, str]] = []
    start = 0
    length = len(normalized)

    while start < length:
        target_end = min(start + target_chars, length)
        end = _find_split_end(normalized, start, target_end)
        snippet = normalized[start:end].strip()
        if snippet:
            raw_slices.append((start, end, snippet))
        if end >= length:
            break
        next_start = max(start + 1, end - overlap_chars)
        if next_start <= start:
            next_start = start + step
        start = next_start

    total = len(raw_slices)
    records: list[ChunkRecord] = []
    for pos, (char_start, char_end, snippet) in enumerate(raw_slices):
        content_hash = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
        point_id = str(uuid.uuid5(_NAMESPACE, f"{source}|{title}|{pos}|{content_hash}"))
        records.append(
            ChunkRecord(
                id=point_id,
                text=snippet,
                source=source,
                title=title,
                position=pos,
                total_chunks=total,
                char_start=char_start,
                char_end=char_end,
                content_hash=content_hash,
            )
        )
    return records
