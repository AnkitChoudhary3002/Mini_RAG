from uuid import UUID

from backend.app.chunker import chunk_text


def test_chunk_text_empty_and_whitespace():
    assert chunk_text("", source="doc", title="Doc") == []
    assert chunk_text("   \n\t  ", source="doc", title="Doc") == []


def test_chunk_text_short_single_chunk():
    chunks = chunk_text("Hello world.\n\nSecond paragraph.", source="notes.md", title="Notes")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.position == 0
    assert c.total_chunks == 1
    assert c.source == "notes.md"
    assert c.title == "Notes"
    assert c.char_start == 0
    assert c.char_end == len("Hello world.\n\nSecond paragraph.")
    assert len(c.content_hash) == 64
    UUID(c.id)  # valid UUID format for Qdrant


def test_chunk_text_overlap_and_deterministic_ids():
    para = " ".join(f"word{i}" for i in range(120))
    text = "\n\n".join([para] * 4)
    chunks_a = chunk_text(text, source="guide.md", title="Guide", chunk_size_tokens=200, overlap_ratio=0.15)
    chunks_b = chunk_text(text, source="guide.md", title="Guide", chunk_size_tokens=200, overlap_ratio=0.15)
    chunks_c = chunk_text(text, source="other.md", title="Guide", chunk_size_tokens=200, overlap_ratio=0.15)

    assert len(chunks_a) >= 2
    assert [c.id for c in chunks_a] == [c.id for c in chunks_b]
    assert chunks_a[0].id != chunks_c[0].id
    assert all(c.total_chunks == len(chunks_a) for c in chunks_a)
    assert [c.position for c in chunks_a] == list(range(len(chunks_a)))
    # Consecutive chunks overlap in character offsets
    assert chunks_a[1].char_start < chunks_a[0].char_end
