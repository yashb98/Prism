"""Tests for the document ingestion pipeline."""

from __future__ import annotations

from src.ingestion.chunker import chunk_text


class TestChunkText:
    """Tests for the chunk_text utility."""

    def test_short_text_no_chunking(self):
        text = "A short text that fits in one chunk."
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_basic_chunking(self):
        words = ["word"] * 1000
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) >= 2

    def test_overlap(self):
        words = [f"w{i}" for i in range(100)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=30, overlap=10)

        # Check that consecutive chunks share overlap words
        assert len(chunks) >= 3
        chunk0_words = chunks[0].split()
        chunk1_words = chunks[1].split()
        # Last 10 words of chunk 0 should be first 10 words of chunk 1
        assert chunk0_words[-10:] == chunk1_words[:10]

    def test_empty_text(self):
        chunks = chunk_text("", chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == ""

    def test_single_word(self):
        chunks = chunk_text("hello", chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == "hello"

    def test_exact_chunk_size(self):
        words = ["word"] * 512
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) == 1

    def test_chunk_size_plus_one(self):
        words = ["word"] * 513
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) == 2

    def test_custom_sizes(self):
        words = ["word"] * 200
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        assert len(chunks) >= 2
        # Each chunk should have approximately chunk_size words
        first_chunk_words = len(chunks[0].split())
        assert first_chunk_words == 100
