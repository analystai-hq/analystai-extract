"""Tests for page- and table-header-preserving chunking."""

from __future__ import annotations

import pytest

from ata_extract import chunk_page_text


def test_short_page_stays_single_chunk_with_exact_offsets() -> None:
    text = "Revenue was $412.5M in FY2025. Adjusted EBITDA was $98.4M."
    chunks = chunk_page_text(text, page_number=1, max_char_buffer=500)
    assert len(chunks) == 1
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(text)
    assert chunks[0].text == text
    assert chunks[0].page_head_context is None
    assert chunks[0].previous_tail_context is None


def test_long_page_preserves_page_header_and_exact_slices() -> None:
    header = "TABLE 1: INDUSTRIAL PARKS (USD/sqm/month, Q2 2026)\n"
    rows = "".join(f"Park {i:02d}: occupancy 92%, rent USD 5.{i}/sqm/month, area 120 ha.\n" for i in range(1, 25))
    page_text = header + rows

    chunks = chunk_page_text(
        page_text,
        page_number=3,
        max_char_buffer=400,
        page_head_chars=len(header),
        previous_tail_chars=80,
    )
    assert len(chunks) >= 3
    for chunk in chunks:
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text
    assert chunks[0].page_head_context is None
    for later_chunk in chunks[1:]:
        assert later_chunk.page_head_context == header.strip()
        assert later_chunk.previous_tail_context is not None
        assert len(later_chunk.previous_tail_context) > 0


def test_chunk_buffer_minimum_guard() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        chunk_page_text("Some text", page_number=1, max_char_buffer=50)
