"""Page- and table-header-preserving text chunker with exact character offsets."""

from __future__ import annotations

import re
from bisect import bisect_right

from pydantic import BaseModel, ConfigDict, Field

_BOUNDARY_RE = re.compile(r"(?:\n\s*\n|\n|(?<=[.!?])\s+)")


class TextChunk(BaseModel):
    """One bounded passage from a page, with its exact offsets and preserved header/tail context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    text: str = Field(min_length=1)
    page_head_context: str | None = None
    previous_tail_context: str | None = None


def chunk_page_text(
    page_text: str,
    *,
    page_number: int,
    max_char_buffer: int = 1_200,
    page_head_chars: int = 400,
    previous_tail_chars: int = 300,
) -> list[TextChunk]:
    """Split a page into sentence/row-respecting chunks while preserving page headers and neighbor tails.

    Carrying the page head (slide title, unit banner like '($ in millions)', table column headers)
    and the previous chunk's tail prevents mid-table chunks from losing their column headers or subject.
    Every returned chunk preserves exact [char_start:char_end] offsets into `page_text`.
    """
    if max_char_buffer < 100:
        raise ValueError("max_char_buffer must be at least 100")
    if not page_text or not page_text.strip():
        return []

    total_len = len(page_text)
    if total_len <= max_char_buffer:
        return [
            TextChunk(
                page_number=page_number,
                chunk_index=0,
                char_start=0,
                char_end=total_len,
                text=page_text,
                page_head_context=None,
                previous_tail_context=None,
            )
        ]

    # Pre-compute natural split points (paragraph breaks, line breaks, sentence endings)
    split_points = [0]
    for match in _BOUNDARY_RE.finditer(page_text):
        pos = match.end()
        if pos > split_points[-1] and pos < total_len:
            split_points.append(pos)
    split_points.append(total_len)

    page_head = page_text[:page_head_chars].strip() if page_head_chars > 0 else None
    chunks: list[TextChunk] = []
    start = 0
    chunk_index = 0

    while start < total_len:
        target_end = min(start + max_char_buffer, total_len)
        if target_end == total_len:
            end = total_len
        else:
            # Pick the rightmost natural boundary within [start + 1, target_end] in O(log n)
            idx = bisect_right(split_points, target_end) - 1
            best_boundary = split_points[idx] if idx >= 0 and split_points[idx] > start else -1
            if best_boundary > start and (best_boundary - start) >= max_char_buffer // 3:
                end = best_boundary
            else:
                # Fall back to last whitespace before target_end; hard-split only if a single token exceeds max_char_buffer
                ws = page_text.rfind(" ", start + 1, target_end)
                end = ws + 1 if ws > start else target_end

        chunk_slice = page_text[start:end]
        if chunk_slice.strip():
            prev_tail: str | None = None
            if start > 0 and previous_tail_chars > 0:
                tail_start = max(0, start - previous_tail_chars)
                prev_tail = page_text[tail_start:start].strip() or None
            head_ctx = page_head if start > 0 else None
            chunks.append(
                TextChunk(
                    page_number=page_number,
                    chunk_index=chunk_index,
                    char_start=start,
                    char_end=end,
                    text=chunk_slice,
                    page_head_context=head_ctx,
                    previous_tail_context=prev_tail,
                )
            )
            chunk_index += 1

        if end <= start:
            break
        start = end

    return chunks
