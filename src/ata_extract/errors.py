"""Errors shared by the page and table routes."""

from __future__ import annotations


class ExtractionClientError(RuntimeError):
    """Raised by a StructuredModelClient on transport, rate-limit, or unrecoverable provider errors."""
