"""Errors shared by the page and table routes."""

from __future__ import annotations


class ExtractionClientError(RuntimeError):
    """Raised by a StructuredModelClient on transport, rate-limit, or unrecoverable provider errors."""


class HtmlReaderError(RuntimeError):
    """Raised by `read_html_tables` when Node or Tablextract is missing, has the wrong version, fails or takes too long."""
