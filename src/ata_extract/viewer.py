"""Self-contained light-theme HTML audit viewer highlighting grounded facts in source text."""

from __future__ import annotations

import html
from collections import defaultdict

from .contracts import ExtractionRun, FactCategory, GroundedFact, PageInput

_CATEGORY_COLORS: dict[str, str] = {
    FactCategory.FINANCIAL_METRIC: "#dbeafe",
    FactCategory.DEAL_TRANSACTION: "#dcfce7",
    FactCategory.PE_FUND_OR_LP: "#f3e8ff",
    FactCategory.REAL_ASSET_METRIC: "#e0f2fe",
    FactCategory.REAL_ESTATE_METRIC: "#fef3c7",
    FactCategory.COUNTERPARTY_ROLE: "#fce7f3",
    FactCategory.TIMELINE_MILESTONE: "#e2e8f0",
    FactCategory.TENURE_REGULATORY: "#ffedd5",
}


def _render_highlighted_page(page_text: str, facts: list[GroundedFact]) -> str:
    """Render page text with non-overlapping highlighted spans and hover tooltips."""
    ordered = sorted(facts, key=lambda f: (f.source.char_start, -(f.source.char_end - f.source.char_start)))
    out: list[str] = []
    cursor = 0
    for fact in ordered:
        start = fact.source.char_start
        end = fact.source.char_end
        if start < cursor or end > len(page_text):
            continue
        if start > cursor:
            out.append(html.escape(page_text[cursor:start]))
        color = _CATEGORY_COLORS.get(fact.category, "#e2e8f0")
        tooltip_parts = [f"{fact.category}: {fact.metric_or_field}"]
        if fact.subject:
            tooltip_parts.append(f"subject={fact.subject}")
        if fact.party_name:
            role = str(fact.party_role) if fact.party_role else "party"
            tooltip_parts.append(f"{role}={fact.party_name}")
        if fact.value_numeric is not None:
            tooltip_parts.append(f"value={fact.value_numeric} {fact.unit or ''}".strip())
        elif fact.value_min is not None or fact.value_max is not None:
            tooltip_parts.append(f"range={fact.value_min}..{fact.value_max} {fact.unit or ''}".strip())
        if fact.period:
            tooltip_parts.append(f"period={fact.period}")
        title_attr = html.escape(" | ".join(tooltip_parts), quote=True)
        span_text = html.escape(page_text[start:end])
        out.append(
            f'<mark style="background:{color};padding:1px 3px;border-radius:3px;" title="{title_attr}">{span_text}</mark>'
        )
        cursor = end
    if cursor < len(page_text):
        out.append(html.escape(page_text[cursor:]))
    return "".join(out)


def _render_review(run: ExtractionRun) -> str:
    """List the figures that are on the page but need a person, each with every place it could be."""
    if not run.needs_review:
        return ""
    rows = "".join(
        f"<li><b>{html.escape(item.fact.source.verbatim_quote)}</b> {html.escape(item.fact.metric_or_field)}"
        f"{html.escape(', ' + item.fact.period) if item.fact.period else ''}<br>{html.escape(item.detail)} "
        f"Characters {', '.join(f'{s.char_start} to {s.char_end}' for s in item.possible_sources)}.</li>"
        for item in run.needs_review
    )
    return f"<section class='page'><h3>Needs review ({len(run.needs_review)})</h3><ul>{rows}</ul></section>"


def _render_skipped(run: ExtractionRun) -> str:
    """List the printed figures that the model never returned."""
    if not run.skipped_figures:
        return ""
    rows = "".join(
        f"<li>Page {figure.page_number}: <b>{html.escape(figure.text)}</b> in: {html.escape(' '.join(figure.surrounding_text.split()))}</li>"
        for figure in run.skipped_figures
    )
    return f"<section class='page'><h3>Printed but not extracted ({len(run.skipped_figures)})</h3><ul>{rows}</ul></section>"


def render_audit_html(run: ExtractionRun, pages: list[PageInput]) -> str:
    """Render a clean, self-contained HTML report showing every grounded fact on its source page."""
    facts_by_page: dict[int, list[GroundedFact]] = defaultdict(list)
    for fact in run.facts:
        facts_by_page[fact.source.page_number].append(fact)

    page_blocks: list[str] = []
    for page in pages:
        page_facts = facts_by_page.get(page.page_number, [])
        highlighted = _render_highlighted_page(page.text, page_facts)
        label = html.escape(page.source_label or f"Page {page.page_number}")
        page_blocks.append(
            f"<section class='page'><h3>{label} ({len(page_facts)} grounded facts)</h3>"
            f"<pre class='text'>{highlighted}</pre></section>"
        )

    doc_title = html.escape(run.document_id or "Extraction Audit")
    domains = html.escape(", ".join(str(d) for d in run.domains))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{doc_title}</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#ffffff;color:#0f172a;max-width:1080px;margin:24px auto;padding:0 20px;}"
        ".meta{color:#475569;font-size:14px;margin-bottom:20px;}"
        ".page{border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:18px;}"
        ".text{white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,monospace;font-size:13px;line-height:1.6;margin:0;}"
        "</style></head><body>"
        f"<h1>{doc_title}</h1>"
        f"<div class='meta'>Domains: {domains} | Grounded: {len(run.facts)} | Needs review: {len(run.needs_review)} | Rejected: {len(run.rejected)} | Not extracted: {len(run.skipped_figures)} | Chunk failures: {len(run.chunk_failures)}</div>"
        + _render_review(run)
        + _render_skipped(run)
        + "".join(page_blocks)
        + "</body></html>"
    )
