"""Interactive Hugging Face Space demo for `analystai-extract`.

Lets users try BOTH Narrative Prose (`extract_pages`) AND Deterministic 2D Table Mode
(`extract_tables`) with strict BYOK Anthropic / Gemini / OpenRouter keys and inspect
both the isolated highlighted audit view / table results and typed JSON facts.
"""

from __future__ import annotations

import asyncio
import html
import json

import gradio as gr

from analystai_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    PageInput,
    TableInput,
    TableSemanticSpec,
    apply_table_spec_detailed,
    extract_pages,
    extract_tables,
    get_domain_packs,
    render_audit_html,
)

MAX_INPUT_CHARS = 15_000
MIN_INPUT_CHARS = 20

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "Anthropic": "claude-haiku-5-5",
    "Gemini": "gemini-3.1-flash-lite",
    "OpenRouter": "deepseek/deepseek-v4.1-flash",
}

SAMPLES = {
    "M&A Press Release": (
        "SINGAPORE, 22 July 2026: Meridian Infrastructure Trust agreed to acquire an 80% stake "
        "in SunGrid Battery Storage from Helix Energy Holdings for an enterprise value of SGD 950 million "
        "(13.2x LTM EBITDA). Northstar Advisory acted as financial advisor to the seller. Closing is expected in Q1 2027."
    ),
    "Private Equity / LP Report": (
        "Scandia Pension Fund manages total AUM of EUR 112.0 billion as of 31 December 2025. "
        "In Q2 2026, Scandia committed EUR 200 million to Kestrel Energy Transition Fund III "
        "(hard cap EUR 4.0 billion), managed by Kestrel Partners. Fund II (2020 vintage) delivered a 16.4% Net IRR and 1.62x TVPI."
    ),
    "Real Estate & Data Center": (
        "Batam AI Campus Phase 2 delivers 72 MW of critical IT load with a design PUE of 1.24. "
        "Wholesale colocation rent averages USD 152/kW/month under a 12-year lease with HyperCloud Corp. "
        "Total development capex is estimated at USD 610 million."
    ),
}

TABLE_SAMPLES: dict[str, dict[str, str]] = {
    "SEC 10-K Income Statement (USD millions)": {
        "title": "Consolidated Statements of Operations",
        "unit_banner": "USD in millions, except per share data",
        "grid": (
            "Line Item | FY2025 | FY2024\n"
            "Total Revenue | $1,452.4 | $1,146.2\n"
            "Gross Profit | $618.0 | $470.5\n"
            "Operating Loss | ($14.2) | ($28.5)\n"
            "Operating Margin | 15.4% | 12.1%\n"
            "Net Income | $184.6 | $139.0\n"
            "Diluted EPS (per share) | $2.45 | $1.92"
        ),
    },
    "Data Center Portfolio Schedule": {
        "title": "Asia-Pacific Data Center Portfolio",
        "unit_banner": "IT load in MW; colocation rent in USD/kW/month",
        "grid": (
            "Facility | Market | Critical IT Load | Occupancy | Asking Rent\n"
            "Batam AI Campus Ph 1 | Indonesia | 36 MW | 94.5% | $148\n"
            "Batam AI Campus Ph 2 | Indonesia | 72 MW | 88.0% | $152\n"
            "Johor Cloud Hub | Malaysia | 64 MW | 96.2% | $145\n"
            "Osaka Edge Center | Japan | 28 MW | 91.0% | $168"
        ),
    },
}


# Column mappings saved from a local qwen3:14b run on the samples above, so visitors see a result without a key.
# The rows are still copied live by the library on every load.
SAVED_TABLE_SPECS: dict[str, dict] = {
    "SEC 10-K Income Statement (USD millions)": {
        "row_is_metric": True,
        "table_subject": "Consolidated Statements of Operations",
        "subject_column_index": 0,
        "scale_note": "USD in millions, except per share data",
        "columns": [
            {"column_index": 0, "category": "financial_metric", "metric_or_field": "from_row_label"},
            {"column_index": 1, "category": "financial_metric", "metric_or_field": "revenue", "unit": "million", "currency": "USD", "period": "FY2025", "qualifier": "actual"},
            {"column_index": 2, "category": "financial_metric", "metric_or_field": "revenue", "unit": "million", "currency": "USD", "period": "FY2024", "qualifier": "actual"},
        ],
    },
    "Data Center Portfolio Schedule": {
        "row_is_metric": False,
        "table_subject": "Asia-Pacific Data Center Portfolio",
        "subject_column_index": 0,
        "geography_column_index": 1,
        "scale_note": "IT load in MW; colocation rent in USD/kW/month",
        "columns": [
            {"column_index": 0, "category": "real_estate_metric", "metric_or_field": "from_row_label", "is_numeric": False},
            {"column_index": 1, "category": "real_estate_metric", "metric_or_field": "geography", "is_numeric": False},
            {"column_index": 2, "category": "real_estate_metric", "metric_or_field": "it_load_mw", "unit": "MW"},
            {"column_index": 3, "category": "real_estate_metric", "metric_or_field": "occupancy_rate", "unit": "%"},
            {"column_index": 4, "category": "real_estate_metric", "metric_or_field": "colocation_rent_kw", "unit": "USD/kW/month", "currency": "USD", "qualifier": "asking"},
        ],
    },
}


def default_model_for_provider(provider: str) -> str:
    return PROVIDER_DEFAULT_MODELS.get(provider, "claude-haiku-5-5")


def on_provider_change(provider: str) -> tuple[str, str]:
    """Reset the default model ID and clear any previously entered API key when switching providers."""
    return default_model_for_provider(provider), ""


def build_client_for_provider(
    provider: str, model_id: str, api_key: str
) -> AnthropicStructuredClient | GeminiStructuredClient | OpenAICompatibleStructuredClient:
    """Construct a provider-scoped client using ONLY the caller-supplied BYOK key."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError(f"Enter your {provider} API key (BYOK) to run live extraction.")
    resolved_model = (model_id or "").strip() or default_model_for_provider(provider)
    if provider == "Anthropic":
        return AnthropicStructuredClient(api_key=key, model_id=resolved_model)
    if provider == "Gemini":
        return GeminiStructuredClient(api_key=key, model_id=resolved_model)
    if provider == "OpenRouter":
        return OpenAICompatibleStructuredClient(
            api_key=key,
            model_id=resolved_model,
            base_url="https://openrouter.ai/api/v1/chat/completions",
            disable_reasoning=resolved_model.lower().startswith(("deepseek/", "qwen/")),
        )
    raise ValueError(f"Unsupported provider: {provider!r}")


def _wrap_isolated_iframe(audit_html: str) -> str:
    """Isolate viewer.py CSS inside an iframe so global body rules cannot alter Gradio's layout."""
    escaped = html.escape(audit_html, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        'style="width:100%;min-height:420px;border:1px solid #cbd5e1;border-radius:8px;background:#ffffff;" '
        'sandbox=""></iframe>'
    )


def _parse_pipe_table(grid_text: str) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    lines = [ln.strip() for ln in (grid_text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("Enter a header row and at least one data row separated by '|'.")
    sep = "|" if "|" in lines[0] else "\t"
    headers = tuple(cell.strip() for cell in lines[0].split(sep))
    if len(headers) < 2:
        raise ValueError("Table must have at least 2 columns separated by '|' or tab.")
    rows: list[tuple[str, ...]] = []
    for ln in lines[1:]:
        # Skip markdown divider rows like '---|---|---'
        if set(ln.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        cells = tuple(cell.strip() for cell in ln.split(sep))
        rows.append(cells)
    if not rows:
        raise ValueError("Table must have at least one non-empty data row.")
    return headers, tuple(rows)


def _render_table_results_html(run_facts: tuple, rejected_cells: tuple, rows_processed: int, *, saved: bool = False) -> str:
    rows_html = []
    for f in run_facts:
        val_disp = (
            f"{f.value_min}..{f.value_max}"
            if f.value_min is not None and f.value_max is not None
            else (str(f.value_numeric) if f.value_numeric is not None else (f.value_text or ""))
        )
        rows_html.append(
            "<tr>"
            f"<td>({f.cell.row_index}, {f.cell.col_index})</td>"
            f"<td>{html.escape(f.cell.row_label)}</td>"
            f"<td>{html.escape(f.cell.column_header)}</td>"
            f"<td><code>{html.escape(f.metric_or_field)}</code></td>"
            f"<td><strong>{html.escape(val_disp)}</strong></td>"
            f"<td>{html.escape(f.unit or '')}</td>"
            f"<td>{html.escape(f.currency or '')}</td>"
            f"<td>{html.escape(f.period or '')}</td>"
            "</tr>"
        )
    source = "Saved example, no key used: column mapping from an earlier qwen3:14b run" if saved else "1 LLM schema call"
    table_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:16px;color:#0f172a;}"
        ".badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:13px;font-weight:700;background:#ecfdf5;color:#059669;margin-bottom:12px;}"
        "table{width:100%;border-collapse:collapse;font-size:14px;}"
        "th{background:#0f172a;color:#fff;text-align:left;padding:8px 10px;}"
        "td{padding:8px 10px;border-bottom:1px solid #e2e8f0;}"
        "tr:nth-child(even){background:#f8fafc;}"
        "</style></head><body>"
        f"<div class='badge'>{source} &rarr; {rows_processed} rows copied in Python · {len(run_facts)} grounded cells · {len(rejected_cells)} rejected</div>"
        "<table><thead><tr>"
        "<th>Cell (r,c)</th><th>Row Label</th><th>Column</th><th>Metric</th><th>Value</th><th>Unit</th><th>Currency</th><th>Period</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )
    return _wrap_isolated_iframe(table_doc)


def run_demo(text: str, provider: str, model_id: str, api_key: str, selected_domains: list[str]) -> tuple[str, str]:
    cleaned_text = (text or "").strip()
    if len(cleaned_text) < MIN_INPUT_CHARS:
        return (
            f"<p style='color:#b91c1c;font-weight:600;'>Enter at least {MIN_INPUT_CHARS} characters of financial or deal text to extract.</p>",
            "{}",
        )
    if len(cleaned_text) > MAX_INPUT_CHARS:
        return (
            f"<p style='color:#b91c1c;font-weight:600;'>Input is too long ({len(cleaned_text):,} chars). Keep demo input under {MAX_INPUT_CHARS:,} characters.</p>",
            "{}",
        )

    try:
        client = build_client_for_provider(provider, model_id, api_key)
    except ValueError as exc:
        return f"<p style='color:#b91c1c;font-weight:600;'>{html.escape(str(exc))}</p>", "{}"

    domains = [
        ExtractionDomain(d)
        for d in (
            selected_domains
            or ["finance", "private_equity", "institutional_lp", "ma", "real_assets", "real_estate"]
        )
    ]
    page = PageInput(page_number=1, source_label="Input Passage", text=cleaned_text)
    run = asyncio.run(
        extract_pages(
            [page],
            client=client,
            packs=get_domain_packs(domains),
            document_id="hf-demo",
            min_page_chars=MIN_INPUT_CHARS,
        )
    )
    summary = {
        "grounded_facts": len(run.facts),
        "needs_review": [i.model_dump(mode="json") for i in run.needs_review],
        "rejected": len(run.rejected),
        "skipped_figures": [f.model_dump(mode="json") for f in run.skipped_figures],
        "chunk_failures": len(run.chunk_failures),
        "errors": [{"error_type": f.error_type, "message": f.message} for f in run.chunk_failures],
        "facts": [f.model_dump(mode="json") for f in run.facts],
    }

    if run.chunk_failures and not run.facts:
        err_items = "".join(
            f"<li><code>{html.escape(f.error_type)}</code>: {html.escape(f.message)}</li>"
            for f in run.chunk_failures
        )
        banner = (
            "<div style='padding:12px 16px;border:1px solid #fecaca;background:#fef2f2;color:#991b1b;border-radius:8px;'>"
            "<strong>Extraction failed (check your API key, provider, and model ID):</strong>"
            f"<ul style='margin:6px 0 0 18px;'>{err_items}</ul></div>"
        )
        return banner, json.dumps(summary, indent=2)

    audit_html = render_audit_html(run, [page])
    return _wrap_isolated_iframe(audit_html), json.dumps(summary, indent=2)


def run_table_demo(
    title: str,
    unit_banner: str,
    grid_text: str,
    provider: str,
    model_id: str,
    api_key: str,
    selected_domains: list[str],
) -> tuple[str, str]:
    if len(grid_text or "") > MAX_INPUT_CHARS:
        return (
            f"<p style='color:#b91c1c;font-weight:600;'>Table input is too long. Keep under {MAX_INPUT_CHARS:,} characters.</p>",
            "{}",
        )
    try:
        headers, rows = _parse_pipe_table(grid_text)
        client = build_client_for_provider(provider, model_id, api_key)
    except ValueError as exc:
        return f"<p style='color:#b91c1c;font-weight:600;'>{html.escape(str(exc))}</p>", "{}"

    domains = [
        ExtractionDomain(d)
        for d in (
            selected_domains
            or ["finance", "private_equity", "institutional_lp", "ma", "real_assets", "real_estate"]
        )
    ]
    table = TableInput(
        page_number=1,
        table_index=0,
        title=(title or "").strip(),
        unit_banner=(unit_banner or "").strip() or None,
        headers=headers,
        rows=rows,
        source_label="Demo Table",
    )
    run = asyncio.run(
        extract_tables(
            [table],
            client=client,
            packs=get_domain_packs(domains),
            document_id="hf-table-demo",
            sample_rows=3,
        )
    )
    summary = {
        "tables_parsed": f"{run.tables_parsed}/{run.tables_total}",
        "rows_processed": run.rows_processed,
        "grounded_cells": len(run.facts),
        "rejected_cells": [c.model_dump(mode="json") for c in run.rejected_cells],
        "failures": [{"error_type": f.error_type, "message": f.message} for f in run.failures],
        "facts": [f.model_dump(mode="json") for f in run.facts],
    }
    if run.failures and not run.facts:
        err_items = "".join(
            f"<li><code>{html.escape(f.error_type)}</code>: {html.escape(f.message)}</li>"
            for f in run.failures
        )
        banner = (
            "<div style='padding:12px 16px;border:1px solid #fecaca;background:#fef2f2;color:#991b1b;border-radius:8px;'>"
            "<strong>Table extraction failed (check your API key, provider, and model ID):</strong>"
            f"<ul style='margin:6px 0 0 18px;'>{err_items}</ul></div>"
        )
        return banner, json.dumps(summary, indent=2)

    return _render_table_results_html(run.facts, run.rejected_cells, run.rows_processed), json.dumps(summary, indent=2)


def _load_table_sample(sample_name: str) -> tuple[str, str, str]:
    s = TABLE_SAMPLES[sample_name]
    return s["title"], s["unit_banner"], s["grid"]


def _saved_table_result(sample_name: str) -> tuple[str, str]:
    """Copy the sample's rows with its saved column mapping: no model call, no key."""
    title, unit_banner, grid = _load_table_sample(sample_name)
    headers, rows = _parse_pipe_table(grid)
    table = TableInput(page_number=1, title=title, unit_banner=unit_banner, headers=headers, rows=rows, source_label="Demo Table")
    spec = TableSemanticSpec.model_validate(SAVED_TABLE_SPECS[sample_name])
    facts, rejected = apply_table_spec_detailed(table, spec, domain=ExtractionDomain.FINANCE, document_id="hf-saved-example")
    summary = {
        "saved_example": True,
        "rows_processed": len(rows),
        "grounded_cells": len(facts),
        "rejected_cells": [c.model_dump(mode="json") for c in rejected],
        "facts": [f.model_dump(mode="json") for f in facts],
    }
    return _render_table_results_html(tuple(facts), tuple(rejected), len(rows), saved=True), json.dumps(summary, indent=2)


def _on_table_sample_change(sample_name: str) -> tuple[str, str, str, str, str]:
    return (*_load_table_sample(sample_name), *_saved_table_result(sample_name))


with gr.Blocks(title="analystai-extract: Grounded Financial Extraction") as demo:
    gr.Markdown(
        "# analystai-extract\n"
        "Strict, character-exact financial, PE, M&A, real-asset, and real-estate extraction (Prose + Deterministic 2D Tables, BYOK only)."
    )
    with gr.Row():
        provider_dd = gr.Dropdown(choices=["Anthropic", "OpenRouter", "Gemini"], value="Anthropic", label="Provider")
        model_tb = gr.Textbox(value=PROVIDER_DEFAULT_MODELS["Anthropic"], label="Model ID")
        key_tb = gr.Textbox(type="password", label="API Key (BYOK)")
    domains_cb = gr.CheckboxGroup(
        choices=["finance", "private_equity", "institutional_lp", "ma", "real_assets", "real_estate"],
        value=["finance", "private_equity", "institutional_lp", "ma", "real_assets", "real_estate"],
        label="Domain Packs",
    )

    with gr.Tabs():
        with gr.Tab("2D Table Mode (extract_tables)"):
            gr.Markdown("The LLM reads only the headers and first 3 sample rows; pure Python deterministically copies every remaining row at $0/row. The result below is a saved example; add your key and press the button to run it live.")
            tbl_sample_dd = gr.Dropdown(
                choices=list(TABLE_SAMPLES.keys()),
                value="SEC 10-K Income Statement (USD millions)",
                label="Load Table Sample",
            )
            with gr.Row():
                tbl_title_in = gr.Textbox(
                    value=TABLE_SAMPLES["SEC 10-K Income Statement (USD millions)"]["title"],
                    label="Table Title",
                )
                tbl_banner_in = gr.Textbox(
                    value=TABLE_SAMPLES["SEC 10-K Income Statement (USD millions)"]["unit_banner"],
                    label="Unit Banner",
                )
            tbl_grid_in = gr.Textbox(
                lines=8,
                value=TABLE_SAMPLES["SEC 10-K Income Statement (USD millions)"]["grid"],
                label="2D Table Grid (pipe '|' or tab separated)",
            )
            tbl_run_btn = gr.Button("Extract 2D Table", variant="primary")
            saved_html, saved_json = _saved_table_result("SEC 10-K Income Statement (USD millions)")
            tbl_html_out = gr.HTML(value=saved_html, label="Deterministic Cell-Grounded Table Output")
            tbl_json_out = gr.Code(value=saved_json, language="json", label="Grounded Table JSON")

            tbl_sample_dd.change(
                _on_table_sample_change,
                inputs=tbl_sample_dd,
                outputs=[tbl_title_in, tbl_banner_in, tbl_grid_in, tbl_html_out, tbl_json_out],
            )
            tbl_run_btn.click(
                run_table_demo,
                inputs=[tbl_title_in, tbl_banner_in, tbl_grid_in, provider_dd, model_tb, key_tb, domains_cb],
                outputs=[tbl_html_out, tbl_json_out],
            )

        with gr.Tab("Narrative Prose (extract_pages)"):
            sample_dd = gr.Dropdown(choices=list(SAMPLES.keys()), value="M&A Press Release", label="Load Prose Sample")
            text_in = gr.Textbox(
                lines=6,
                value=SAMPLES["M&A Press Release"],
                label=f"Financial / Deal / Report Text (max {MAX_INPUT_CHARS:,} chars)",
            )
            run_btn = gr.Button("Extract & Ground Prose", variant="primary")
            html_out = gr.HTML(label="Verbatim Highlighted Audit View")
            json_out = gr.Code(language="json", label="Grounded JSON Output")

            sample_dd.change(lambda k: SAMPLES[k], inputs=sample_dd, outputs=text_in)
            run_btn.click(run_demo, inputs=[text_in, provider_dd, model_tb, key_tb, domains_cb], outputs=[html_out, json_out])

    provider_dd.change(on_provider_change, inputs=provider_dd, outputs=[model_tb, key_tb])


if __name__ == "__main__":
    demo.launch()
