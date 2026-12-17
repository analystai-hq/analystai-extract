"""Interactive Hugging Face Space demo for `analystai-extract`.

Lets users try pre-loaded M&A, Private Equity, and Real Estate examples
(or paste their own text) with strict BYOK Anthropic / Gemini / OpenRouter keys
and inspect both the highlighted HTML audit view and typed JSON facts.
"""

from __future__ import annotations

import asyncio
import json

import gradio as gr

from analystai_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    PageInput,
    extract_pages,
    get_domain_packs,
    render_audit_html,
)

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


def default_model_for_provider(provider: str) -> str:
    return PROVIDER_DEFAULT_MODELS.get(provider, "claude-haiku-5-5")


def on_provider_change(provider: str) -> tuple[str, str]:
    """Reset the default model ID and clear any previously entered API key when switching providers."""
    return default_model_for_provider(provider), ""


def build_client_for_provider(provider: str, model_id: str, api_key: str) -> AnthropicStructuredClient | GeminiStructuredClient | OpenAICompatibleStructuredClient:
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


def run_demo(text: str, provider: str, model_id: str, api_key: str, selected_domains: list[str]) -> tuple[str, str]:
    try:
        client = build_client_for_provider(provider, model_id, api_key)
    except ValueError as exc:
        return f"<p style='color:#b91c1c'>{exc}</p>", "{}"

    domains = [
        ExtractionDomain(d)
        for d in (selected_domains or ["finance", "ma", "private_equity", "real_assets", "real_estate"])
    ]
    page = PageInput(page_number=1, source_label="Input Passage", text=text)
    run = asyncio.run(
        extract_pages(
            [page],
            client=client,
            packs=get_domain_packs(domains),
            document_id="hf-demo",
            min_page_chars=20,
        )
    )
    audit_html = render_audit_html(run, [page])
    summary = {
        "grounded_facts": len(run.facts),
        "rejected": len(run.rejected),
        "chunk_failures": len(run.chunk_failures),
        "facts": [f.model_dump(mode="json") for f in run.facts],
    }
    return audit_html, json.dumps(summary, indent=2)


with gr.Blocks(title="analystai-extract: Grounded Financial Extraction") as demo:
    gr.Markdown("# analystai-extract\nStrict, character-exact financial, PE, M&A, real-asset, and real-estate extraction.")
    with gr.Row():
        sample_dd = gr.Dropdown(choices=list(SAMPLES.keys()), value="M&A Press Release", label="Load Sample")
        provider_dd = gr.Dropdown(choices=["Anthropic", "OpenRouter", "Gemini"], value="Anthropic", label="Provider")
        model_tb = gr.Textbox(value=PROVIDER_DEFAULT_MODELS["Anthropic"], label="Model ID")
        key_tb = gr.Textbox(type="password", label="API Key (BYOK)")
    domains_cb = gr.CheckboxGroup(
        choices=["finance", "private_equity", "ma", "real_assets", "real_estate"],
        value=["finance", "private_equity", "ma", "real_assets", "real_estate"],
        label="Domain Packs",
    )
    text_in = gr.Textbox(lines=6, value=SAMPLES["M&A Press Release"], label="Financial / Deal / Report Text")
    run_btn = gr.Button("Extract & Ground", variant="primary")
    html_out = gr.HTML(label="Verbatim Highlighted Audit View")
    json_out = gr.Code(language="json", label="Grounded JSON Output")

    sample_dd.change(lambda k: SAMPLES[k], inputs=sample_dd, outputs=text_in)
    provider_dd.change(on_provider_change, inputs=provider_dd, outputs=[model_tb, key_tb])
    run_btn.click(run_demo, inputs=[text_in, provider_dd, model_tb, key_tb, domains_cb], outputs=[html_out, json_out])


if __name__ == "__main__":
    demo.launch()
