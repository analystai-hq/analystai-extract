# analystai-extract

**Strict, source-grounded financial, private equity, M&A, real-asset, and real-estate extraction engine.**

[PyPI (`v0.2.1`)](https://pypi.org/project/analystai-extract/) · [Live BYOK Demo (2D Tables + Prose)](https://huggingface.co/spaces/Bitzuist/analystai-extract) · [Watch 2-Min Overview (MP4)](https://github.com/analystai-hq/analystai-extract/releases/download/v0.1.2/20261218_analystai_extract_editorial_16x9_v03.mp4)

`analystai-extract` extracts structured, typed facts from financial prose and parsed tables with **character-exact span grounding**, **quote-to-value consistency checks**, and **deterministic table cell copying**. Built on Pydantic v2 with zero vendor SDK lock-in (`Anthropic`, `Gemini`, `OpenAI`, `OpenRouter`, `DeepSeek`, `Qwen`, `vLLM`, `Ollama`).

## Why we built this

General-purpose extraction libraries (such as `google/langextract`) work well on narrative text, but break down on institutional financial documents:

1. **Tables lose column alignment when flattened into prose.** `analystai-extract` splits extraction into two explicit paths: `extract_pages()` for narrative prose and `extract_tables()` for parsed 2D table grids (`Surya`, `pdfplumber`, `Docling`, or SEC HTML). In table mode, the LLM reads only the title, unit banner, headers, and first 3 sample rows to emit a typed `TableSemanticSpec`; pure Python deterministically copies every row (10 or 500 rows) at `$0` per-row LLM cost.
2. **Loose location matching and unverified fields.** Every prose fact in `analystai-extract` must pass exact substring offset grounding (`page_text[char_start:char_end] == verbatim_quote`, with token/sign boundary checks and no fuzzy fallback) AND a quote-to-value consistency check that catches common contradictions in signed numeric value, explicit currency, and scale against `verbatim_quote`. Ambiguous duplicates without a unique `context_snippet` are rejected explicitly into `run.rejected`.
3. **Incomplete runs that look complete.** Provider truncation (`finish_reason="length"` / `stop_reason="max_tokens"` / `finishReason="MAX_TOKENS"`), schema errors, and network failures are never swallowed: failed chunks are recorded in `run.chunk_failures` (`run.is_partial == True`), and unparseable numeric table cells are recorded in `table_run.rejected_cells`.

> **Important distinction:** Character-exact span grounding proves *where* a quote appears in the source text and checks that structured numeric/sign/currency/scale fields do not contradict that quote. It does not by itself guarantee full domain-level semantic accuracy (such as whether an LLM mapped a line item to the right accounting concept), which still depends on the model and prompt.

## Verified Public Benchmark (50 Pinned TAT-QA Excerpts)

Head-to-head on the first 50 qualifying excerpts from the public [`NExTplusplus/TAT-QA`](https://github.com/NExTplusplus/TAT-QA) dev set (pinned commit `870accc4`, 108 numeric gold spans, 86 gold tuples with both a 4-digit year and grounded row keywords).

**Methodology (strict, reproducible):**
- **Concurrency:** Both engines process 5 excerpts or calls at a time. `langextract` may also run chunks of one excerpt in parallel under its own `max_workers` default. `analystai-extract` uses one shared `InstrumentedSemaphore(5)` across prose + table calls (`max_in_flight == 5` verified in raw results).
- **Sequential execution:** Each engine ran sequentially to eliminate shared-quota HTTP 429 contamination (`0` errors across all 4 runs).
- **Strict signed scorer ([`benchmarks/scoring.py`](benchmarks/scoring.py)):** Exact signed numeric equality (rejects wrong signs like `-100` vs `100` and rejects partial substrings like `"12"` vs `"120"`). Author-defined tuple recall requires exact signed value + exact 4-digit year + all grounded row keywords derived from the TAT-QA question (never auto-passes missing years or keywords). Note: these figures measure recall on TAT-QA's gold answers, not full-output precision.
- **Independent coordinate check:** Every emitted prose `[char_start:char_end]` slice and table `[row][col]` cell is re-verified independently against the source excerpt. Run totals are committed as JSON at [`benchmarks/results/tatqa_50_tuple_latest.json`](benchmarks/results/tatqa_50_tuple_latest.json).

| Engine + Model (5 workers, sequential) | Strict Signed Value Recall | Strict Tuple Recall (val + 4d year + row kws) | Verified Coordinates | Rejected (Prose / Cells) | Errors | Chunks Omitted (logged) | Elapsed (s/excerpt) | Est. Cost / Excerpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`analystai-extract` (`claude-haiku-5-5`)** | **101/108 (93.5%)** | **55/86 (64.0%)** | 1,293/1,293 (100.0%) | 49 / 20 | 0 | see note | **75.3s (1.51s)** | **$0.00093** |
| **`analystai-extract` (`deepseek-v4.1-flash` no-think)** | **98/108 (90.7%)** | **51/86 (59.3%)** | 1,317/1,317 (100.0%) | 76 / 20 | 0 | see note | **62.4s (1.25s)** | **$0.00075** |
| **`analystai-extract` (`openai/gpt-6-luna`)** | **104/108 (96.3%)** | **51/86 (59.3%)** | 1,338/1,338 (100.0%) | 30 / 20 | 0 | see note | 202.6s (4.05s) | $0.00177 |
| **`google/langextract` (`openai/gpt-6-luna`)** | 90/108 (83.3%) | 35/86 (40.7%) | 1,267/1,269 (99.8%) | N/A | 0 | 10 | 148.5s (2.97s) | N/A |
| *No-model deterministic grid baseline (tables only, $0)* | *76/108 (70.4%)* | *44/86 (51.2%)* | *N/A* | *N/A* | *0* | *N/A* | *<0.1s* | *$0.00000* |

**Reading the omitted-chunk column:** `langextract` logs a warning for each chunk it cannot parse and leaves it out of the results by default; pass `resolver_params={"suppress_parse_errors": False}` to raise instead. The count is the number of those warnings. `analystai-extract` retries a schema failure once and then records it in `chunk_failures` or `failures`, counted under Errors, so it has no separate count here.

**Scoring limit:** for prose facts, our tuple match also accepts the year and row keywords from the quoted sentence, while the `langextract` match reads its `metric` and `period` attributes and the extracted figure. That can favor `analystai-extract` on tuple recall, so treat signed value recall as the fairer comparison.

**Key takeaway:** Because TAT-QA provides pre-parsed 2D tables, even a no-model deterministic table copier scores `51.2%` author-defined tuple recall (showing why keeping 2D table structure beats flattening tables into prose, where `google/langextract` scored `40.7%`). Adding `analystai-extract`'s prose + table-spec pipeline lifts strict value recall from `70.4%` to `93.5%` (`claude-haiku-5-5`) and `96.3%` (`openai/gpt-6-luna`), and lifts tuple recall to `64.0%` (`claude-haiku-5-5`). On the exact same model (`openai/gpt-6-luna`), `google/langextract` finished faster (`148.5s` vs `202.6s`) because `analystai-extract` issues separate prose and table-spec calls under the shared 5-worker cap; `claude-haiku-5-5` (`75.3s`) and `deepseek-v4.1-flash` (`62.4s`) are faster model backends. (Note: community plugins such as `langextract-anthropic` also exist for running Claude inside LangExtract.)

See [`benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md`](benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md) for reproduction commands and full benchmark notes.

## Quickstart

```bash
pip install analystai-extract
```

### 1. Narrative prose extraction (`extract_pages`)

```python
import asyncio
import os
from analystai_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    PageInput,
    extract_pages,
    get_domain_packs,
    render_audit_html,
)

async def main() -> None:
    client = AnthropicStructuredClient(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        model_id="claude-haiku-5-5",
    )
    pages = [
        PageInput(
            page_number=1,
            source_label="Press Release",
            text=(
                "Meridian Infrastructure Trust agreed to acquire an 80% stake in SunGrid Battery Storage "
                "from Helix Energy Holdings for an enterprise value of SGD 950 million (13.2x LTM EBITDA)."
            ),
        )
    ]
    run = await extract_pages(
        pages,
        client=client,
        packs=get_domain_packs([ExtractionDomain.MA, ExtractionDomain.FINANCE]),
        document_id="sungrid-deal",
    )
    for fact in run.facts:
        print(fact.metric_or_field, fact.value_numeric, fact.unit, fact.source.char_start, fact.source.char_end)

    html = render_audit_html(run, pages)
    with open("audit.html", "w", encoding="utf-8") as f:
        f.write(html)

asyncio.run(main())
```

### 2. Deterministic table extraction (`extract_tables`)

Pass any 2D table grid from `Surya`, `pdfplumber`, `Docling`, or SEC HTML:

```python
import asyncio
import os
from analystai_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    TableInput,
    extract_tables,
    get_domain_packs,
)

async def main() -> None:
    client = AnthropicStructuredClient(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        model_id="claude-haiku-5-5",
    )
    table = TableInput(
        page_number=4,
        title="Consolidated Statements of Operations",
        unit_banner="USD in millions",
        headers=("Line Item", "FY2025", "FY2024"),
        rows=(
            ("Revenue", "$1,452.4", "$1,146.2"),
            ("Operating Loss", "(14.2)", "(28.5)"),
        ),
    )
    table_run = await extract_tables(
        [table],
        client=client,
        packs=get_domain_packs([ExtractionDomain.FINANCE]),
    )
    print(len(table_run.facts), "facts,", len(table_run.rejected_cells), "rejected,", len(table_run.failures), "failures")

asyncio.run(main())
```

### 3. Local & open-weights models (`Ollama`, `vLLM`, `Qwen`, `DeepSeek`)

No extra SDKs required. Point `OpenAICompatibleStructuredClient` at any local or hosted OpenAI-compatible endpoint:

```python
from analystai_extract import OpenAICompatibleStructuredClient

# Local Ollama. For thinking models such as Qwen3, set disable_reasoning=True,
# otherwise the call can run past the 90 s default timeout.
ollama_client = OpenAICompatibleStructuredClient(
    api_key="ollama",
    model_id="qwen3:14b",
    base_url="http://localhost:11434/v1/chat/completions",
    disable_reasoning=True,
)

# Local vLLM server
vllm_client = OpenAICompatibleStructuredClient(
    api_key="EMPTY",
    model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
    base_url="http://localhost:8000/v1/chat/completions",
)

# Hosted OpenRouter (DeepSeek / Qwen with reasoning disabled for fast JSON extraction)
openrouter_client = OpenAICompatibleStructuredClient(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model_id="deepseek/deepseek-v4.1-flash",
    base_url="https://openrouter.ai/api/v1/chat/completions",
    disable_reasoning=True,
)
```

## How It Compares

| Tool | Role | Key difference vs. `analystai-extract` |
|---|---|---|
| **`analystai-extract`** | Financial prose + 2D table extraction library | 1 dependency (`pydantic`), strict character-exact + financial sanity gate, deterministic `$0/row` 2D table mode, failures recorded in the result, multi-provider + Ollama/vLLM. |
| **`google/langextract`** | General-purpose text extraction library | Great inspiration for few-shot + offsets + HTML viewer, but Gemini-first, fuzzy location matching on by default, no native 2D table mode, and malformed chunks are left out with a logged warning by default. |
| **`Surya` / `Docling` / `pdfplumber`** | **Complements** (PDF/OCR to text & grids) | They turn PDFs/scans into clean text and 2D table grids. Pass their output directly into `extract_pages()` and `extract_tables()`. |
| **`instructor` / `llm --schema`** | Structured output / JSON schema wrappers | Enforce valid JSON from one LLM call; do not provide document chunking, character-exact grounding, financial sign/unit validation, 2D table copying, or audit HTML. |
| **`Unstract` / `DocETL`** | Heavy ETL platforms / YAML batch pipelines | Full Dockerized ETL servers (AGPL) or map/reduce document runners, rather than a lightweight `pip install` Python library for auditable financial extraction. |

## Built-in Domain Packs

- `ExtractionDomain.FINANCE`: corporate financial statements, SEC 10-K/10-Q, margins, leverage, cash flow.
- `ExtractionDomain.PRIVATE_EQUITY`: LP commitments, AUM, TVPI, DPI, RVPI, Net/Gross IRR, vintage, hard cap.
- `ExtractionDomain.INSTITUTIONAL_LP`: qualitative & quantitative LP intelligence (`person`, `strategy`, `mandate`, `investment_feature`, `news_event`, `fund_family`, `aum`, `commitment`, `asset_allocation`, `performance`) with `owner`, `date`, `reader_scope`, and `scope_subject` attributes.
- `ExtractionDomain.MA`: buyer/seller/target/advisors, EV, equity value, stake %, multiples, closing timeline.
- `ExtractionDomain.REAL_ASSETS`: data centers (IT load MW, PUE, colocation rent), power/renewables, infrastructure.
- `ExtractionDomain.REAL_ESTATE`: industrial parks, logistics, occupancy, WALE, NLA/GFA, rent/sqm/month, cap rate.

You can also pass any custom `DomainPack(domain="your_domain", ...)` directly to `extract_pages()` or `extract_tables()` without modifying core enums.

## Interactive Demo

A strict BYOK Gradio demo is included in [`hf_space/app.py`](hf_space/app.py). It never reads server environment variables and routes each key strictly to the selected provider.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
