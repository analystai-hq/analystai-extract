# analystai-extract

**Strict, source-grounded financial, private equity, M&A, real-asset, and real-estate extraction engine.**

[PyPI (`v0.3.0`)](https://pypi.org/project/analystai-extract/) · [Live BYOK Demo (2D Tables + Prose)](https://huggingface.co/spaces/Bitzuist/analystai-extract) · [Watch 2-Min Overview (MP4)](https://github.com/analystai-hq/analystai-extract/releases/download/v0.1.2/20261218_analystai_extract_editorial_16x9_v03.mp4)

`analystai-extract` extracts structured, typed facts from financial prose and parsed tables with **character-exact span grounding**, **quote-to-value consistency checks**, and **deterministic table cell copying**. Built on Pydantic v2 with zero vendor SDK lock-in (`Anthropic`, `Gemini`, `OpenAI`, `OpenRouter`, `DeepSeek`, `Qwen`, `vLLM`, `Ollama`).

## Why we built this

General-purpose extraction libraries (such as `google/langextract`) work well on narrative text, but break down on institutional financial documents:

1. **Tables lose column alignment when flattened into prose.** `analystai-extract` splits extraction into two explicit paths: `extract_pages()` for narrative prose and `extract_tables()` for parsed 2D table grids (`Surya`, `pdfplumber`, `Docling`, or SEC HTML). In table mode, the LLM reads only the title, unit banner, headers, and first 3 sample rows to emit a typed `TableSemanticSpec`; pure Python deterministically copies every row (10 or 500 rows) at `$0` per-row LLM cost.
2. **Loose location matching and unverified fields.** Every prose fact in `analystai-extract` must pass exact substring offset grounding (`page_text[char_start:char_end] == verbatim_quote`, with token/sign boundary checks and no fuzzy fallback) AND a quote-to-value consistency check that catches common contradictions in signed numeric value, explicit currency, and scale against `verbatim_quote`. A figure that is printed on the page but whose place or sign is unclear goes to `run.needs_review`, never into `run.facts`. Wrong or unverifiable answers go to `run.rejected`.
3. **Incomplete runs that look complete.** Provider truncation (`finish_reason="length"` / `stop_reason="max_tokens"` / `finishReason="MAX_TOKENS"`), schema errors, and network failures are never swallowed: failed chunks are recorded in `run.chunk_failures` (`run.is_partial == True`), and unparseable numeric table cells are recorded in `table_run.rejected_cells`.

> **Important distinction:** Character-exact span grounding proves *where* a quote appears in the source text and checks that structured numeric/sign/currency/scale fields do not contradict that quote. It does not by itself guarantee full domain-level semantic accuracy (such as whether an LLM mapped a line item to the right accounting concept), which still depends on the model and prompt.

## Verified Public Benchmark (50 Pinned TAT-QA Excerpts)

Head-to-head on the first 50 qualifying excerpts from the public [`NExTplusplus/TAT-QA`](https://github.com/NExTplusplus/TAT-QA) dev set (pinned commit `870accc4`, 108 numeric gold spans, 86 gold tuples with both a 4-digit year and grounded row keywords).

**Methodology (strict, reproducible):**
- **Concurrency:** Both engines process 5 excerpts or calls at a time. `langextract` may also run chunks of one excerpt in parallel under its own `max_workers` default. `analystai-extract` uses one shared `InstrumentedSemaphore(5)` across prose + table calls (`max_in_flight == 5` verified in raw results).
- **Sequential execution:** Each engine ran sequentially to eliminate shared-quota HTTP 429 contamination (the one error below is one chunk or table that failed with `deepseek` and was recorded as a failure).
- **Strict signed scorer ([`benchmarks/scoring.py`](benchmarks/scoring.py)):** Exact signed numeric equality (rejects wrong signs like `-100` vs `100` and rejects partial substrings like `"12"` vs `"120"`). Author-defined tuple recall requires exact signed value + exact 4-digit year + all grounded row keywords derived from the TAT-QA question (never auto-passes missing years or keywords). Note: these figures measure recall on TAT-QA's gold answers, not full-output precision.
- **Independent coordinate check:** Every emitted prose `[char_start:char_end]` slice and table `[row][col]` cell is re-verified independently against the source excerpt. Run totals are committed as JSON at [`benchmarks/results/tatqa_50_tuple_latest.json`](benchmarks/results/tatqa_50_tuple_latest.json).

| Engine + Model (5 workers, sequential) | Strict Signed Value Recall | Strict Tuple Recall (val + 4d year + row kws) | Verified Coordinates | Rejected (Prose / Cells) | Errors | Chunks Omitted (logged) | Elapsed (s/excerpt) | Est. Cost / Excerpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`analystai-extract` (`deepseek-v4.1-flash` no-think)** | **96/108 (88.9%)** | **53/86 (61.6%)** | 1,318/1,318 (100.0%) | 63 / 72 | 1 | see note | **67.4s (1.35s)** | **$0.00081** |
| **`analystai-extract` (`openai/gpt-6-luna`)** | **103/108 (95.4%)** | **52/86 (60.5%)** | 1,343/1,343 (100.0%) | 27 / 72 | 0 | see note | 194.5s (3.89s) | $0.00181 |
| **`google/langextract` 1.7.2 (`openai/gpt-6-luna`)** | 89/108 (82.4%) | 25/86 (29.1%) | 1,269/1,272 (99.8%) | N/A | 0 | 8 | 124.1s (2.48s) | N/A |
| *No-model deterministic grid baseline (tables only, $0)* | *76/108 (70.4%)* | *44/86 (51.2%)* | *N/A* | *N/A* | *0* | *N/A* | *<0.1s* | *$0.00000* |

**Reading the omitted-chunk column:** `langextract` logs a warning for each chunk it cannot parse and leaves it out of the results by default; pass `resolver_params={"suppress_parse_errors": False}` to raise instead. The count is the number of those warnings. `analystai-extract` retries a schema failure once and then records it in `chunk_failures` or `failures`, counted under Errors, so it has no separate count here.

**Scoring limit:** for prose facts, our tuple match also accepts the year and row keywords from the quoted sentence, while the `langextract` match reads its `metric` and `period` attributes and the extracted figure. That can favor `analystai-extract` on tuple recall, so treat signed value recall as the fairer comparison.

**Same model, answer by answer:** with `openai/gpt-6-luna`, `analystai-extract` found 14 gold values that `langextract` missed, and `langextract` found none that `analystai-extract` missed. `langextract` finished faster (`124.1s` vs `194.5s`), because `analystai-extract` makes separate prose and table calls under the same 5-worker cap. A plain table copier with no model already gets 76 of 108, so the 108 figures are not all hard.

**How much it moves between runs:** the earlier run, before 0.2.1, gave 104 vs 90 on signed value recall and 51 vs 35 on tuple recall. The value gap was 14 both times. The `langextract` tuple score moved from 35 to 25 with the same scorer, so do not read much into that column. The earlier run also covered `claude-haiku-5-5` (101/108 values, 55/86 tuples), which was not rerun. Both runs are committed: [latest](benchmarks/results/tatqa_50_tuple_latest.json), with every answer marked hit or miss, and [earlier](benchmarks/results/tatqa_50_tuple_before_0.2.1.json).

### With equal instructions

The table above gives `langextract` a short prompt with one example. Nobody uses it that way, so we reran both libraries on `openai/gpt-6-luna` with the same finance instructions, the same worked example, the same 2,500-character chunk size and one scoring rule. Text only was run three times, text plus tables once.

| | `analystai-extract` | `langextract` 1.7.2 |
|---|---:|---:|
| Text plus tables: values found, of 108 | 103 | 97 |
| Text plus tables: value, year and label right, of 86 | 66 | 58 |
| Text plus tables: table figures with a wrong year / no year | 0 / 0 | 7 / 32 |
| Text plus tables: seconds, cost | 154, $0.075 | 141, $0.079 |
| Text only: values found, of 30 | 24, 25, 23 | 21, 22, 20 |
| Text only: seconds | 126, 124, 118 | 69, 70, 71 |
| Text only: cost per run | $0.054 to $0.057 | $0.032 to $0.033 |

A good prompt closes most of the gap. **On plain text the two are close, and `langextract` is faster and cheaper.** The advantage of `analystai-extract` is in tables. An earlier set with our default 1,200-character chunks gave 104 and 103 against 100 and 94 on text plus tables, and 23, 25, 22 against 21, 24, 20 on text, and was slower on our side; pass `max_char_buffer=2500` to `extract_pages` to use the larger size. Script: [`run_equal_prompt_bench.py`](benchmarks/run_equal_prompt_bench.py). Every run: [mixed](benchmarks/results/equal_prompt_mixed.json), [text only](benchmarks/results/equal_prompt_text.json), and with our default chunks [mixed](benchmarks/results/equal_prompt_mixed_our_default_chunks.json), [text only](benchmarks/results/equal_prompt_text_our_default_chunks.json).

### What a bigger table costs

`langextract` asks the model to write out every number. `analystai-extract` shows it the headers and three rows, then plain Python copies the rest, so the model cost stays flat.

| Table rows | Tokens the model writes: ours | `langextract` | Cost ratio (`openai/gpt-6-luna`) |
|---:|---:|---:|---:|
| 5 | 290 | 674 | 1.2x |
| 20 | 290 | 2,668 | 4.6x |
| 100 | 290 | 13,284 | 23x |
| 500 | 290 | 66,392 | 113x |

These are token counts from both libraries' real prompts with a stand-in model that always answers correctly, so you can reproduce them free, with no API key. They cover tables only: on prose there is no such saving, and on very small tables `langextract` can be cheaper.

See [`benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md`](benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md) for reproduction commands and full benchmark notes.

## Quickstart

```bash
pip install analystai-extract
```

### 1. Narrative prose extraction (`extract_pages`)

```python
import asyncio
from analystai_extract import (
    ExtractionDomain,
    PageInput,
    create_client,
    extract_pages,
    get_domain_packs,
    render_audit_html,
)

async def main() -> None:
    client = create_client("openrouter", "openai/gpt-6-luna")  # reads OPENROUTER_API_KEY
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
from analystai_extract import (
    ExtractionDomain,
    TableInput,
    create_client,
    extract_tables,
    get_domain_packs,
)

async def main() -> None:
    client = create_client("openrouter", "openai/gpt-6-luna")  # reads OPENROUTER_API_KEY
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

### 3. Use any model provider

No provider SDKs are needed. `create_client(provider, model)` reads the key from the environment:

```python
from analystai_extract import create_client

create_client("openrouter", "deepseek/deepseek-v4.1-flash", disable_reasoning=True)
create_client("openai", "gpt-6-luna")
create_client("gemini", "gemini-3.1-flash-lite")
create_client("anthropic", "claude-haiku-5-5")
create_client("ollama", "qwen3:14b", disable_reasoning=True)  # local, no key
```

| Provider | Key read from |
| :--- | :--- |
| `openrouter` | `OPENROUTER_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `gemini` | `GEMINI_API_KEY`, then `GOOGLE_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `ollama` | none |

Pass `api_key=` to supply the key yourself. Thinking models such as Qwen3 and DeepSeek need `disable_reasoning=True`, otherwise a call can run past the 90 s default timeout. Some OpenAI models refuse that setting.

For any other OpenAI-compatible service, such as vLLM, give its address:

```python
from analystai_extract import OpenAICompatibleStructuredClient

vllm_client = OpenAICompatibleStructuredClient(
    api_key="EMPTY",
    model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
    base_url="http://localhost:8000/v1/chat/completions",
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

### Each sector asks its own questions

A pack decides which fields the model fills in and which answers it may choose from. Finance asks about `guidance` and `pro_forma`. Real estate asks about `asking` rents, tenants and landlords. With several packs, the model gets the lists of all of them.

**Change a line in your code.** Add what is missing, remove what you do not need:

```python
from analystai_extract import get_domain_pack

pack = (
    get_domain_pack("real_estate")
    .extend(party_roles=["sublessor"], canonical_metrics=["parking_ratio"])
    .without(qualifiers=["prime"])
)
```

**Or keep your sector in a file.** Every built-in sector is one plain [TOML file](src/ata_extract/domains/real_estate.toml). Save a copy, edit it, load it:

```python
from analystai_extract import get_domain_pack, load_pack, save_pack

save_pack(get_domain_pack("real_estate"), "hotels.toml")  # edit this file, starting with its domain name
pack = load_pack("hotels.toml")  # mistakes are named here, before any model call
```

Pass the result in `packs=[...]`, alone or next to a built-in sector. `build_extraction_schema([pack]).model_json_schema()` shows exactly what the model is asked to fill in.

If the model answers with a value outside the lists, `extract_pages` asks once more. If it still does not fit, that fact goes to `run.rejected` with the reason `value_not_in_pack`, and the other facts are kept. For `extract_tables`, the table is recorded in `failures`.

A pack that declares no lists gets every built-in field and value.

**Missing a role, a qualifier or a whole sector?** [Suggest it](https://github.com/analystai-hq/analystai-extract/issues/new?template=suggest-a-value.yml), or see [`CONTRIBUTING.md`](CONTRIBUTING.md).


## Three lists: facts, needs review, rejected

| List | Meaning |
|---|---|
| `run.facts` | Checked. The exact place on the page is known. |
| `run.needs_review` | The figure is on the page, but one thing is unclear. |
| `run.rejected` | The answer is wrong or cannot be verified. |

```python
for item in run.needs_review:
    print(item.reason, item.fact.value_numeric, item.detail)
    print([(s.char_start, s.char_end) for s in item.possible_sources])
```

- `location_unclear`: the same figure is printed more than once and the answer does not say which one. Every possible place is listed.
- `sign_unclear`: the figure sits in brackets with words, such as `most of revenue ($71.8 million)`. Brackets can mean a negative figure, so the printed value is kept and flagged. A currency conversion such as `3.0 million Euro ($3.4 million)` is recognised and stays a normal fact. A bare `(3.4)` read as positive is still rejected.

`run.facts` stays strict, so you can ignore `needs_review` if you only want figures with an exact place.

## What did the model skip?

A model can read past a figure without telling you. After every `extract_pages()` run, plain code lists the figures printed on the page and compares them with the answers. Anything never returned is in `run.skipped_figures`, with its place and the words around it. This makes no model call.

```python
for figure in run.skipped_figures:
    print(figure.page_number, figure.text, figure.surrounding_text)
```

Set `recheck_skipped=True` to ask about those figures once more. Passages with nothing skipped get no extra call, and new answers go through the same checks.

```python
run = await extract_pages(pages, client=client, packs=packs, recheck_skipped=True)
```

The list covers amounts, percentages, decimals and counts with a common unit, such as `35 days`. Years, dates and note numbers are left out. So are whole numbers with no known unit, such as `781 professional service employees`, so an empty list is a good sign, not proof that nothing is missing.

## Interactive Demo

A strict BYOK Gradio demo is included in [`hf_space/app.py`](hf_space/app.py). It never reads server environment variables and routes each key strictly to the selected provider.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
