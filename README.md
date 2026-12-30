# analystai-extract

**Strict, source-grounded financial, private equity, M&A, real-asset, and real-estate extraction engine.**

[PyPI (`v0.5.0`)](https://pypi.org/project/analystai-extract/) · [Live BYOK Demo (2D Tables + Prose)](https://huggingface.co/spaces/Bitzuist/analystai-extract) · [Watch 2-Min Overview (MP4)](https://github.com/analystai-hq/analystai-extract/releases/download/v0.1.2/20261218_analystai_extract_editorial_16x9_v03.mp4)

`analystai-extract` extracts structured, typed facts from financial prose and parsed tables with **character-exact span grounding**, **quote-to-value consistency checks**, and **deterministic table cell copying**. Built on Pydantic v2 with zero vendor SDK lock-in (`Anthropic`, `Gemini`, `OpenAI`, `OpenRouter`, `DeepSeek`, `Qwen`, `vLLM`, `Ollama`).

## Why we built this

General-purpose extraction libraries (such as `google/langextract`) work well on narrative text, but break down on institutional financial documents:

1. **Tables lose column alignment when flattened into prose.** `analystai-extract` splits extraction into two explicit paths: `extract_pages()` for narrative prose and `extract_tables()` for parsed 2D table grids (`Surya`, `pdfplumber`, `Docling`, or SEC HTML). In table mode, the LLM reads only the title, unit banner, headers, and first 3 sample rows to emit a typed `TableSemanticSpec`; pure Python deterministically copies every row (10 or 500 rows) at `$0` per-row LLM cost.
2. **Loose location matching and unverified fields.** Every prose fact in `analystai-extract` must pass exact substring offset grounding (`page_text[char_start:char_end] == verbatim_quote`, with token/sign boundary checks and no fuzzy fallback) AND a quote-to-value consistency check that catches common contradictions in signed numeric value, explicit currency, and scale against `verbatim_quote`. A figure that is printed on the page but whose place or sign is unclear goes to `run.needs_review`, never into `run.facts`. Wrong or unverifiable answers go to `run.rejected`.
3. **Incomplete runs that look complete.** Provider truncation (`finish_reason="length"` / `stop_reason="max_tokens"` / `finishReason="MAX_TOKENS"`), schema errors, and network failures are never swallowed: failed chunks are recorded in `run.chunk_failures` (`run.is_partial == True`), and unparseable numeric table cells are recorded in `table_run.rejected_cells`.

> **Important distinction:** Character-exact span grounding proves *where* a quote appears in the source text and checks that structured numeric/sign/currency/scale fields do not contradict that quote. It does not by itself guarantee full domain-level semantic accuracy (such as whether an LLM mapped a line item to the right accounting concept), which still depends on the model and prompt.

## Benchmark against LangExtract

50 excerpts from real annual reports, taken from the public [`NExTplusplus/TAT-QA`](https://github.com/NExTplusplus/TAT-QA) set at a pinned commit. Both libraries used `openai/gpt-6-luna`, the same finance instructions, the same worked example from the finance pack, the same 2,500-character chunks and one scoring rule. Three runs each on 2026-12-23. The numbers are averages, and ours are from the code that became 0.4.0.

**Text plus tables**

| | `analystai-extract` | with `recheck_skipped=True` | `langextract` 1.7.2 |
|---|---:|---:|---:|
| Known answers found, of 108 | 106.7 | 107 | 106 |
| Answer with the right year and label, of 86 | 64 | 64.3 | 52.3 |
| Table figures with the right year, of 646 | 630 | 630 | 435 |
| Table figures with no year / a wrong year | 0 / 0 | 0 / 0 | 200 / 7 |
| Table figures not returned | 16 | 16 | 4 |
| Minus signs lost in tables, 140 negative cells | 0 | 0 | 0 |
| Seconds | 159 | 164 | 153 |
| Model cost, 50 excerpts | $0.072 | $0.074 | $0.087 |

**Text only**

| | `analystai-extract` | with `recheck_skipped=True` | `langextract` 1.7.2 | `langextract`, 2 passes |
|---|---:|---:|---:|---:|
| Known answers found, of 30 | 28.7 | 28 | 28 | 28 |
| Printed figures with no exact answer, of 335 | 15.7 | 9 | 5.7 | 4.3 |
| Same, after counting `needs_review` as returned | 11 | 0.7 | 5.7 | 4.3 |
| Seconds | 120 | 121 | 74 | 150 |
| Model cost, 50 excerpts | $0.052 | $0.054 | $0.041 | $0.081 |

**Text only, both told to think less with `reasoning_effort="low"`**

| | `analystai-extract` | with `recheck_skipped=True` | `langextract` 1.7.2 |
|---|---:|---:|---:|
| Known answers found, of 30 | 28.3 | 28 | 27.7 |
| Printed figures with no exact answer, of 335 | 22 | 10 | 5 |
| Same, after counting `needs_review` as returned | 13 | 1.3 | 5 |
| Seconds | 66 | 71 | 52 |
| Model cost, 50 excerpts | $0.034 | $0.037 | $0.028 |

- **Both find the values.** With a good prompt the difference in known answers is about one, which is within normal variation between runs.
- **Tables are where we are better.** `langextract` returns the figure but often not its year: about 200 of 646 came back without one.
- **On plain text `langextract` is faster and cheaper**, and it gives more figures an exact place. We send a figure to `needs_review` when it is printed more than once and the answer does not say which one is meant.
- **What we hold back:** the same 16 table cells in every run. 14 are totals in rows with no label, which go to `rejected_cells` because the table does not say what they are. The other 2 are dates.

The list of printed figures comes from our own `find_figures()`, applied to both libraries by the same rule. It does not see whole numbers without a known unit. These scores measure what was found, not whether every extra figure or label is right. This is one model and one dataset.

Script: [`run_equal_prompt_bench.py`](benchmarks/run_equal_prompt_bench.py). Every run: [text plus tables](benchmarks/results/equal_prompt_2026-12-23_mixed.json), [text only](benchmarks/results/equal_prompt_2026-12-23_text.json), [text only, low effort](benchmarks/results/equal_prompt_2026-12-23_text_low_effort.json).

### Real SEC filings

30 full pages, 29 from 10-K annual reports and one from an earnings release: income statements, balance sheets and cash flows from 3M, Block, Coca-Cola, Nike and others, taken from [FinanceBench](https://github.com/patronus-ai/financebench). 1,680 numbers are scored. A number is right when its size, sign and year are right. Two runs each on 2026-12-23, averages, `openai/gpt-6-luna`.

| Table with its columns intact | Right, of 1,680 | Returned without a year | Cost, 30 pages | Seconds |
|---|---:|---:|---:|---:|
| `analystai-extract`, `extract_tables` | **1,680** | 0 | **$0.010** | **20** |
| `langextract`, whole page in one call | 1,558 | 121 | $0.058 | 109 |
| `langextract`, 2,500-character chunks | 1,150 | 506 | $0.057 | 100 |

| Raw page text, columns lost | Right, of 1,680 | Returned without a year | Cost, 30 pages | Seconds |
|---|---:|---:|---:|---:|
| `analystai-extract`, `extract_pages` | **1,679** | 0 | **$0.047** | **112** |
| with `rebuild_tables=False` | 1,605 | 0 | $0.160 | 343 |
| with `rebuild_tables=False, recheck_skipped=True` | 1,651 | 0 | $0.176 | 373 |
| `langextract`, whole page in one call | 1,141 | 539 | $0.094 | 179 |
| `langextract`, 2,500-character chunks | 1,114 | 506 | $0.101 | 181 |
| **Both told to think less, `reasoning_effort="low"`** | | | | |
| `analystai-extract`, `extract_pages` | **1,679** | 0 | **$0.030** | **66** |
| `langextract`, whole page in one call | 1,114 | 564 | $0.067 | 104 |

- **`langextract` finds nearly every number**, with the right sign. What it loses is the year. When a page is cut into chunks, later chunks no longer show the column headers. `analystai-extract` sends the top of the page with every chunk.
- **Code copies the table numbers.** It finds the table in the raw text, so the model does not have to write out every number. With `rebuild_tables=False` the model writes them all, which is slower and costs more. See [Tables inside plain page text](#tables-inside-plain-page-text).
- **Dense raw pages need our default 1,200-character chunks.** At 2,500, some answers passed the 8,192-token output limit, and those chunks were reported in `run.chunk_failures`.
- The right answers were worked out by plain rules from pages with clear year columns, so harder layouts are not covered. Row labels and the PDF table parsing step are not scored.

Script: [`run_sec_pages_bench.py`](benchmarks/run_sec_pages_bench.py). Every run: [columns intact](benchmarks/results/sec_pages_2026-12-23_grid.json), [raw text](benchmarks/results/sec_pages_2026-12-23_raw.json), [rebuilt tables](benchmarks/results/sec_pages_2026-12-23_raw_rebuilt.json), [low effort](benchmarks/results/sec_pages_2026-12-23_raw_low_effort.json).

### What a bigger table costs

`langextract` asks the model to write out every number. `analystai-extract` shows it the headers and three rows, then plain Python copies the rest, so the model cost stays flat.

| Table rows | Tokens the model writes: ours | `langextract` | Cost ratio (`openai/gpt-6-luna`) |
|---:|---:|---:|---:|
| 5 | 290 | 674 | 1.2x |
| 20 | 290 | 2,668 | 4.6x |
| 100 | 290 | 13,284 | 23x |
| 500 | 290 | 66,392 | 113x |

These are token counts from both libraries' real prompts with a stand-in model that always answers correctly, so you can reproduce them free, with no API key. They cover tables only: on prose there is no such saving, and on very small tables `langextract` can be cheaper.

See [`benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md`](benchmarks/PUBLIC_BENCHMARKS_SUMMARY.md) for reproduction commands and full benchmark notes, and [`CHANGELOG.md`](CHANGELOG.md) for what changed in each version.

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

Have a web page instead of a grid? See [Tables in web pages](#tables-in-web-pages).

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

## About 13%, over $1 billion, down $5 million

A figure often comes with a word that changes what it means. Two fields keep it:

| On the page | `value_numeric` | `precision` | `change` |
|---|---:|---|---|
| `approximately 13%` | 13 | `approximate` | |
| `over $1 billion` | 1 | `above` | |
| `up to 40 MW` | 40 | `at_most` | |
| `fell $5 million` | 5 | | `decrease` |
| `fell to $5 million` | 5 | | |

- `precision` is `approximate`, `above`, `below`, `at_least` or `at_most`. Empty means nothing was printed.
- `change` is `increase` or `decrease`, and only when the figure is the size of a change. The value stays as printed, so a fall of $5 million is `5` with `change="decrease"`, not `-5`.
- In tables, code reads the sign in the cell: `~13%`, `>60%`, `<1%`, `10+`.

On 24 invented test sentences, three runs with `openai/gpt-6-luna`, `precision` was right 71 of 72 times and `change` 72 of 72. Script: [`run_nuance_bench.py`](benchmarks/run_nuance_bench.py).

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

## Tables inside plain page text

PDF text loses table columns. By default, plain code looks for year columns in the page text and rebuilds the table. The model gets one short call to explain the columns, and code copies the numbers.

```python
run = await extract_pages(pages, client=client, packs=packs, rebuild_tables=False)  # let the model read everything
```

- Only tables with clear, different years as columns are rebuilt, and only rows with one number for each column. Everything else is read by the model as before.
- A table that cannot be read completely goes back to the model.
- These facts are named after their printed row label, not a name from the sector pack, and have `source.grounding_method == "table_cell"`.
- Checked without a model on 89 filing pages: code placed 4,816 of 4,963 numbers, all with the right sign and year. We also printed 576 tables from TAT-QA and FinQA as plain text in two layouts. No cell was given a wrong year.

Copied tables do not follow `extra_instructions`, so when you pass any, the model reads the tables too. Set `rebuild_tables=True` to copy them anyway. `find_text_tables(text)` returns the rebuilt tables on their own.

## Tables in web pages

`read_html_tables` turns the tables of an HTML page, such as an SEC filing, into `TableInput` for `extract_tables`. It makes no model call and no network call.

This step is optional. It runs [Tablextract](https://github.com/context-dot-dev/tablextract) by Context.dev (MIT), so it needs Node 22 or newer and one install. Only version 0.1.1 is accepted.

```bash
npm install --save-exact @context-dot-dev/tablextract@0.1.1
```

```python
from analystai_extract import read_html_tables

page = read_html_tables(html, source_label="10-K", node_folder=".")  # the folder where you ran npm install
run = await extract_tables(page.tables, client=client, packs=packs)
for table in page.doubtful:
    print(table.table_index, table.reasons, table.detail)
```

Tablextract does not say when it is unsure, so plain code compares each table with its source. Always look at the other lists too:

- `page.doubtful`: a figure is gone, a column of figures has no heading, or a year heading looks lost. Each entry has the reasons, the table as read, and its text for `extract_pages`.
- `page.layout_table_indexes`: tables used only to arrange the page.
- `page.left_out_lines`: printed lines without a value, such as `Commitments and contingencies (Note 8)`.

Missing Node, a missing install or another version raises `HtmlReaderError` with the command to run.

We checked it on 1,037 tables from annual and quarterly filings, using the hidden tags in each filing as the answer key:

| | Tables | Tagged amounts | Right amount, sign and year |
|---|---:|---:|---:|
| Passed | 1,019 | 25,296 | 25,202, 99.6% |
| Doubtful | 18 | 398 | 338, 84.9% |

- We looked at all 16 passed tables with a miss. Each was copied as printed: the page shows no year for those numbers, or another date than the tag.
- All 4 tables we know were read with wrong headings landed in `doubtful`. So did 12 with every scored amount right.
- Row names and segments were not scored. The checks were written while looking at the annual filings; the 203 quarterly tables came after.
- The full path, `read_html_tables` then `extract_tables` with Claude Haiku 5.5, ran once on 40 of the annual tables: 1,210 of 1,219 amounts came back with the right sign and year, in 9 seconds for about $0.014. No sign or year was wrong. The other 9 sit in rows without a printed name and are listed in `run.rejected_cells`. Metric names and units were not scored.
- PDFs are not covered. Use `extract_pages` for those.

## Cheaper and faster runs

Thinking models spend much of their output on hidden reasoning, about 45% on our raw filing pages. Lower it when you create the client:

```python
client = create_client("openrouter", "openai/gpt-6-luna", reasoning_effort="low")
```

In our tests `low` cut cost by about a third and time by 40% or more. On plain text it skipped a few more figures, which `recheck_skipped=True` recovered. Turning reasoning off completely lost about a quarter of the numbers on raw filing pages, so we do not recommend it for this model.

## Interactive Demo

A strict BYOK Gradio demo is included in [`hf_space/app.py`](hf_space/app.py). It never reads server environment variables and routes each key strictly to the selected provider.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
