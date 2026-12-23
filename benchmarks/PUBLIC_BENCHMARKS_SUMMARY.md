# Public Benchmarks Summary

All published numbers below come from committed JSON run totals in [`benchmarks/results/`](results/) using pinned upstream dataset commits, sequential per-engine execution (zero shared-quota HTTP 429 contamination), shared 5-worker concurrency (`InstrumentedSemaphore(5)`), strict signed numeric scoring ([`benchmarks/scoring.py`](scoring.py)), and independent coordinate re-verification.

## 1. 50-Excerpt TAT-QA Head-to-Head (`tatqa_50_tuple_latest.json`), superseded

> **Do not quote this section as the comparison with `langextract`.** It gave `langextract` a short prompt with one example, and the scorer of that day rejected some correct answers, such as `2.5 years` for `approximately 2.5 years`. Section 4 replaces it. The numbers stay here as a record.

- **Dataset:** [`NExTplusplus/TAT-QA`](https://github.com/NExTplusplus/TAT-QA) `dataset_raw/tatqa_dataset_dev.json`, pinned at commit `870accc41953dcde885aabeb963d94aabdc0fbc3`.
- **Selection criteria:** First 50 qualifying excerpts (table with >= 4 rows and >= 3 columns, and >= 2 single-span numeric gold answers). Total: 108 non-year numeric gold spans; 86 gold tuples containing both a 4-digit year and grounded row keywords.
- **Scorer rules:**
  - `strict_signed_value_recall`: exact signed float equality (`abs_tol=1e-6`, no `abs()` sign-ignoring, no substring partial-number matches).
  - `strict_tuple_recall`: exact signed value + exact 4-digit year + all grounded row keywords (evaluated only on the 86 eligible tuples; missing years or keywords never auto-pass).
  - `verified_spans`: independent re-check of `page_text[char_start:char_end] == verbatim_quote` and `table.rows[row_index][col_index].strip() == cell_text`.
- **Command:**
  ```bash
  PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]" python benchmarks/run_tatqa_50_tuple_bench.py
  ```
- **Run totals:** [`benchmarks/results/tatqa_50_tuple_latest.json`](results/tatqa_50_tuple_latest.json)

| Engine + Model (5 workers, sequential) | Max In-Flight | Strict Signed Value Recall | Strict Tuple Recall | Verified Spans | Rejected (Prose / Cells) | Errors | Chunks Omitted (logged) | Elapsed (s/excerpt) | Est. Cost / Excerpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ata-extract` (`deepseek-v4.1-flash` no-think) | 5 | **96/108 (88.9%)** | **53/86 (61.6%)** | 1,318/1,318 (100.0%) | 63 / 72 | 1 | see note | 67.43s (1.35s) | $0.000810 |
| `ata-extract` (`openai/gpt-6-luna`) | 5 | **103/108 (95.4%)** | **52/86 (60.5%)** | 1,343/1,343 (100.0%) | 27 / 72 | 0 | see note | 194.53s (3.89s) | $0.001814 |
| `google/langextract` 1.7.2 (`openai/gpt-6-luna`) | 5 | 89/108 (82.4%) | 25/86 (29.1%) | 1,269/1,272 (99.8%) | N/A | 0 | 8 | 124.06s (2.48s) | N/A |
| *No-model deterministic grid baseline (tables only)* | *N/A* | *76/108 (70.4%)* | *44/86 (51.2%)* | *N/A* | *N/A* | *0* | *N/A* | *<0.1s* | *$0.000000* |

**Omitted chunks:** for `langextract` this is the number of warnings it logs when it leaves out a chunk it cannot parse (its default; `suppress_parse_errors=False` raises instead). `analystai-extract` was not measured this way: failed chunks and tables appear under Errors.

**Version:** run on 2026-12-22 with library 0.2.1. Since 0.2.1, table rows with a blank label are also recorded in `rejected_cells`, which is why that count rose from 20 to 72.

**Earlier run (before 0.2.1), kept for comparison:** [`tatqa_50_tuple_before_0.2.1.json`](results/tatqa_50_tuple_before_0.2.1.json). In that file, `silent_chunk_drops` holds the `langextract` warning count, and its `0` for the other engines was a fixed value, not a measurement.

| Engine + Model | Signed values, earlier | Signed values, latest | Tuples, earlier | Tuples, latest |
|---|---:|---:|---:|---:|
| `ata-extract` (`openai/gpt-6-luna`) | 104/108 | 103/108 | 51/86 | 52/86 |
| `google/langextract` (`openai/gpt-6-luna`) | 90/108 | 89/108 | 35/86 | 25/86 |
| `ata-extract` (`deepseek-v4.1-flash` no-think) | 98/108 | 96/108 | 51/86 | 53/86 |
| `ata-extract` (`claude-haiku-5-5`) | 101/108 | not rerun | 55/86 | not rerun |

**Per-answer record:** the latest JSON marks each gold answer as hit or miss for every engine. The model outputs themselves are not committed.

## 2. 10-Excerpt TAT-QA Smoke Run (`tatqa_public_latest.json`)

- **Dataset:** First 10 qualifying TAT-QA excerpts (`870accc4`, 26 numeric spans: 23 table, 3 prose).
- **Command:**
  ```bash
  PYTHONPATH=.:src uv run --with pydantic python benchmarks/run_tatqa_public_bench.py
  ```
- **Run totals:** [`benchmarks/results/tatqa_public_latest.json`](results/tatqa_public_latest.json)
- **Result (`claude-haiku-5-5`, 5 shared workers, `max_in_flight=5`):** `21/26 (80.8%)` strict signed value recall (`20/23` table, `1/3` prose), `266/266` verified spans, `4` rejected prose candidates, `13` rejected table cells, `0` errors, `13.18s` (`1.32s/excerpt`).

## 3. Table Cost by Size (`table_cost.json`), free, no API key

Both libraries run their real code on one invented income statement with three year columns. A stand-in model replaces the network call and always answers correctly in each library's own format, so this measures only how much text each design sends and asks the model to write. It does not measure accuracy, speed, retries or hidden reasoning tokens.

```bash
PYTHONPATH=.:src uv run --with pydantic --with tiktoken --with "langextract[openai]==1.7.2" python benchmarks/run_table_cost_bench.py
```

`langextract` runs at its default 1,000-character chunks. Prices are for `openai/gpt-6-luna`: $0.10 in and $0.50 out per million tokens.

| Table rows | Numbers | Ours: tokens in / out | `langextract`: tokens in / out | Ours: cost | `langextract`: cost | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 15 | 1,658 / 290 | 394 / 674 | $0.0003 | $0.0004 | 1.2x |
| 20 | 60 | 1,658 / 290 | 1,037 / 2,668 | $0.0003 | $0.0014 | 4.6x |
| 100 | 300 | 1,658 / 290 | 4,157 / 13,284 | $0.0003 | $0.0071 | 23x |
| 500 | 1,500 | 1,658 / 290 | 20,221 / 66,392 | $0.0003 | $0.0352 | 113x |

- **Why:** `langextract` asks the model to write every number with its labels, about 44 tokens each. `analystai-extract` asks for one description of the columns, then copies the cells in Python. Output tokens cost more than input tokens.
- **Where we lose:** our prompt is longer, 1,658 tokens against 394 on the smallest table. On a table of only a few numbers `langextract` is cheaper, and on prose this advantage does not exist.
- **Chunks lose the headers:** at 500 rows, 27 of the 28 `langextract` calls do not contain the column headers. Its `context_window_chars` option passes on the end of the previous chunk, not the header row. The stand-in answers correctly anyway, which favors `langextract`.
- **Numbers cut in half:** at 2,500-character chunks, the split fell inside a number, for example `(1,132.` and `4)`. That happened to 1 of 150 numbers at 50 rows and 2 of 1,500 at 500 rows.
- **Prompt caching:** between two different tables, the first 1,470 of our 1,658 prompt tokens are identical, which is above the 1,024-token minimum for automatic caching on recent OpenAI models. With one short example, `langextract` repeats 230. Longer examples would raise that. The costs above assume no caching for either library, and we have not measured the saving on live calls.
- **Check against a real model:** see the next section.

### Same table on a local model (`table_local_30_rows.json`)

One invented income statement, `qwen3:14b` in Ollama, every cell checked for row label, year and signed value. Free, run with [`run_table_local_bench.py`](run_table_local_bench.py).

| Table | `langextract` chunk size | Ours: right | `langextract`: right | Ours: tokens written, time | `langextract`: tokens written, time |
|---|---:|---:|---:|---:|---:|
| 20 rows, 60 numbers | 2,500 characters | 60/60 | 60/60 | 367, 52.5 s | 2,686, 221.7 s |
| 30 rows, 90 numbers | 1,000 characters (default) | 90/90 | 57/90 | 367, 34.6 s | 3,763, 358.7 s |

On the 30-row table `langextract` found 89 of the 90 numbers, but labelled 32 of them 2019, 2018 or 2017. The table covers 2025, 2024 and 2023. The default chunk size splits it in two and the second chunk has no header row; 2019 and 2018 are the years in the prompt example. A chunk size large enough for the whole table avoids the split. Two runs of the 30-row table gave the same scores. This is one table and one small model, so read it as an illustration of the header problem, not as an accuracy rate.

## 4. Equal Instructions (`run_equal_prompt_bench.py`)

Both libraries get the finance pack's instructions, metric list and worked example, the same model and the same chunk size, and are scored by one rule: a figure from running text may take its year and labels from the returned fields or its own sentence, and a figure from a table must carry them in what was returned.

**Latest: 2026-12-23**, three runs, pre-release 0.4.0 code at commit `58ecc53`. Averages are in the README. Each run:

| Text plus tables | Values, of 108 | Value, year and label, of 86 | Right table years, of 646 | Seconds | Cost |
|---|---:|---:|---:|---:|---:|
| `analystai-extract` | 107, 107, 106 | 63, 65, 64 | 630, 630, 630 | 162, 162, 154 | $0.070, $0.073, $0.072 |
| with `recheck_skipped=True` | 107, 107, 107 | 64, 66, 63 | 630, 630, 630 | 171, 168, 152 | $0.075, $0.074, $0.073 |
| `langextract` 1.7.2 | 106, 106, 106 | 54, 57, 46 | 481, 427, 397 | 161, 163, 135 | $0.086, $0.090, $0.087 |

| Text only | Values, of 30 | Printed figures with no exact answer, of 335 | Same, counting `needs_review` | Seconds | Cost |
|---|---:|---:|---:|---:|---:|
| `analystai-extract` | 28, 29, 29 | 18, 15, 14 | 12, 14, 7 | 130, 120, 112 | $0.053, $0.052, $0.051 |
| with `recheck_skipped=True` | 28, 28, 28 | 10, 7, 10 | 1, 0, 1 | 118, 123, 120 | $0.051, $0.055, $0.055 |
| `langextract` 1.7.2 | 28, 28, 28 | 7, 6, 4 | 7, 6, 4 | 77, 74, 71 | $0.042, $0.040, $0.040 |
| `langextract`, `extraction_passes=2` | 28, 28, 28 | 5, 4, 4 | 5, 4, 4 | 156, 160, 134 | $0.081, $0.082, $0.079 |

| Text only, both with `reasoning_effort="low"` | Values, of 30 | Printed figures with no exact answer, of 335 | Same, counting `needs_review` | Seconds | Cost |
|---|---:|---:|---:|---:|---:|
| `analystai-extract` | 29, 28, 28 | 21, 22, 23 | 11, 14, 14 | 67, 66, 65 | $0.035, $0.034, $0.035 |
| with `recheck_skipped=True` | 28, 28, 28 | 9, 12, 9 | 1, 2, 1 | 70, 69, 74 | $0.037, $0.038, $0.038 |
| `langextract` 1.7.2 | 28, 27, 28 | 6, 5, 4 | 6, 5, 4 | 56, 49, 50 | $0.028, $0.028, $0.029 |

- The text and the text-plus-tables jobs ran at the same time, so compare seconds inside one table only.
- `langextract` got one extra worked example, for tables, in the text-plus-tables runs.
- Files: `equal_prompt_2026-12-23_mixed.json`, `equal_prompt_2026-12-23_text.json`, `equal_prompt_2026-12-23_text_low_effort.json`.
- Older runs, on 0.3.0 with the earlier scorer: `equal_prompt_mixed.json`, `equal_prompt_text.json` and the two `_our_default_chunks` files. Do not compare them directly with the latest run.

Not measured: whether extra figures and labels are correct, beyond table years and signs. The 108 known answers contain no negative numbers; signs are checked on 140 negative table cells instead.

## 5. Real SEC Filing Pages (`run_sec_pages_bench.py`)

30 full statement pages from FinanceBench, 1,680 numbers. A number is right when its size, sign and year are right. Two runs each on 2026-12-23, `openai/gpt-6-luna`, 5 workers. Each run:

| Raw page text | Right, of 1,680 | Returned without a year | Seconds | Cost |
|---|---:|---:|---:|---:|
| `analystai-extract`, default | 1,678, 1,680 | 0, 0 | 114, 110 | $0.048, $0.046 |
| with `rebuild_tables=False` | 1,624, 1,586 | 0, 0 | 342, 343 | $0.160, $0.160 |
| with `rebuild_tables=False, recheck_skipped=True` | 1,675, 1,626 | 0, 0 | 363, 384 | $0.173, $0.180 |
| `langextract`, whole page in one call | 1,363, 919 | 317, 761 | 182, 177 | $0.096, $0.093 |
| `langextract`, 2,500-character chunks | 1,057, 1,170 | 563, 449 | 174, 189 | $0.099, $0.103 |
| `langextract`, 1,200-character chunks | 853, 697 | 824, 978 | 133, 136 | $0.113, $0.112 |
| **Both with `reasoning_effort="low"`** | | | | |
| `analystai-extract`, default | 1,680, 1,678 | 0, 0 | 64, 68 | $0.030, $0.030 |
| `langextract`, whole page in one call | 1,093, 1,134 | 587, 540 | 107, 100 | $0.069, $0.065 |

| Table with its columns intact | Right, of 1,680 | Returned without a year | Seconds | Cost |
|---|---:|---:|---:|---:|
| `analystai-extract`, `extract_tables` | 1,680, 1,680 | 0, 0 | 20, 21 | $0.010, $0.010 |
| `langextract`, whole page in one call | 1,592, 1,523 | 84, 157 | 107, 111 | $0.058, $0.059 |
| `langextract`, 2,500-character chunks | 1,051, 1,248 | 579, 432 | 99, 101 | $0.056, $0.058 |

- `langextract` with the whole page in one call varies a lot between runs, 1,363 against 919.
- The runs were made two to four at a time, so seconds may be slightly high.
- Every page has clear year columns, which is what `rebuild_tables` needs. Harder layouts are not covered, and row labels are not scored.
- In the files, `ours` is `rebuild_tables=False` and `ours+rebuilt-tables` is the default.
- Files: `sec_pages_2026-12-23_grid.json`, `sec_pages_2026-12-23_raw.json`, `sec_pages_2026-12-23_raw_rebuilt.json`, `sec_pages_2026-12-23_raw_low_effort.json`.

## 6. Additional Reproducible Benchmark Scripts

The following scripts are also pinned to immutable upstream dataset commits, use strict signed scoring from [`benchmarks/scoring.py`](scoring.py), and enforce shared 5-worker concurrency:

- [`benchmarks/run_finqa_public_bench.py`](run_finqa_public_bench.py): S&P 500 SEC 10-K excerpts from `czyssrs/FinQA` (pinned commit `0f16e286`).
- [`benchmarks/run_financebench_public_bench.py`](run_financebench_public_bench.py): Full SEC 10-K/10-Q pages from `patronus-ai/financebench` (pinned commit `cc39aeb4`).
- [`benchmarks/run_financebench_raw_pdf_bench.py`](run_financebench_raw_pdf_bench.py): Raw SEC 10-K PDFs parsed with `pdfplumber` using exact upstream `evidence_page_num` (no answer-informed page selection; retains all attempted PDFs in the denominator, including download failures and zero-table pages).
