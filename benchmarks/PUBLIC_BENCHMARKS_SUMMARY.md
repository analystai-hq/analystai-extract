# Public Benchmarks Summary

All published numbers below come from committed JSON run totals in [`benchmarks/results/`](results/) using pinned upstream dataset commits, sequential per-engine execution (zero shared-quota HTTP 429 contamination), shared 5-worker concurrency (`InstrumentedSemaphore(5)`), strict signed numeric scoring ([`benchmarks/scoring.py`](scoring.py)), and independent coordinate re-verification.

## 1. 50-Excerpt TAT-QA Head-to-Head (`tatqa_50_tuple_latest.json`)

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

## 3. Additional Reproducible Benchmark Scripts

The following scripts are also pinned to immutable upstream dataset commits, use strict signed scoring from [`benchmarks/scoring.py`](scoring.py), and enforce shared 5-worker concurrency:

- [`benchmarks/run_finqa_public_bench.py`](run_finqa_public_bench.py): S&P 500 SEC 10-K excerpts from `czyssrs/FinQA` (pinned commit `0f16e286`).
- [`benchmarks/run_financebench_public_bench.py`](run_financebench_public_bench.py): Full SEC 10-K/10-Q pages from `patronus-ai/financebench` (pinned commit `cc39aeb4`).
- [`benchmarks/run_financebench_raw_pdf_bench.py`](run_financebench_raw_pdf_bench.py): Raw SEC 10-K PDFs parsed with `pdfplumber` using exact upstream `evidence_page_num` (no answer-informed page selection; retains all attempted PDFs in the denominator, including download failures and zero-table pages).
