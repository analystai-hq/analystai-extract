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
| `ata-extract` (`claude-haiku-5-5`) | 5 | **101/108 (93.5%)** | **55/86 (64.0%)** | 1,293/1,293 (100.0%) | 49 / 20 | 0 | see note | 75.33s (1.51s) | $0.000933 |
| `ata-extract` (`deepseek-v4.1-flash` no-think) | 5 | **98/108 (90.7%)** | **51/86 (59.3%)** | 1,317/1,317 (100.0%) | 76 / 20 | 0 | see note | 62.42s (1.25s) | $0.000747 |
| `ata-extract` (`openai/gpt-6-luna`) | 5 | **104/108 (96.3%)** | **51/86 (59.3%)** | 1,338/1,338 (100.0%) | 30 / 20 | 0 | see note | 202.61s (4.05s) | $0.001771 |
| `google/langextract` (`openai/gpt-6-luna`) | 5 | 90/108 (83.3%) | 35/86 (40.7%) | 1,267/1,269 (99.8%) | N/A | 0 | 10 | 148.50s (2.97s) | N/A |
| *No-model deterministic grid baseline (tables only)* | *N/A* | *76/108 (70.4%)* | *44/86 (51.2%)* | *N/A* | *N/A* | *0* | *N/A* | *<0.1s* | *$0.000000* |

**Omitted chunks:** for `langextract` this is the number of warnings it logs when it leaves out a chunk it cannot parse (its default; `suppress_parse_errors=False` raises instead). `analystai-extract` was not measured this way: failed chunks and tables appear under Errors. In the committed JSON from this run, the field `silent_chunk_drops` holds the `langextract` warning count, and its `0` for the other engines was a fixed value, not a measurement. The scripts now write `omitted_chunks_logged` for `langextract` only.

**Version:** these runs predate 0.2.1. Since 0.2.1, table rows with a blank label are also recorded in `rejected_cells`, so a rerun can show a higher cell count there.

**Not committed:** the JSON files hold run totals, not per-answer outputs.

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
