# Changelog

## 0.5.0

- `read_html_tables` reads the tables of a web page into `TableInput`, with no model call. Optional: it needs Node 22 and `@context-dot-dev/tablextract` 0.1.1, and nothing changes if you do not use it. Tables that fail a check go to `doubtful` with the reasons. On 40 tables from annual filings, `read_html_tables` then `extract_tables` with Claude Haiku 5.5 returned 1,210 of 1,219 amounts with the right sign and year.

## 0.4.0

**Faster and cheaper on filing pages**
- `extract_pages` now finds tables with clear year columns inside raw page text. The model explains the columns once and code copies the numbers. On 30 SEC pages: 1,679 of 1,680 numbers right, up from 1,605, at $0.047 instead of $0.160 and in 112 seconds instead of 343. Switch it off with `rebuild_tables=False`.
- `reasoning_effort="low"` on OpenAI-compatible clients makes thinking models think less.

**Nothing goes missing quietly**
- `run.needs_review`: figures that are on the page but whose place or sign is unclear.
- `run.skipped_figures`: printed figures the model never returned. `recheck_skipped=True` asks about them once more.

**More meaning kept**
- `precision` keeps words such as "approximately" and "over". `change` keeps "increased" and "decreased".
- Conversions in brackets, such as `3.0 million Euro ($3.4 million)`, are no longer mistaken for negative figures.
- Figures split by line breaks or special spaces, and numbers written as words, are now found.

**Sectors you can edit**
- Each sector asks only its own questions and is one TOML file. Use `load_pack`, `save_pack`, `DomainPack.extend` and `DomainPack.without`.

**Check when upgrading from 0.3.0**
- Numbers copied from a table in page text are named after the printed row, such as `net_sales`, not after a name from the sector pack. If you rely on pack names, set `rebuild_tables=False`.
- Copied tables do not follow `extra_instructions`. When you pass any, the model reads the tables too, unless you set `rebuild_tables=True`.
- A figure printed more than once, with no sign of which one is meant, is now in `run.needs_review` instead of `run.rejected`.
- "Fell $5 million" is now `5` with `change="decrease"`.
- A value outside a sector's lists is rejected with the reason `value_not_in_pack`.
- The modules `ata_extract.domains.finance` and the other sectors are now TOML files. Import `FINANCE_PACK` and the rest from `analystai_extract`.

Earlier versions: see the [GitHub releases](https://github.com/analystai-hq/analystai-extract/releases).
