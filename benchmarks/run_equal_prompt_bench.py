"""Equal-instructions comparison with `google/langextract`, on text-only pages and on text plus tables.

What is made equal:
- Instructions: `langextract` gets the finance pack's own instructions, metric list and worked example, our wording of
  the copying rules, and the same fields to fill in (metric, subject, period, unit, currency, qualifier, precision, change).
- Model, 2,500-character chunks unless --our-chunk-chars is given, 5 excerpts at a time, and the same 50 pinned TAT-QA excerpts.
- Scoring: one rule for both. A figure from running text may take its year and labels from the fields returned or
  from the sentence it sits in. A figure from a table must carry them in what the library returned.
- Order: engines alternate and never run at the same time. Each is repeated and every run is reported.

`wrong_year` looks at table figures whose text appears once in the table, under a header with one year. It counts
answers that name a different year. `no_year` counts answers that name none.

`table_signs` looks at cells printed as negative whose number appears once in the table: was the minus kept?
`text_figures_missed` counts the amounts, percentages and counted quantities in running text, listed by our own
`find_figures`, that no returned figure with a known place covers. The same rule is applied to every engine.
Our `needs_review` figures are never counted as found; the `..._with_review` numbers show what they would add.

Second tries: `analystai-extract+second-look` uses `recheck_skipped=True`. `langextract-2-passes` uses that library's
own `extraction_passes=2`.

Run:
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]==1.7.2" \
        python benchmarks/run_equal_prompt_bench.py --mode text --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import importlib.metadata
import json
import os
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import langextract as lx
from openai.resources.chat.completions import Completions

import ata_extract
import ata_extract.clients as ata_clients
from ata_extract import (
    ExtractionDomain,
    OpenAICompatibleStructuredClient,
    PageInput,
    extract_pages,
    extract_tables,
    find_figures,
    get_domain_packs,
)
from benchmarks.run_tatqa_50_tuple_bench import StrictGoldTuple, _build_strict_tuples
from benchmarks.run_tatqa_public_bench import TatqaCase, _load_tatqa_cases
from benchmarks.scoring import (
    TATQA_COMMIT,
    InstrumentedSemaphore,
    parse_strict_signed_number,
    strict_keywords_match,
    strict_value_matches,
    strict_year_matches,
)

WORKERS = 5
INPUT_PRICE, OUTPUT_PRICE = 0.10, 0.50  # USD per million tokens, openai/gpt-6-luna
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|\n+")


@dataclass(frozen=True)
class Item:
    """One returned figure in a shape both libraries can be scored on."""

    case: int
    text: str
    number: float | None
    period: str
    label: str
    from_table: bool
    spans: tuple[tuple[int, int], ...] = ()  # places in the running text, when known
    review: bool = False


class Usage:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = self.input = self.output = self.reasoning = 0

    def add(self, usage: dict[str, Any]) -> None:
        with self._lock:
            self.calls += 1
            self.input += int(usage.get("prompt_tokens") or 0)
            self.output += int(usage.get("completion_tokens") or 0)
            self.reasoning += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)


def _sentence(text: str, start: int) -> str:
    begin = 0
    for match in _SENTENCE_END_RE.finditer(text):
        if match.start() > start:
            return text[begin : match.start()]
        begin = match.end()
    return text[begin:]


def _langextract_prompt() -> tuple[str, list[Any]]:
    pack = get_domain_packs([ExtractionDomain.FINANCE])[0]
    prompt = (
        "You are a financial data extractor. Extract every financial figure, metric, percentage and currency amount.\n"
        "Rules:\n"
        "1. extraction_text MUST be copied character-for-character from the text. Never paraphrase, round or convert units.\n"
        "2. Only extract facts explicitly printed in the text, in order of appearance.\n"
        "3. Never average a printed range.\n"
        "4. Never extract numbers from rhetorical questions, hypotheticals or empty boilerplate.\n"
        "5. For tables, extract every numeric cell. metric is the exact row label and period is the exact column header.\n"
        "6. Copy the words that change a number's meaning into extraction_text: 'approximately 13%', 'decreased $352 million'. "
        "precision is approximate, above, below, at_least or at_most. change is increase or decrease, only for the size of a change.\n"
        "7. Brackets have two meanings. A result printed in brackets, such as 'net result (7.1)', is negative: copy it with its brackets. "
        "A conversion, an earlier year or a side note, such as 'CHF 20 million ($22 million)' or 'one tenant (31% of rent)', "
        "is not negative: copy the number without the brackets.\n"
        "Set these attributes when printed: metric, subject, period, unit, currency, qualifier, precision, change.\n\n"
        f"{pack.instructions}\nCanonical metrics: {', '.join(pack.canonical_metrics)}"
    )
    examples = [
        lx.data.ExampleData(
            text=shot.text,
            extractions=[
                lx.data.Extraction(
                    extraction_class="financial_metric",
                    extraction_text=e.verbatim_quote,
                    attributes={
                        k: str(v)
                        for k, v in (
                            ("metric", e.metric_or_field),
                            ("subject", e.subject),
                            ("period", e.period),
                            ("unit", e.unit),
                            ("currency", e.currency),
                            ("qualifier", e.qualifier.value),
                            ("precision", e.precision),
                            ("change", e.change),
                        )
                        if v
                    },
                )
                for e in shot.extractions
            ],
        )
        for shot in pack.examples
    ]
    return prompt, examples


def _langextract_table_example() -> Any:
    def _cell(text: str, metric: str, period: str) -> Any:
        return lx.data.Extraction(
            "financial_metric", text, attributes={"metric": metric, "period": period, "unit": "USD millions", "currency": "USD"}
        )

    return lx.data.ExampleData(
        text="Years Ended September 30 (USD millions) | 2019 | 2018\nFixed Price | $1,452.4 | $1,146.2\nOther loss | (14.2) | (3.1)",
        extractions=[
            _cell("$1,452.4", "Fixed Price", "2019"),
            _cell("$1,146.2", "Fixed Price", "2018"),
            _cell("(14.2)", "Other loss", "2019"),
            _cell("(3.1)", "Other loss", "2018"),
        ],
    )


def _run_langextract(cases: list[TatqaCase], args: argparse.Namespace, key: str, *, passes: int = 1, chunk_chars: int = 2_500, max_output: int = 8_192) -> tuple[list[Item], Usage, int, float]:
    usage, failures = Usage(), 0
    prompt, examples = _langextract_prompt()
    if args.mode == "mixed":
        examples.append(_langextract_table_example())
    model = lx.factory.create_model(
        lx.factory.ModelConfig(
            model_id=args.model,
            provider="OpenAILanguageModel",
            provider_kwargs={"api_key": key, "base_url": args.base_url, "max_output_tokens": max_output},
        )
    )
    original = Completions.create

    def _counted(self: Any, **kwargs: Any) -> Any:
        effort = "none" if args.no_reasoning else args.reasoning_effort
        if effort:
            kwargs["extra_body"] = {"reasoning": {"effort": effort}}
        reply = original(self, **kwargs)
        usage.add(reply.usage.model_dump() if reply.usage else {})
        return reply

    def _one(case: TatqaCase) -> list[Item] | None:
        text = case.prose_text if args.mode == "text" else case.plain_combined
        try:
            result = lx.extract(
                text_or_documents=text,
                prompt_description=prompt,
                examples=examples,
                model=model,
                fence_output=True,
                use_schema_constraints=False,
                max_char_buffer=chunk_chars,
                extraction_passes=passes,
                show_progress=False,
            )
        except Exception:  # noqa: BLE001 - a crash is counted, not hidden
            return None
        items = []
        for e in result.extractions or []:
            fields = e.attributes or {}
            start = e.char_interval.start_pos if e.char_interval else None
            in_prose = start is not None and start < len(case.prose_text)
            around = f" {_sentence(case.prose_text, start)}" if in_prose and start is not None else ""
            items.append(
                Item(
                    case.case_index,
                    str(e.extraction_text or ""),
                    None,
                    f"{fields.get('period', '')}{around}",
                    f"{fields.get('metric', '')} {fields.get('subject', '')} {e.extraction_text}{around}",
                    not in_prose,
                    ((start, e.char_interval.end_pos),) if in_prose else (),
                )
            )
        return items

    start = time.perf_counter()
    with patch.object(Completions, "create", _counted), concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        outputs = list(pool.map(_one, cases))
    elapsed = time.perf_counter() - start
    failures = sum(o is None for o in outputs)
    return [i for o in outputs if o for i in o], usage, failures, elapsed


def _run_ours(cases: list[TatqaCase], args: argparse.Namespace, key: str, *, second_look: bool = False, rebuild: bool = False) -> tuple[list[Item], Usage, int, float]:
    usage = Usage()
    client = OpenAICompatibleStructuredClient(
        api_key=key,
        model_id=args.model,
        base_url=f"{args.base_url}/chat/completions",
        disable_reasoning=args.no_reasoning,
        reasoning_effort=args.reasoning_effort,
        timeout_seconds=300,
    )
    original = ata_clients._post_json_sync

    def _counted(*a: Any, **k: Any) -> dict[str, Any]:
        reply = original(*a, **k)
        usage.add(reply.get("usage") or {})
        return reply

    packs = get_domain_packs([ExtractionDomain.FINANCE])
    by_case = {c.case_index: c for c in cases}
    pages = [PageInput(page_number=c.case_index, text=c.prose_text) for c in cases if c.prose_text]
    tables = [c.table for c in cases] if args.mode == "mixed" else []

    async def _both() -> tuple[Any, Any]:
        sem = InstrumentedSemaphore(WORKERS)
        return await asyncio.gather(
            extract_pages(pages, client=client, packs=packs, max_concurrency=WORKERS, min_page_chars=20, max_char_buffer=args.our_chunk_chars, semaphore=sem, recheck_skipped=second_look, rebuild_tables=rebuild),
            extract_tables(tables, client=client, packs=packs, max_concurrency=WORKERS, semaphore=sem),
        )

    start = time.perf_counter()
    with patch("ata_extract.clients._post_json_sync", _counted):
        prose, grid = asyncio.run(_both())
    elapsed = time.perf_counter() - start
    items = []
    found = [(f, (f.source,), False) for f in prose.facts] + [(i.fact, i.possible_sources, True) for i in prose.needs_review]
    for f, spots, review in found:
        around = _sentence(by_case[f.source.page_number].prose_text, f.source.char_start)
        items.append(
            Item(
                f.source.page_number,
                f.source.verbatim_quote,
                f.value_numeric,
                f"{f.period or ''} {around}",
                f"{f.metric_or_field} {f.subject or ''} {f.source.verbatim_quote} {around}",
                False,
                tuple((s.char_start, s.char_end) for s in spots),
                review,
            )
        )
    for f in grid.facts:
        items.append(
            Item(
                f.cell.page_number,
                f.cell.cell_text,
                f.value_numeric,
                f.period or f.cell.column_header,
                f"{f.metric_or_field} {f.cell.row_label} {f.subject or ''} {f.cell.cell_text}",
                True,
            )
        )
    return items, usage, len(prose.chunk_failures) + len(grid.failures), elapsed


def _bare(text: str) -> str:
    return re.sub(r"[\s$€£]", "", text)


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def _table_years(cases: list[TatqaCase], items: list[Item]) -> dict[str, int]:
    """Compare the year each table figure was given with the year printed in its column header."""
    expected: dict[tuple[int, str], str] = {}
    for c in cases:
        counts = Counter(_bare(cell) for row in c.table.rows for cell in row[1:] if re.search(r"\d", cell))
        for row in c.table.rows:
            for j, cell in enumerate(row[1:], start=1):
                years = set(_YEAR_RE.findall(c.table.headers[j])) if j < len(c.table.headers) else set()
                if counts[_bare(cell)] == 1 and len(years) == 1:
                    expected[c.case_index, _bare(cell)] = years.pop()
    tally = Counter[str]()
    for item in items:
        want = expected.get((item.case, _bare(item.text))) if item.from_table else None
        if want is not None:
            named = set(_YEAR_RE.findall(item.period))
            tally["right_year" if want in named else "wrong_year" if named else "no_year"] += 1
    return {k: tally[k] for k in ("right_year", "wrong_year", "no_year")}


def _table_signs(cases: list[TatqaCase], items: list[Item]) -> dict[str, int]:
    """For table cells printed as negative, count the answers that kept the minus and the ones that lost it."""
    negative: set[tuple[int, float]] = set()
    for c in cases:
        cells = [v for row in c.table.rows for cell in row[1:] if (v := parse_strict_signed_number(cell)) is not None]
        counts = Counter(abs(v) for v in cells)
        negative |= {(c.case_index, abs(v)) for v in cells if v < 0 and counts[abs(v)] == 1}
    tally, seen = Counter[str](), set()
    for item in items:
        value = item.number if item.number is not None else parse_strict_signed_number(item.text)
        if item.from_table and value is not None and (item.case, abs(value)) in negative:
            seen.add((item.case, abs(value)))
            tally["kept" if value < 0 else "lost"] += 1
    return {"negative_cells": len(negative), "kept": tally["kept"], "lost": tally["lost"], "not_returned": len(negative) - len(seen)}


def _missed_figures(cases: list[TatqaCase], items: list[Item]) -> int:
    """Count the figures in running text that no returned item covers by place and number."""
    missed = 0
    for c in cases:
        mine = [i for i in items if i.case == c.case_index]
        for figure in find_figures(c.prose_text):
            missed += not any(
                start < figure.char_end and end > figure.char_start and figure.value in _numbers(i.text)
                for i in mine
                for start, end in i.spans
            )
    return missed


def _score(cases: list[TatqaCase], gold: list[StrictGoldTuple], everything: list[Item], mode: str) -> dict[str, Any]:
    items = [i for i in everything if not i.review]
    answers = []
    for g in gold:
        same = [i for i in items if i.case == g.case_index and strict_value_matches(g.answer_text, i.text, i.number)]
        full: bool | None = None
        if g.expected_year and g.row_keywords:
            full = any(strict_year_matches(g.expected_year, i.period) and strict_keywords_match(g.row_keywords, i.label) for i in same)
        reviewed = any(i.review and i.case == g.case_index and strict_value_matches(g.answer_text, i.text, i.number) for i in everything)
        answers.append({"in_review": reviewed, "case": g.case_index, "gold": g.answer_text, "value": bool(same), "value_year_label": full})
    eligible = [a for a in answers if a["value_year_label"] is not None]
    report: dict[str, Any] = {
        "values_found": sum(a["value"] for a in answers),
        "values_total": len(answers),
        "value_year_label_right": sum(bool(a["value_year_label"]) for a in eligible),
        "value_year_label_total": len(eligible),
        "values_found_with_review": sum(a["value"] or a["in_review"] for a in answers),
        "figures_returned": len(items),
        "distinct_figures": len({(i.case, i.text, i.spans, i.from_table, i.period if i.from_table else "") for i in items}),
        "needs_review": len(everything) - len(items),
        "text_figures_total": sum(len(find_figures(c.prose_text)) for c in cases),
        "text_figures_missed": _missed_figures(cases, items),
        "text_figures_missed_with_review": _missed_figures(cases, everything),
    }
    if mode == "mixed":
        report["table_years"] = _table_years(cases, items)
        report["table_signs"] = _table_signs(cases, items)
    report["answers"] = answers
    return report


ENGINES: dict[str, Any] = {
    "analystai-extract": _run_ours,
    "langextract": _run_langextract,
    "analystai-extract+second-look": partial(_run_ours, second_look=True),
    "langextract-2-passes": partial(_run_langextract, passes=2),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("text", "mixed"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--our-chunk-chars", type=int, default=2_500, help="1200 is the library default")
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--reasoning-effort", help="how much the model thinks first, e.g. low; sent for both libraries")
    parser.add_argument("--only", choices=ENGINES, nargs="+", help="run only these engines")
    parser.add_argument("--items", type=Path, help="append every returned figure here, so runs can be rescored")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    key = os.environ["OPENROUTER_API_KEY"] if "openrouter.ai" in args.base_url else "local"

    cases = _load_tatqa_cases(limit=args.limit)
    kinds = [(c, span) for c in cases for span in c.gold_spans]
    if args.mode == "text":
        only_text = {(c.case_index, span[1], span[2]) for c, span in kinds if span[0] == "text"}
        gold = [g for g in _build_strict_tuples(cases) if (g.case_index, g.answer_text, g.question) in only_text]
    else:
        gold = _build_strict_tuples(cases)

    out = args.out or Path(__file__).resolve().parent / "results" / f"equal_prompt_{args.mode}.json"
    runs: list[dict[str, Any]] = []
    for repeat in range(1, args.repeats + 1):
        engines = [(n, run) for n, run in ENGINES.items() if (n in args.only if args.only else True)]
        for name, run in engines if repeat % 2 else reversed(engines):
            items, usage, failures, elapsed = run(cases, args, key)
            row = {
                "engine": name,
                "repeat": repeat,
                "seconds": round(elapsed, 1),
                "calls": usage.calls,
                "input_tokens": usage.input,
                "output_tokens": usage.output,
                "of_which_reasoning": usage.reasoning,
                "cost_usd_at_luna_prices": round((usage.input * INPUT_PRICE + usage.output * OUTPUT_PRICE) / 1e6, 5),
                "failures": failures,
                **_score(cases, gold, items, args.mode),
            }
            runs.append(row)
            if args.items:
                with args.items.open("a", encoding="utf-8") as handle:
                    handle.writelines(json.dumps({"engine": name, "repeat": repeat, **asdict(i)}) + "\n" for i in items)
            print(json.dumps({k: v for k, v in row.items() if k != "answers"}), flush=True)
            report = {
                "mode": args.mode,
                "reasoning_effort": "none" if args.no_reasoning else args.reasoning_effort or "model default",
                "model": args.model,
                "excerpts": len(cases),
                "dataset_commit": TATQA_COMMIT,
                "workers": WORKERS,
                "max_chunk_characters": {"analystai-extract": args.our_chunk_chars, "langextract": 2_500},
                "versions": {"analystai-extract": ata_extract.__version__, "langextract": importlib.metadata.version("langextract")},
                "runs": runs,
            }
            if failures > len(cases) // 5:
                raise SystemExit(f"Stopping: {failures} failures in one run, so the numbers would not mean anything.")
            out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
