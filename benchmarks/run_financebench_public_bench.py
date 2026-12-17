"""Public FinanceBench Benchmark (Patronus AI): `ata-extract` vs. `google/langextract`.

Uses real, unedited full-page SEC 10-K/10-Q filings (`evidence_text_full_page`) from
`patronus-ai/financebench` (`financebench_open_source.jsonl`), filtering for direct
numeric extraction questions whose ground-truth number is printed verbatim on the SEC page.

Runs:
  - `ata-extract` (`claude-haiku-5-5`, `gemini-3.1-flash-lite`, `deepseek-v4.1-flash` no-think, `openai/gpt-6-luna`)
  - `google/langextract` (`openai/gpt-6-luna`) on the exact same full SEC 10-K pages

Run:
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]" python benchmarks/run_financebench_public_bench.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ata_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    PageInput,
    extract_pages,
    get_domain_packs,
)
from benchmarks.scoring import (
    FINANCEBENCH_COMMIT,
    InstrumentedSemaphore,
    parse_strict_signed_number,
    verify_ata_coordinates,
)

FB_URL = f"https://raw.githubusercontent.com/patronus-ai/financebench/{FINANCEBENCH_COMMIT}/data/financebench_open_source.jsonl"
FB_CACHE = Path("/tmp/financebench_pinned.jsonl")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class FinanceBenchCase:
    case_index: int
    fb_id: str
    company: str
    doc_name: str
    page_num: int
    question: str
    gold_answer: str
    gold_number: float
    full_page_text: str


def _extract_first_number(text: str) -> float | None:
    cleaned = text.strip()
    is_neg = cleaned.startswith(("(", "-"))
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    val = float(match.group(0).replace(",", ""))
    return -abs(val) if is_neg else val


def _number_appears_on_page(val: float, page_text: str) -> bool:
    """Verify the ground-truth answer number is actually printed on the SEC page (not derived)."""
    abs_v = abs(val)
    for m in _NUM_RE.finditer(page_text):
        p = float(m.group(0).replace(",", ""))
        if abs(p - abs_v) < 0.05 or (abs_v >= 10 and abs(p - round(abs_v)) < 0.05):
            return True
    return False


def _load_financebench_cases(limit: int = 15) -> list[FinanceBenchCase]:
    if not FB_CACHE.exists():
        req = urllib.request.Request(FB_URL, headers={"User-Agent": "ata-extract-bench"})
        FB_CACHE.write_text(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"), encoding="utf-8")

    rows = [json.loads(line) for line in FB_CACHE.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases: list[FinanceBenchCase] = []
    seen_pages: set[tuple[str, int]] = set()

    for row in rows:
        if row.get("question_type") != "metrics-generated":
            continue
        ans = str(row.get("answer") or "").strip()
        # Require a direct numeric/currency/percentage answer (skip prose sentences like "In FY2022...")
        if len(ans) > 25 or not re.match(r"^[($€£\-+]?\s*\d", ans):
            continue
        val = _extract_first_number(ans)
        if val is None or abs(val) < 1.0 or (1990 <= abs(val) <= 2030 and ans.isdigit()):
            continue
        ev_list = row.get("evidence") or []
        if not ev_list:
            continue
        ev0 = ev_list[0]
        full_page = str(ev0.get("evidence_text_full_page") or "").strip()
        doc_name = str(row.get("doc_name") or "")
        page_num = int(ev0.get("evidence_page_num") or 1)
        if len(full_page) < 400 or (doc_name, page_num) in seen_pages:
            continue
        if not _number_appears_on_page(val, full_page):
            continue

        seen_pages.add((doc_name, page_num))
        cases.append(
            FinanceBenchCase(
                case_index=len(cases) + 1,
                fb_id=str(row.get("financebench_id") or ""),
                company=str(row.get("company") or ""),
                doc_name=doc_name,
                page_num=page_num,
                question=str(row.get("question") or ""),
                gold_answer=ans,
                gold_number=val,
                full_page_text=full_page,
            )
        )
        if len(cases) >= limit:
            break
    return cases


def _value_matches(gold_val: float, cand_text: str, cand_num: float | None = None) -> bool:
    """Strict signed numeric equality (never ignores sign; no loose tolerance)."""
    if cand_num is not None and math.isclose(cand_num, gold_val, rel_tol=0.0, abs_tol=1e-6):
        return True
    parsed = parse_strict_signed_number(cand_text)
    return bool(parsed is not None and math.isclose(parsed, gold_val, rel_tol=0.0, abs_tol=1e-6))


class _AbslTrap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Skipping chunk" in msg or "omitted" in msg or "parse error" in msg:
            self.messages.append(msg)


def _run_langextract_fb(cases: list[FinanceBenchCase], model_id: str, or_key: str) -> dict[str, Any]:
    import langextract as lx

    prompt = (
        "Extract every key financial statement figure (revenue, capex, cash flows, EBITDA, operating income, "
        "net income, total assets, debt, dividends, margins) verbatim from this SEC 10-K/10-Q filing page. "
        "Copy extraction_text character-for-character."
    )
    examples = [
        lx.data.ExampleData(
            text="Consolidated Statements of Cash Flows (in millions)\nPurchases of property, plant and equipment: $1,577 (2018) | $1,373 (2017)",
            extractions=[
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,577", attributes={"metric": "capex", "period": "2018"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,373", attributes={"metric": "capex", "period": "2017"}),
            ],
        )
    ]
    model = lx.factory.create_model(
        lx.factory.ModelConfig(
            model_id=model_id,
            provider="OpenAILanguageModel",
            provider_kwargs={
                "api_key": or_key,
                "base_url": "https://openrouter.ai/api/v1",
                "max_output_tokens": 8192,
            },
        )
    )
    trap = _AbslTrap()
    logging.getLogger("absl").addHandler(trap)

    t0 = time.perf_counter()
    hits = 0
    total_exts = 0
    exact_exts = 0
    errors = 0

    for c in cases:
        try:
            res = lx.extract(
                text_or_documents=c.full_page_text,
                prompt_description=prompt,
                examples=examples,
                model=model,
                fence_output=True,
                use_schema_constraints=False,
                max_char_buffer=1_800,
                show_progress=False,
            )
            exts = list(res.extractions or [])
        except Exception:  # noqa: BLE001 - benchmark records crash explicitly
            errors += 1
            exts = []

        for e in exts:
            total_exts += 1
            iv = e.char_interval
            if iv and iv.start_pos is not None and iv.end_pos is not None and c.full_page_text[iv.start_pos : iv.end_pos] == e.extraction_text:
                exact_exts += 1

        if any(_value_matches(c.gold_number, str(e.extraction_text or "")) for e in exts):
            hits += 1

    elapsed = time.perf_counter() - t0
    logging.getLogger("absl").removeHandler(trap)
    return {
        "engine": f"google/langextract ({model_id})",
        "cases": len(cases),
        "elapsed_s": round(elapsed, 2),
        "sec_per_page": round(elapsed / len(cases), 2),
        "gold_recall": f"{hits}/{len(cases)} ({hits / len(cases) * 100:.1f}%)",
        "exact_grounding": f"{exact_exts}/{total_exts}",
        "errors": errors,
        "silent_chunk_drops": len(trap.messages),
    }


async def _run_ata_fb(
    cases: list[FinanceBenchCase],
    label: str,
    client: Any,
    in_price: float,
    out_price: float,
) -> dict[str, Any]:
    packs = get_domain_packs([ExtractionDomain.FINANCE])
    pages = [
        PageInput(page_number=c.case_index, source_label=f"{c.doc_name} p.{c.page_num}", text=c.full_page_text)
        for c in cases
    ]

    shared_sem = InstrumentedSemaphore(5)
    t0 = time.perf_counter()
    run = await extract_pages(
        pages,
        client=client,
        packs=packs,
        document_id="financebench-15p",
        max_char_buffer=1_800,
        max_concurrency=5,
        extraction_passes=1,
        semaphore=shared_sem,
        extra_instructions=(
            "These are full SEC 10-K/10-Q financial statement pages (Income Statement, Balance Sheet, Cash Flows). "
            "Extract key line-item figures (revenues, operating income, net income, capex/purchases of PP&E, "
            "cash flows, total assets, total debt, cash, inventories, dividends) with exact verbatim quotes and periods."
        ),
    )
    elapsed = time.perf_counter() - t0

    hits = 0
    for c in cases:
        pf = [f for f in run.facts if f.source.page_number == c.case_index]
        if any(_value_matches(c.gold_number, f.source.verbatim_quote, f.value_numeric) for f in pf):
            hits += 1

    verified_spans, total_emitted = verify_ata_coordinates(
        prose_facts=run.facts,
        table_facts=(),
        pages_by_num={p.page_number: p.text for p in pages},
        tables_by_key={},
    )
    est_cost = (client.input_tokens_total / 1_000_000) * in_price + (client.output_tokens_total / 1_000_000) * out_price
    return {
        "engine": f"ata-extract ({label}, 5 workers)",
        "dataset_commit": FINANCEBENCH_COMMIT,
        "cases": len(cases),
        "max_in_flight": shared_sem.max_in_flight,
        "elapsed_s": round(elapsed, 2),
        "sec_per_page": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{hits}/{len(cases)} ({hits / max(len(cases), 1) * 100:.1f}%)",
        "verified_spans": f"{verified_spans}/{total_emitted}",
        "rejected_candidates": len(run.rejected),
        "errors": len(run.chunk_failures),
        "silent_chunk_drops": 0,
        "est_cost_usd": round(est_cost, 5),
        "cost_per_page_usd": round(est_cost / len(cases), 6),
    }


async def main() -> None:
    cases = _load_financebench_cases(limit=15)
    print(f"Loaded {len(cases)} pinned FinanceBench SEC 10-K/10-Q pages ({sum(len(c.full_page_text) for c in cases)} chars).")

    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()

    results: list[dict[str, Any]] = []
    if ant_key:
        haiku = AnthropicStructuredClient(api_key=ant_key, model_id="claude-haiku-5-5")
        results.append(await _run_ata_fb(cases, "claude-haiku-5-5", haiku, 0.10, 0.50))
    if gkey:
        gem31 = GeminiStructuredClient(api_key=gkey, model_id="gemini-3.1-flash-lite")
        results.append(await _run_ata_fb(cases, "gemini-3.1-flash-lite", gem31, 0.25, 1.50))
    if or_key:
        deepseek = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="deepseek/deepseek-v4.1-flash",
            base_url="https://openrouter.ai/api/v1/chat/completions",
            disable_reasoning=True,
        )
        results.append(await _run_ata_fb(cases, "deepseek-v4.1-flash no-think", deepseek, 0.03, 0.50))
        luna = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="openai/gpt-6-luna",
            base_url="https://openrouter.ai/api/v1/chat/completions",
        )
        results.append(await _run_ata_fb(cases, "openai/gpt-6-luna", luna, 0.10, 0.50))
        results.append(await asyncio.to_thread(_run_langextract_fb, cases, "openai/gpt-6-luna", or_key))

    print("\n=== PUBLIC FINANCEBENCH PAGE BENCHMARK (15 SEC 10-K/10-Q PAGES, STRICT SIGNED SCORER) ===")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "financebench_public_latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
