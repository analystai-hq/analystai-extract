"""Does the model keep the word that changes a number's meaning? 24 invented finance sentences with known answers.

Three pairs are traps: 'fell $5 million' is a change, 'fell to $5 million' is a level.

    PYTHONPATH=.:src uv run --with pydantic python benchmarks/run_nuance_bench.py --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from ata_extract import FINANCE_PACK, PageInput, create_client, extract_pages


async def _run(provider: str, model: str, repeats: int) -> dict[str, object]:
    cases = json.loads((Path(__file__).parent / "nuance_cases.json").read_text(encoding="utf-8"))
    client = create_client(provider, model, disable_reasoning=provider == "ollama")
    limit = asyncio.Semaphore(1 if provider == "ollama" else 8)

    async def _one(repeat: int, case: dict[str, object]) -> dict[str, object]:
        page = PageInput(page_number=1, text=str(case["text"]))
        run = await extract_pages([page], client=client, packs=[FINANCE_PACK], min_page_chars=5, semaphore=limit)
        facts = [f for f in run.facts if f.value_numeric == case["number"] or case["number"] in (f.value_min, f.value_max)]
        fact = facts[0] if facts else None
        return {
            "repeat": repeat,
            **case,
            "found": fact is not None,
            "precision_right": fact is not None and fact.precision == case["precision"],
            "change_right": fact is not None and fact.change == case["change"],
            "got": None if fact is None else [fact.source.verbatim_quote, fact.precision, fact.change],
            "rejected": [r.detail for r in run.rejected],
        }

    rows = await asyncio.gather(*(_one(r, c) for r in range(1, repeats + 1) for c in cases))
    totals = {k: [sum(bool(r[k]) for r in rows if r["repeat"] == n) for n in range(1, repeats + 1)] for k in ("found", "precision_right", "change_right")}
    return {"model": model, "cases": len(cases), **totals, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "nuance.json")
    args = parser.parse_args()
    if args.provider == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY first.")
    report = asyncio.run(_run(args.provider, args.model, args.repeats))
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    for row in report["rows"]:  # type: ignore[attr-defined]
        if not (row["found"] and row["precision_right"] and row["change_right"]):
            print(row["repeat"], row["text"], "| want", row["precision"], row["change"], "| got", row["got"], row["rejected"])


if __name__ == "__main__":
    main()
