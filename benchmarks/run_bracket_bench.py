"""Does the model read brackets correctly? '(3.4)' can be minus 3.4, a conversion, a prior year or a side note.

Scores the raw answer before our checks, then where that answer ends up. 16 invented sentences.

    PYTHONPATH=.:src uv run --with pydantic python benchmarks/run_bracket_bench.py --provider ollama --model qwen3:14b --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ata_extract import FINANCE_PACK, PageInput, create_client, extract_pages


class _Recorder:
    """Pass calls through and keep the raw answers."""

    def __init__(self, client: Any) -> None:
        self.client, self.model_id, self.raw = client, client.model_id, []

    async def extract_structured(self, **kwargs: Any) -> Any:
        batch = await self.client.extract_structured(**kwargs)
        self.raw += batch.extractions
        return batch


async def _run(provider: str, model: str, repeats: int) -> list[dict[str, Any]]:
    cases = json.loads((Path(__file__).parent / "bracket_cases.json").read_text(encoding="utf-8"))
    client = create_client(provider, model, disable_reasoning=provider == "ollama")
    limit = asyncio.Semaphore(1 if provider == "ollama" else 4)

    async def _one(repeat: int, case: dict[str, Any]) -> dict[str, Any]:
        recorder = _Recorder(client)
        run = await extract_pages([PageInput(page_number=1, text=case["text"])], client=recorder, packs=[FINANCE_PACK], min_page_chars=5, semaphore=limit)
        want = case["value"]
        signs = {r.value_numeric for r in recorder.raw if r.value_numeric is not None and abs(r.value_numeric) == abs(want)}
        raw = "missed" if not signs else "right sign" if signs == {want} else "wrong sign"
        lists = {"fact": [f.value_numeric for f in run.facts], "review": [i.fact.value_numeric for i in run.needs_review]}
        landed = next((f"{name}{'' if want in values else ' WRONG SIGN'}" for name, values in lists.items() if want in values or -want in values), "lost")
        return {"repeat": repeat, **case, "raw": raw, "landed": landed, "quotes": [(r.verbatim_quote, r.value_numeric) for r in recorder.raw], "failed": len(run.chunk_failures)}

    return list(await asyncio.gather(*(_one(r, c) for r in range(1, repeats + 1) for c in cases)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rows = asyncio.run(_run(args.provider, args.model, args.repeats))
    for meaning in ("negative", "not negative"):
        part = [r for r in rows if r["meaning"] == meaning]
        print(meaning, len(part), "| model:", dict(Counter(r["raw"] for r in part)), "| ended up:", dict(Counter(r["landed"] for r in part)), "| failed calls:", sum(r["failed"] for r in part))
    for r in rows:
        if r["raw"] != "right sign" or r["landed"] in ("lost",) or "WRONG" in r["landed"]:
            print(" ", r["repeat"], r["text"], "| want", r["value"], "|", r["raw"], "|", r["landed"], "|", r["quotes"])


if __name__ == "__main__":
    main()
