"""Optional reader for tables in web pages: HTML in, `TableInput` out, no model call.

It runs Tablextract (MIT, https://github.com/context-dot-dev/tablextract) in Node. Nothing is installed or downloaded for you:

    npm install --save-exact @context-dot-dev/tablextract@0.1.1

Tablextract gives no sign when it is unsure, so plain checks here compare every table with its source. A table that fails one
is not mixed in with the others. It goes to `doubtful` with the reasons and its text, ready for `extract_pages`.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .errors import HtmlReaderError
from .tables import TableInput

TABLEXTRACT_VERSION = "0.1.1"
_INSTALL = f"npm install --save-exact @context-dot-dev/tablextract@{TABLEXTRACT_VERSION}"

DoubtReason = Literal["figures_missing", "column_without_name", "uneven_headings", "period_left_out", "no_rows"]

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_UNIT_RE = re.compile(r"\b(?:in|of)\s+(?:\w+\s+){0,3}(?:thousands|millions|billions)\b|\b(?:thousands|millions|billions)\s+of\b", re.IGNORECASE)
_PERIOD_HEADING_RE = re.compile(r"\b(?:years?|months|quarters?|weeks|periods?)\s+ended\b|^\W*as\s+(?:of|at)\b", re.IGNORECASE)
_FOOTNOTE_RE = re.compile(r"^\s*(?:\(\w{1,3}\)|\[\w{1,3}\]|[*†‡§]|\d{1,2}\s)")
_MAX_HEADING_CHARS = 160


class DoubtfulTable(BaseModel):
    """A table that failed a check. `table` is what the reader made of it, `text` is the source, one row per line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table_index: int = Field(ge=0)
    reasons: tuple[DoubtReason, ...]
    detail: str
    text: str
    table: TableInput | None = None


class HtmlTablesRun(BaseModel):
    """Every table found on the page: the ones that passed, the doubtful ones, and those used only for page layout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tables: tuple[TableInput, ...] = ()
    doubtful: tuple[DoubtfulTable, ...] = ()
    layout_table_indexes: tuple[int, ...] = ()
    left_out_lines: tuple[tuple[int, str], ...] = Field(
        default=(), description="(table_index, line) for printed lines without a value that are in no table, such as 'Commitments (Note 8)'."
    )
    reader_version: str


def _run_node(html: str, *, node: str, node_folder: Path, timeout_seconds: float) -> dict[str, Any]:
    with as_file(files("ata_extract").joinpath("html_tables.mjs")) as script:
        command = [node, str(script), str(node_folder.resolve()), TABLEXTRACT_VERSION]
        try:
            done = subprocess.run(command, input=html.encode("utf-8", "replace"), capture_output=True, timeout=timeout_seconds, check=False)
        except (FileNotFoundError, PermissionError) as error:
            raise HtmlReaderError(f"Could not start Node ({node}). Reading HTML tables needs Node 22 or newer.") from error
        except subprocess.TimeoutExpired as error:
            raise HtmlReaderError(f"Reading the HTML tables took longer than {timeout_seconds:g} seconds.") from error
    if done.returncode != 0:
        raise HtmlReaderError(f"Tablextract failed: {done.stderr.decode('utf-8', 'replace').strip()[-800:]}")
    try:
        reply = json.loads(done.stdout)
    except ValueError as error:
        raise HtmlReaderError("Tablextract returned something that is not JSON.") from error
    if reply.get("error") == "not_installed":
        raise HtmlReaderError(f"Tablextract is not installed in {node_folder.resolve()}. Run there: {_INSTALL}")
    if reply.get("error") == "wrong_version":
        raise HtmlReaderError(f"Found Tablextract {reply.get('version')}, but only {TABLEXTRACT_VERSION} is supported. Run: {_INSTALL}")
    return dict(reply)


def _column_keys(columns: list[list[str]]) -> list[str]:
    """Tablextract's own record keys, in printed order. Record order cannot be used: JavaScript moves keys like 2024 to the front."""
    seen: Counter[str] = Counter()
    keys = []
    for path in columns:
        base = " > ".join(path)
        seen[base] += 1
        keys.append(base if seen[base] == 1 else f"{base} ({seen[base]})".strip())
    return keys


def _figures(texts: list[str]) -> Counter[str]:
    return Counter(number for text in texts for number in _NUMBER_RE.findall(text))


def _returned_texts(found: dict[str, Any]) -> list[str]:
    texts = [*(p for c in found["columns"] for p in c), *found["notes"], found["caption"] or ""]
    return texts + [t for r in found["records"] for t in (*r["path"], *r["cells"].values())]


def _left_out(found: dict[str, Any], source: list[list[str]]) -> list[str]:
    """Lines of text alone that Tablextract dropped. A line with a year is not listed here: it may be a heading, so it stays a doubt."""
    kept = {" ".join(t.split()) for t in _returned_texts(found)}
    return [row[0] for row in source if len(row) == 1 and row[0] not in kept and not _YEAR_RE.search(row[0])]


def _doubts(found: dict[str, Any], keys: list[str], stubs: set[str], source: list[list[str]]) -> dict[DoubtReason, str]:
    records, columns, notes = found["records"], found["columns"], found["notes"]
    left_out = set(_left_out(found, source))
    doubts: dict[DoubtReason, str] = {}
    if not records:
        return {"no_rows": "No rows were returned."}

    # A merged cell is printed once but can be returned many times, so only figures that are gone count
    kept = _figures(_returned_texts(found))
    gone = [n for n in _figures([t for row in source if not (len(row) == 1 and row[0] in left_out) for t in row]) if n not in kept]
    stray = sorted({k for r in records for k in r["cells"]} - set(keys))
    if gone or stray:
        doubts["figures_missing"] = f"In the source but not in the result: {', '.join((gone + stray)[:8])}"

    used = [(p, k) for p, k in zip(columns, keys, strict=True) if k not in stubs and any(r["cells"].get(k) for r in records)]
    # The first column holds the row labels when Tablextract names no label column, and those often have no heading
    named = used if stubs else [(p, k) for p, k in used if k != keys[0]]
    nameless = [k for p, k in named if not any(p) and any(_NUMBER_RE.search(r["cells"].get(k, "")) for r in records)]
    if nameless:
        doubts["column_without_name"] = f"{len(nameless)} column(s) with figures have no heading."

    leaves: dict[str, set[bool]] = {}
    for path, _ in named:
        if path:
            leaves.setdefault(path[-1], set()).add(bool(_YEAR_RE.search(" ".join(path))))
    uneven = [leaf for leaf, dated in leaves.items() if len(dated) == 2]
    if uneven:
        doubts["uneven_headings"] = f"Printed under a year in one column and without one in another: {', '.join(uneven[:4])}"

    lost = [n for n in notes if len(n) <= _MAX_HEADING_CHARS and _PERIOD_HEADING_RE.search(n) and not _FOOTNOTE_RE.match(n)]
    if lost:
        doubts["period_left_out"] = f"A period heading was read as a note: {lost[0]}"
    return doubts


def _to_table(found: dict[str, Any], keys: list[str], stubs: set[str], *, page_number: int, table_index: int, source_label: str | None) -> TableInput:
    label_at = next((i for i, k in enumerate(keys) if k in stubs), 0)
    rows: list[tuple[str, ...]] = []
    open_path: list[str] = []
    for record in found["records"]:
        path = record["path"]
        same = next((i for i, (a, b) in enumerate(zip(path, open_path, strict=False)) if a != b), min(len(path), len(open_path)))
        # Section headings become rows of their own, the way they are printed
        rows += [tuple(section if i == label_at else "" for i in range(len(keys))) for section in path[same:]]
        open_path = path
        rows.append(tuple(record["cells"].get(k, "") for k in keys))
    printed = [found["caption"] or "", *found["notes"], *(p for c in found["columns"] for p in c)]
    unit = next((t for t in printed if len(t) <= _MAX_HEADING_CHARS and _UNIT_RE.search(t)), None)
    return TableInput(
        page_number=page_number,
        table_index=table_index,
        title=found["caption"] or "",
        unit_banner=unit,
        headers=tuple(" > ".join(c) for c in found["columns"]),
        rows=tuple(rows),
        source_label=source_label,
    )


def read_html_tables(
    html: str,
    *,
    page_number: int = 1,
    source_label: str | None = None,
    node: str = "node",
    node_folder: str | Path = ".",
    timeout_seconds: float = 60,
) -> HtmlTablesRun:
    """Read every table in a web page. `node_folder` is where you ran `npm install`. Raises `HtmlReaderError` if it cannot run.

    It waits for Node, so inside async code call it with `asyncio.to_thread`.
    """
    reply = _run_node(html, node=node, node_folder=Path(node_folder), timeout_seconds=timeout_seconds)
    tables: list[TableInput] = []
    doubtful: list[DoubtfulTable] = []
    layout: list[int] = []
    left_out: list[tuple[int, str]] = []
    for index, item in enumerate(reply["tables"]):
        found, source = item["table"], item["source"]
        if found["kind"] == "layout":
            layout.append(index)
            continue
        keys = _column_keys(found["columns"])
        stubs = set(found["stub"])
        left_out += [(index, line) for line in _left_out(found, source)]
        doubts = _doubts(found, keys, stubs, source)
        table = _to_table(found, keys, stubs, page_number=page_number, table_index=index, source_label=source_label) if keys else None
        if table is not None and not doubts:
            tables.append(table)
            continue
        doubtful.append(
            DoubtfulTable(
                table_index=index,
                reasons=tuple(doubts) or ("no_rows",),
                detail=" ".join(doubts.values()) or "No columns were returned.",
                text="\n".join(" | ".join(row) for row in source),
                table=table,
            )
        )
    return HtmlTablesRun(tables=tuple(tables), doubtful=tuple(doubtful), layout_table_indexes=tuple(layout), left_out_lines=tuple(left_out), reader_version=reply["version"])
