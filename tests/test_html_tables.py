"""The web page reader. Most tests use a small stand-in for Tablextract; the last ones use the real one when it is installed.

Real one: npm install --save-exact @context-dot-dev/tablextract@0.1.1, then TABLEXTRACT_FOLDER=<that folder> pytest tests/test_html_tables.py
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from ata_extract import HtmlReaderError, read_html_tables
from ata_extract.html_tables import TABLEXTRACT_VERSION
from ata_extract.tables import TableColumnSpec, TableSemanticSpec, apply_table_spec

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
REAL = os.environ.get("TABLEXTRACT_FOLDER")
needs_tablextract = pytest.mark.skipif(not REAL, reason="set TABLEXTRACT_FOLDER to test with the real Tablextract")


def _stand_in(folder: Path, body: str, version: str = TABLEXTRACT_VERSION) -> Path:
    package = folder / "node_modules" / "@context-dot-dev" / "tablextract"
    package.mkdir(parents=True)
    exports = {".": {"default": "./index.js"}, "./package.json": "./package.json"}
    (package / "package.json").write_text(json.dumps({"name": "@context-dot-dev/tablextract", "version": version, "type": "module", "exports": exports}))
    (package / "index.js").write_text(body)
    return folder


def _read(folder: Path, columns: list[list[str]], records: list[dict[str, Any]], source: list[list[str]], **more: Any) -> Any:
    table = {"kind": "data", "orientation": "columns", "caption": None, "columns": columns, "stub": [" > ".join(columns[0])], "records": records, "notes": [], **more}
    cells = [{"text": t, "row": r, "col": c} for r, row in enumerate(source) for c, t in enumerate(row)]
    grid = {"nRows": len(source), "cells": cells}
    body = f"export const parseTables = () => [{json.dumps(grid)}]; export const extractTable = () => ({json.dumps(table)});"
    return read_html_tables("<table></table>", node_folder=_stand_in(folder, body))


def _row(label: str, path: tuple[str, ...] = (), **cells: str) -> dict[str, Any]:
    return {"path": list(path), "cells": {"": label, **{k.lstrip("y"): v for k, v in cells.items()}}}


@needs_node
def test_year_columns_keep_their_printed_order(tmp_path: Path) -> None:
    run = _read(tmp_path, [[], ["2024"], ["2023"]], [_row("Revenue", y2024="$10", y2023="(9)")], [["2024", "2023"], ["Revenue", "$10", "(9)"]])
    assert run.doubtful == ()
    assert run.tables[0].headers == ("", "2024", "2023")
    assert run.tables[0].rows == (("Revenue", "$10", "(9)"),)


@needs_node
def test_sections_become_rows_and_reach_the_facts(tmp_path: Path) -> None:
    records = [_row("Net income", ("Basic earnings per share",), y2024="6.96", y2023="5.01"), _row("Revenue", y2024="10", y2023="9")]
    source = [["2024", "2023"], ["Basic earnings per share"], ["Net income", "6.96", "5.01"], ["Revenue", "10", "9"]]
    table = _read(tmp_path, [[], ["2024"], ["2023"]], records, source).tables[0]
    assert table.rows[0] == ("Basic earnings per share", "", "")
    column = TableColumnSpec(column_index=1, category="financial_metric", metric_or_field="from_row_label", unit="USD millions", currency="USD", period="2024")
    facts = apply_table_spec(table, TableSemanticSpec(row_is_metric=True, subject_column_index=0, columns=[column]), domain="finance")
    assert next((f.value_numeric, f.unit) for f in facts) == (6.96, "USD/share")


@needs_node
def test_two_columns_with_one_name_keep_both_values(tmp_path: Path) -> None:
    records = [{"path": [], "cells": {"": "Debt", "Value": "5", "Value (2)": "6"}}]
    run = _read(tmp_path, [[], ["Value"], ["Value"]], records, [["Value", "Value"], ["Debt", "5", "6"]])
    assert run.tables[0].rows == (("Debt", "5", "6"),)


@needs_node
@pytest.mark.parametrize(
    ("columns", "cells", "notes", "source", "reason"),
    [
        ([[], ["2024"]], {"": "Revenue", "2024": "10"}, [], [["2024"], ["Revenue", "10", "77"]], "figures_missing"),
        ([[], [], ["2024"]], {"": "Revenue", "(2)": "8", "2024": "10"}, [], [["2024"], ["Revenue", "8", "10"]], "column_without_name"),
        ([[], ["2024", "Total"], ["Total"]], {"": "Losses", "2024 > Total": "5", "Total": "4"}, [], [["2024"], ["Total", "Total"], ["Losses", "5", "4"]], "uneven_headings"),
        ([[], ["Total"]], {"": "Loans", "Total": "5"}, ["Year Ended December 31, 2023"], [["Total"], ["Year Ended December 31, 2023"], ["Loans", "5"]], "period_left_out"),
    ],
)
def test_a_table_that_fails_a_check_is_kept_apart_with_its_text(tmp_path: Path, columns: Any, cells: Any, notes: Any, source: Any, reason: str) -> None:
    run = _read(tmp_path, columns, [{"path": [], "cells": cells}], source, notes=notes)
    assert run.tables == ()
    assert reason in run.doubtful[0].reasons
    assert run.doubtful[0].text.splitlines()[-1] == " | ".join(source[-1])
    assert run.doubtful[0].table is not None


@needs_node
def test_a_table_without_rows_is_reported(tmp_path: Path) -> None:
    run = _read(tmp_path, [["A"]], [], [["A"], ["1"]])
    assert run.doubtful[0].reasons == ("no_rows",)


@needs_node
def test_a_line_without_a_value_is_listed_not_doubted(tmp_path: Path) -> None:
    source = [["2024"], ["Cash", "10"], ["Commitments and contingencies (Note 8)"]]
    run = _read(tmp_path, [[], ["2024"]], [_row("Cash", y2024="10")], source)
    assert len(run.tables) == 1
    assert run.left_out_lines == ((0, "Commitments and contingencies (Note 8)"),)


@needs_node
def test_a_lost_line_with_a_year_is_a_doubt(tmp_path: Path) -> None:
    run = _read(tmp_path, [[], ["Total"]], [{"path": [], "cells": {"": "Cash", "Total": "10"}}], [["Total"], ["December 31, 2023"], ["Cash", "10"]])
    assert run.doubtful[0].reasons == ("figures_missing",)


@needs_node
def test_unit_line_and_footnote(tmp_path: Path) -> None:
    source = [["(in millions)"], ["2024"], ["Cash", "10"], ["(1) For the year ended December 31, 2023."]]
    notes = ["(in millions)", "(1) For the year ended December 31, 2023."]
    run = _read(tmp_path, [[], ["2024"]], [_row("Cash", y2024="10")], source, notes=notes)
    assert run.tables[0].unit_banner == "(in millions)"


@needs_node
def test_layout_tables_are_counted(tmp_path: Path) -> None:
    body = "export const parseTables = () => [{nRows: 1, cells: [{text: 'Menu', row: 0, col: 0}]}]; export const extractTable = () => ({kind: 'layout'});"
    run = read_html_tables("<table></table>", node_folder=_stand_in(tmp_path, body))
    assert (run.tables, run.doubtful, run.layout_table_indexes) == ((), (), (0,))


@needs_node
def test_missing_package_says_how_to_install(tmp_path: Path) -> None:
    with pytest.raises(HtmlReaderError, match=rf"npm install --save-exact @context-dot-dev/tablextract@{TABLEXTRACT_VERSION}"):
        read_html_tables("<table></table>", node_folder=tmp_path)


@needs_node
def test_another_version_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HtmlReaderError, match="Found Tablextract 9.9.9"):
        read_html_tables("<table></table>", node_folder=_stand_in(tmp_path, "throw new Error('must not load')", version="9.9.9"))


@needs_node
def test_a_crash_and_a_hang_are_errors(tmp_path: Path) -> None:
    crash = _stand_in(tmp_path / "a", "export const parseTables = () => { throw new Error('boom') }; export const extractTable = 1;")
    with pytest.raises(HtmlReaderError, match="boom"):
        read_html_tables("<table></table>", node_folder=crash)
    hang = _stand_in(tmp_path / "b", "export const parseTables = () => { for (;;); }; export const extractTable = 1;")
    with pytest.raises(HtmlReaderError, match="longer than 1 seconds"):
        read_html_tables("<table></table>", node_folder=hang, timeout_seconds=1)


def test_no_node(tmp_path: Path) -> None:
    with pytest.raises(HtmlReaderError, match="Node 22"):
        read_html_tables("<table></table>", node=str(tmp_path / "no-node"))


@needs_tablextract
def test_real_merged_headers_split_brackets_and_script() -> None:
    page = """<script>document.title = "<table>"</script><table><tr><td rowspan="2">(in millions)</td><td colspan="6">Years ended December 31,</td></tr>
    <tr><td colspan="3">2024</td><td colspan="3">2023</td></tr><tr><td colspan="7">Operations</td></tr>
    <tr><td>Net sales</td><td>$</td><td>1,200</td><td></td><td>$</td><td>1,100</td><td></td></tr>
    <tr><td>Net loss</td><td></td><td>(35</td><td>)</td><td></td><td>(12</td><td>)</td></tr></table>"""
    run = read_html_tables(page, node_folder=str(REAL), page_number=4, source_label="10-K")
    assert (run.reader_version, run.doubtful) == (TABLEXTRACT_VERSION, ())
    table = run.tables[0]
    assert (table.page_number, table.source_label, table.unit_banner) == (4, "10-K", "(in millions)")
    assert [h[-4:] for h in table.headers[1:]] == ["2024", "2023"]
    assert ("Net sales", "$1,200", "$1,100") in table.rows
    assert ("Net loss", "(35)", "(12)") in table.rows


@needs_tablextract
def test_real_page_without_tables() -> None:
    run = read_html_tables("<p>No tables, caf\u00e9 \U0001f600</p>", node_folder=str(REAL))
    assert (run.tables, run.doubtful, run.layout_table_indexes) == ((), (), ())
