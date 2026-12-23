"""Tables are rebuilt from page text only when every number's row and column are certain."""

from __future__ import annotations

from typing import Any

import pytest

from ata_extract import (
    FINANCE_PACK,
    ExtractionClientError,
    PageInput,
    extract_pages,
    find_text_tables,
)
from ata_extract.tables import TableSemanticSpec

BY_LINE = """3M Company cash flows (Millions)
Years ended December 31, 2018 2017 2016
Net income $ 5,363 $ 4,869 $ 5,058
Pension contributions (370) (967) (383)
Balance at January 1 14 13 12
Tax fees (2) 9 8 7
Impairment 45
Notes due 2025 60 50 40
"""
BY_CELL = "3M Company\n(Millions)\n2018\n \n2017\nCash flows:\nNet income\n$\n5,363 $\n4,869\nPension\ncontributions\n(370\n)\n(967)\nInventories\n(509)\n57\nImpairment\n45\nTaxes\n134\n-\n"


def _grid(text: str) -> list[tuple[str, ...]]:
    (found,) = find_text_tables(text)
    for (row, column), (start, end) in found.cells.items():
        assert text[start:end] == text[start:end].strip()
        assert " ".join(text[start:end].split()) == found.table.rows[row][column]
    return [found.table.headers, *found.table.rows]


def test_one_line_per_row() -> None:
    assert _grid(BY_LINE) == [
        ("", "2018", "2017", "2016"),
        ("Net income", "$ 5,363", "$ 4,869", "$ 5,058"),
        ("Pension contributions", "(370)", "(967)", "(383)"),
        ("Balance at January 1", "14", "13", "12"),
        ("Tax fees (2)", "9", "8", "7"),
        ("Notes due 2025", "60", "50", "40"),
    ]


def test_one_line_per_cell() -> None:
    assert _grid(BY_CELL) == [
        ("", "2018", "2017"),
        ("Cash flows:", "", ""),
        ("Net income", "5,363", "4,869"),
        ("Pension contributions", "(370 )", "(967)"),
        ("Inventories", "(509)", "57"),
        ("Taxes", "134", "-"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Revenue grew in 2019 and 2018.\nWe opened 5 stores.\nCosts fell 3 4\nTax 1 2\nOther 5 6\nMore 7 8\n",
        "2019 2018 Change\nRevenue 10 9 1\nCosts 5 4 1\nTax 2 1 1\nNet 3 2 1\nOther 4 3 1\n",  # a third column
        "2019\n2018\nRevenue\n4\n10\n9\nCosts\n5\n8\n7\nTax\n6\n2\n1\nNet\n7\n3\n2\nOther\n8\n2\n1\n",  # a notes column
        "2022 2021 2022 2021\nRevenue 1 2 3 4\nCosts 1 2 3 4\nTax 1 2 3 4\nNet 1 2 3 4\n",  # quarter and year side by side
        "Leases\n2023\n$120\n$7\n2024\n2025\n$70\n$7\nThereafter\n577\n35\nTotal\n94\n9\nInterest\n5\n4\nNet\n8\n7\n",  # years as rows
    ],
)
def test_unclear_tables_are_left_to_the_model(text: str) -> None:
    assert find_text_tables(text) == []


class _Model:
    model_id = "fake"

    def __init__(self, *, columns: int = 3, fail_tables: bool = False) -> None:
        self.columns, self.fail_tables, self.page_prompts = columns, fail_tables, []  # type: ignore[var-annotated]

    async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        if not issubclass(schema, TableSemanticSpec):
            self.page_prompts.append(user_prompt)
            return schema(extractions=[])
        if self.fail_tables:
            raise ExtractionClientError("no credits")
        columns = [
            {"column_index": i, "category": "financial_metric", "metric_or_field": "from_row_label", "unit": "USD millions, except per share data", "currency": "USD", "period": "2016"}
            for i in range(1, self.columns + 1)
        ]
        return schema.model_validate({"row_is_metric": True, "columns": columns})


async def _run(model: _Model, **settings: Any) -> Any:
    return await extract_pages([PageInput(page_number=4, text=BY_LINE)], client=model, packs=[FINANCE_PACK], **settings)


async def test_code_copies_the_numbers_and_the_model_reads_the_rest() -> None:
    model = _Model()
    run = await _run(model)
    assert len(run.facts) == 15 and run.metadata["tables_rebuilt"] == 1
    loss = next(f for f in run.facts if f.value_numeric == -967)
    assert (loss.metric_or_field, loss.period, loss.source.grounding_method) == ("pension_contributions", "2017", "table_cell")
    assert all(BY_LINE[f.source.char_start : f.source.char_end] == f.source.verbatim_quote for f in run.facts)
    (prompt,) = model.page_prompts
    passage = prompt.split("PASSAGE")[1]
    assert "Impairment 45" in passage and "5,363" not in passage and "2018 | 2017 | 2016" in prompt


@pytest.mark.parametrize("model", [_Model(columns=2), _Model(fail_tables=True)])
async def test_table_that_is_not_read_completely_goes_to_the_model(model: _Model) -> None:
    run = await _run(model)
    assert run.metadata["tables_rebuilt"] == 0 and not run.facts
    assert "5,363" in "".join(model.page_prompts)


async def test_per_share_rows_take_their_unit_from_the_heading() -> None:
    text = "Years ended December 31, 2018 2017 2016\nRevenue 900 800 700\nCosts 1 2 3\nBasic earnings per share:\nNet income $ 6.96 $ 3.91 $ 3.43\nDiluted 6.95 3.90 3.42\n"
    run = await extract_pages([PageInput(page_number=1, text=text)], client=_Model(), packs=[FINANCE_PACK])
    units = {f.source.verbatim_quote: f.unit for f in run.facts}
    assert (units["900"], units["$ 6.96"], units["6.95"]) == ("USD millions", "USD/share", "USD/share")


@pytest.mark.parametrize(
    ("settings", "rebuilt"),
    [
        ({}, 1),
        ({"rebuild_tables": False}, 0),
        ({"extra_instructions": "Only extract net income."}, 0),  # copied tables cannot follow instructions
        ({"extra_instructions": "  "}, 1),
        ({"extra_instructions": "Only extract net income.", "rebuild_tables": True}, 1),
    ],
)
async def test_automatic_with_an_off_switch(settings: dict[str, Any], rebuilt: int) -> None:
    model = _Model()
    run = await _run(model, **settings)
    assert run.metadata["tables_rebuilt"] == rebuilt
    assert ("5,363" in "".join(model.page_prompts)) == (rebuilt == 0)
