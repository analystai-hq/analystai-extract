"""Words and signs that change what a number means: approximately, above, up to, decreased."""

from __future__ import annotations

from typing import Any

import pytest

from ata_extract import (
    GroundedFact,
    RawExtractionCandidate,
    TableColumnSpec,
    TableInput,
    TableSemanticSpec,
    apply_table_spec_detailed,
    ground_candidates,
)
from benchmarks.scoring import strict_value_matches


def _ground(text: str, quote: str, **fields: Any) -> tuple[list[GroundedFact], list[Any]]:
    item = RawExtractionCandidate(category="financial_metric", metric_or_field="operating_income", verbatim_quote=quote, **fields)
    return ground_candidates([item], domain="finance", page_text=text, page_number=1)


@pytest.mark.parametrize("answer", [352, -352])
def test_a_decline_is_the_printed_number_plus_its_direction(answer: float) -> None:
    facts, rejected = _ground("Operating income decreased $352 million.", "decreased $352 million", value_numeric=answer, change="decrease")
    assert not rejected and (facts[0].value_numeric, facts[0].change) == (352, "decrease")


def test_a_wrong_number_or_a_printed_minus_is_not_touched() -> None:
    assert _ground("It decreased $352 million.", "decreased $352 million", value_numeric=-350, change="decrease")[1]
    facts, _ = _ground("Change: (352)", "(352)", value_numeric=-352, change="decrease")
    assert facts[0].value_numeric == -352


@pytest.mark.parametrize(
    ("cell", "value", "precision"),
    [("~13%", 13, "approximate"), (">60%", 60, "above"), ("<1%", 1, "below"), ("≥ 5", 5, "at_least"), ("<=8x", 8, "at_most"), ("10+", 10, "at_least"), ("(352)", -352, None), ("60%", 60, None)],
)
def test_signs_in_table_cells(cell: str, value: float, precision: str | None) -> None:
    spec = TableSemanticSpec(subject_column_index=0, columns=[TableColumnSpec(column_index=1, category="financial_metric", metric_or_field="share")])
    facts, rejected = apply_table_spec_detailed(TableInput(page_number=1, headers=("Name", "Share"), rows=(("A", cell),)), spec, domain="finance")
    assert not rejected and (facts[0].value_numeric, facts[0].precision, facts[0].cell.cell_text) == (value, precision, cell)


def test_scorer_accepts_extra_words_but_never_another_number_or_sign() -> None:
    for gold, quote in (("2.5 years", "approximately 2.5 years"), ("approximately 13%", "13%"), ("decreased $352 million", "$352 million"), ("$1.1 million", "$1.1 million liability reserve")):
        assert strict_value_matches(gold, quote)
    for gold, quote in (("2.5 years", "12.5 years"), ("-100", "100"), ("100", "(100)"), ("$100", "-$100"), ("2.5 years", "2.5%"), ("13%", "13% in 2019")):
        assert not strict_value_matches(gold, quote), (gold, quote)
