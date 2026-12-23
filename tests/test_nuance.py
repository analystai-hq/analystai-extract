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


@pytest.mark.parametrize("gap", ["\u00a0", "\n", "\u202f", "  \n "])
def test_line_breaks_and_special_spaces_inside_a_figure_do_not_lose_it(gap: str) -> None:
    text = f"\n  Cash flow was{gap}$794{gap}million in Q4."
    facts, rejected = _ground(text, "$794 million", value_numeric=794)
    assert not rejected
    source = facts[0].source
    assert text[source.char_start : source.char_end] == source.verbatim_quote == f"$794{gap}million"


def test_same_figure_with_different_spaces_still_counts_as_two() -> None:
    text = "It paid $5 million in 2023 and $5\u00a0million in 2024."
    assert _ground(text, "$5 million", value_numeric=5)[1][0].reason == "ambiguous_duplicate_quote"
    facts, _ = _ground(text, "$5 million", value_numeric=5, context_snippet="$5 million in 2024")
    assert facts[0].source.char_start == text.index("$5\u00a0")


@pytest.mark.asyncio
async def test_offsets_stay_exact_across_chunks_with_messy_spaces() -> None:
    from ata_extract import FINANCE_PACK, PageInput, RawExtractionBatch, extract_pages

    text = "".join(f"In  year\n{n} revenue\u00a0was  ${n}00.5\u00a0million.\n\n" for n in range(10, 90))

    class _Client:
        model_id = "fake"

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: Any) -> Any:
            passage = " ".join(user_prompt.split("PASSAGE (extract verbatim facts ONLY from this text):")[1].split())
            words = [w for w in passage.split() if w.startswith("$")]
            return RawExtractionBatch(
                extractions=[RawExtractionCandidate(category="financial_metric", metric_or_field="revenue", verbatim_quote=f"{w} million", value_numeric=float(w[1:])) for w in words]
            )

    run = await extract_pages([PageInput(page_number=1, text=text)], client=_Client(), packs=[FINANCE_PACK], max_char_buffer=500)
    assert len(run.facts) == 80 and not run.rejected and run.chunks_processed > 5
    for fact in run.facts:
        assert text[fact.source.char_start : fact.source.char_end] == fact.source.verbatim_quote == f"${fact.value_numeric}\u00a0million"


def test_numbers_written_as_words() -> None:
    assert _ground("It takes three to four weeks.", "three to four weeks", value_min=3, value_max=4)[0]
    assert _ground("Pension contribution of £nil in 2019.", "£nil", value_numeric=0)[0]
    assert _ground("Due in twenty-four months.", "twenty-four months", value_numeric=24)[0]
    assert _ground("Due in twenty-four months.", "twenty-four months", value_numeric=4)[1]
    assert _ground("Over the next two years.", "next two years", value_numeric=3)[1]
    assert _ground("A three-year loan at 5%.", "three-year loan at 5%", value_numeric=3)[1]  # Digits printed: digits decide
    assert _ground("None of the tenants left.", "None of the tenants", value_numeric=1)[1]
