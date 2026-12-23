"""Figures that are on the page but unclear are kept apart: not facts, not thrown away."""

from __future__ import annotations

from typing import Any

import pytest

from ata_extract import (
    FINANCE_PACK,
    PageInput,
    RawExtractionBatch,
    RawExtractionCandidate,
    extract_pages,
    ground_candidates,
    ground_candidates_detailed,
    render_audit_html,
)

OPTIONS = (
    "The Company recognized $0.7 million, $1.4 million, and $1.0 million in stock-based compensation expense. "
    "The intrinsic value of options exercised in 2019, 2018, and 2017 was $11.1 million, $1.4 million, and $1.4 million, respectively."
)


def _answer(quote: str, value: float, **more: Any) -> RawExtractionCandidate:
    return RawExtractionCandidate(category="financial_metric", metric_or_field="amount", verbatim_quote=quote, value_numeric=value, **more)


def _split(text: str, *answers: RawExtractionCandidate) -> Any:
    return ground_candidates_detailed(list(answers), domain="finance", page_text=text, page_number=1)


def test_repeated_figure_goes_to_review_with_every_place() -> None:
    facts, review, rejected = _split(OPTIONS, _answer("$1.4 million", 1.4))
    assert not facts and not rejected
    assert review[0].reason == "location_unclear" and len(review[0].possible_sources) == 3
    for spot in review[0].possible_sources:
        assert OPTIONS[spot.char_start : spot.char_end] == spot.verbatim_quote == "$1.4 million"
        assert spot.grounding_method == "unresolved"


def test_context_narrows_the_places() -> None:
    _, review, _ = _split(OPTIONS, _answer("$1.4 million", 1.4, context_snippet="$11.1 million, $1.4 million, and $1.4 million"))
    assert len(review[0].possible_sources) == 2
    assert all(s.char_start > OPTIONS.index("$11.1") for s in review[0].possible_sources)


def test_clear_context_is_still_a_fact() -> None:
    facts, review, _ = _split(OPTIONS, _answer("$1.4 million", 1.4, context_snippet="$0.7 million, $1.4 million, and $1.0 million"))
    assert len(facts) == 1 and not review


@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        ("Most of revenue ($71.8 million) came from services.", "$71.8 million", 71.8),
        ("Most of revenue ($71.8 million) came from services.", "($71.8 million)", 71.8),
        ("Amortisation was $4.3 million in total (2018 $19.6 million).", "2018 $19.6 million", 19.6),
        ("Net result for the year was ($3.4 million).", "$3.4 million", 3.4),
    ],
)
def test_words_in_brackets_are_kept_with_the_sign_flagged(text: str, quote: str, value: float) -> None:
    facts, review, rejected = _split(text, _answer(quote, value))
    assert not facts and not rejected
    assert review[0].reason == "sign_unclear" and review[0].fact.value_numeric == value


@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        ("We invested 3.0 million Euro ($3.4 million) in a company.", "$3.4 million", 3.4),
        ("The dividend was SEK 6.50 ($0.62) per share.", "$0.62", 0.62),
        ("The plant cost £52 million (USD 66.3 million).", "USD 66.3 million", 66.3),
        ("The plant cost £52 million (USD 66.3 million).", "66.3 million", 66.3),
    ],
)
def test_a_conversion_is_a_plain_fact(text: str, quote: str, value: float) -> None:
    facts, review, rejected = _split(text, _answer(quote, value))
    assert [f.value_numeric for f in facts] == [value] and not review and not rejected


@pytest.mark.parametrize(
    "text",
    [
        "Results were $5.1 ($3.4) and $2.0.",  # Same currency: two years side by side
        "Results were $5.1 (US$3.4).",
        "In 2023 ($3.4) was lost.",  # A year, not an amount
        "Result EUR (5.0) ($3.4).",  # The first amount is negative too
        "Result -€5.0 ($3.4).",
    ],
)
def test_other_brackets_after_a_number_are_not_conversions(text: str) -> None:
    facts, review, rejected = _split(text, _answer("3.4", 3.4))
    assert not facts and not review and rejected


@pytest.mark.parametrize("text", ["Loss (3.4) in 2019.", "Loss ($3.4) in 2019.", "Loss (USD 3.4) in 2019.", "Loss (US$3.4) in 2019.", "Loss (US$ 3.4) in 2019."])
def test_bare_number_in_brackets_is_never_read_as_positive(text: str) -> None:
    inside = text[text.index("(") + 1 : text.index(")")]
    for quote in {inside, f"({inside})", "3.4"}:
        facts, review, rejected = _split(text, _answer(quote, 3.4))
        assert not facts and not review and len(rejected) == 1, quote


def test_context_cut_mid_word_still_finds_the_one_place() -> None:
    facts, review, _ = _split(OPTIONS, _answer("$1.4 million", 1.4, context_snippet="ognized $0.7 million, $1.4 million, and $1.0 mil"))
    assert not review and facts[0].source.char_start == OPTIONS.index("$1.4")
    assert facts[0].source.grounding_method == "context_disambiguated"


def test_wrong_answers_never_reach_review() -> None:
    for answer in (_answer("$1.4 million", 14), _answer("$9.9 million", 9.9), _answer("1.4", 1.4, context_snippet="x"), _answer("4 million", 4)):
        facts, review, rejected = _split(OPTIONS, answer)
        if answer.verbatim_quote == "1.4":  # Really printed three times, so unclear rather than wrong
            assert review and not facts
        else:
            assert not facts and not review and rejected, answer.verbatim_quote


def test_old_two_way_function_stays_strict() -> None:
    facts, rejected = ground_candidates([_answer("$1.4 million", 1.4)], domain="finance", page_text=OPTIONS, page_number=1)
    assert not facts and rejected[0].reason == "ambiguous_duplicate_quote"


@pytest.mark.asyncio
async def test_run_keeps_the_lists_apart_and_drops_what_a_second_pass_placed() -> None:
    class _Client:
        model_id = "fake"

        def __init__(self, *answers: RawExtractionCandidate) -> None:
            self.answers = list(answers)

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: Any) -> Any:
            return RawExtractionBatch(extractions=self.answers)

    page = PageInput(page_number=1, text=OPTIONS)
    unclear = _answer("$1.4 million", 1.4, period="2017", context_snippet="<b>")
    run = await extract_pages([page], client=_Client(unclear, unclear, _answer("$11.1 million", 11.1)), packs=[FINANCE_PACK])
    assert (len(run.facts), len(run.needs_review), len(run.rejected)) == (1, 1, 0)
    page_html = render_audit_html(run, [page])
    assert "Needs review (1)" in page_html and "printed in 3 places" in page_html

    placed = _answer("$1.4 million", 1.4, period="2017", context_snippet="$0.7 million, $1.4 million, and $1.0 million")
    run = await extract_pages([page], client=_Client(unclear, placed), packs=[FINANCE_PACK])
    assert len(run.facts) == 1 and not run.needs_review
