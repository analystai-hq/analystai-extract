"""Code lists the figures a model never returned, and can ask about those once more."""

from __future__ import annotations

from typing import Any

import pytest

from ata_extract import (
    FINANCE_PACK,
    ExtractionClientError,
    PageInput,
    RawExtractionCandidate,
    extract_pages,
    find_figures,
    render_audit_html,
)

TEXT = (
    "Results for the year. Revenue increased by $53.1 million from new contracts. Costs fell by $9.1 million, "
    "and voyage expenses fell by $3.5 million in the year ended December 31, 2018, as described in Note 12."
)


def _item(quote: str, value: float, **more: Any) -> RawExtractionCandidate:
    return RawExtractionCandidate(category="financial_metric", metric_or_field="amount", verbatim_quote=quote, value_numeric=value, **more)


class _Model:
    """Gives the prepared answers in order. An exception in the list is raised."""

    model_id = "fake"

    def __init__(self, *answers: list[RawExtractionCandidate] | Exception) -> None:
        self.answers, self.prompts = list(answers), []  # type: ignore[var-annotated]

    async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        self.prompts.append(user_prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema(extractions=[a.model_dump(exclude_defaults=True) for a in answer])


async def _run(model: _Model, text: str = TEXT, **more: Any) -> Any:
    return await extract_pages([PageInput(page_number=1, text=text)], client=model, packs=[FINANCE_PACK], **more)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Paid $9.1 million, 42.2% and 1.5x cover", ["$9.1 million", "42.2%", "1.5x"]),
        ("granted 346,453 PSUs over 2.5 years", ["346,453", "2.5 years"]),
        ("off-hire for 35 days, rent of EUR 12", ["35 days", "EUR 12"]),
        ("a net loss of ($3.4) million and -15%", ["$3.4", "15%"]),
        ("in 2019, on December 31, 2018 and 31 December 2017", []),
        ("our 2017 year-end provision, see Note 12, Item 7.1, ASC 606 and Section 2.3", []),
        ("Topic 842 and Level 3 inputs, dated 12/31/2019", []),
    ],
)
def test_what_counts_as_a_figure(text: str, expected: list[str]) -> None:
    found = find_figures(text)
    assert [f.text for f in found] == expected
    assert all(text[f.char_start : f.char_end] == f.text and f.text in f.surrounding_text for f in found)


async def test_skipped_figures_are_listed_without_another_call() -> None:
    model = _Model([_item("$53.1 million", 53.1)])
    run = await _run(model)
    assert [f.text for f in run.skipped_figures] == ["$9.1 million", "$3.5 million"]
    assert len(model.prompts) == 1 and run.metadata["chunks_rechecked"] == 0
    assert "Printed but not extracted (2)" in render_audit_html(run, [PageInput(page_number=1, text=TEXT)])


async def test_second_look_asks_only_about_what_was_skipped() -> None:
    model = _Model([_item("$53.1 million", 53.1)], [_item("$9.1 million", 9.1), _item("$53.1 million", 53.1)])
    run = await _run(model, recheck_skipped=True)
    question = model.prompts[1].split("SECOND LOOK")[1]
    assert "$9.1 million" in question and "$3.5 million" in question and "'$53.1 million' in" not in question
    assert sorted(f.value_numeric for f in run.facts) == [9.1, 53.1]
    assert [f.text for f in run.skipped_figures] == ["$3.5 million"]


async def test_nothing_skipped_means_no_second_call() -> None:
    model = _Model([_item("$53.1 million", 53.1), _item("$9.1 million", 9.1), _item("$3.5 million", 3.5)])
    run = await _run(model, recheck_skipped=True)
    assert len(model.prompts) == 1 and not run.skipped_figures


async def test_a_long_quote_covers_only_the_figure_it_reports() -> None:
    model = _Model([_item("$53.1 million from new contracts. Costs fell by $9.1 million", 9.1)])
    run = await _run(model)
    assert [f.text for f in run.skipped_figures] == ["$53.1 million", "$3.5 million"]


async def test_failed_second_look_keeps_the_first_answer_and_says_so() -> None:
    model = _Model([_item("$53.1 million", 53.1)], ExtractionClientError("no credits"))
    run = await _run(model, recheck_skipped=True)
    assert len(run.facts) == 1 and run.pages_read == 1
    assert run.is_partial and run.chunk_failures[0].message == "no credits"
    assert len(run.skipped_figures) == 2


async def test_unclear_place_counts_as_returned_not_skipped() -> None:
    text = "Gains were $2.5 million and $2.5 million for the two years, as reported by the Company in its annual filing."
    run = await _run(_Model([_item("$2.5 million", 2.5)]), text)
    assert len(run.needs_review) == 1 and not run.skipped_figures


async def test_second_look_works_on_a_later_chunk() -> None:
    text = "Opening words with no amounts at all in this part of the page. " * 4 + TEXT
    empty: list[RawExtractionCandidate] = []
    run = await _run(_Model(empty, empty, [_item("$9.1 million", 9.1)]), text, recheck_skipped=True, max_char_buffer=280, max_concurrency=1)
    got = [f for f in run.facts if f.value_numeric == 9.1]
    assert len(got) == 1 and text[got[0].source.char_start : got[0].source.char_end] == "$9.1 million"
