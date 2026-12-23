"""Async parallel and multi-pass structured extraction runner with explicit failure tracking."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .chunking import TextChunk, chunk_page_text
from .contracts import (
    ChunkFailure,
    DomainPack,
    ExtractionDomain,
    ExtractionRun,
    GroundedFact,
    GroundingMethod,
    PageInput,
    RawExtractionBatch,
    RejectedCandidate,
    RejectionReason,
    ReviewItem,
    SkippedFigure,
    SourceSpan,
)
from .coverage import find_skipped_figures
from .errors import ExtractionClientError
from .grounding import (
    ground_candidates_detailed,
    merge_grounded_facts,
    merge_review_items,
)
from .schema import PackForm, build_extraction_schema, pack_form
from .tables import TableExtractionRun, extract_tables
from .text_tables import TextTable, find_text_tables, leftover_chunks

T = TypeVar("T", bound=BaseModel)


class StructuredModelClient(Protocol):
    """Provider-neutral async boundary for structured Pydantic extraction.

    Applications can back this with the built-in Anthropic/Gemini/OpenAI-compatible clients,
    custom SDK wrappers, or a deterministic test fake.
    """

    model_id: str

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T: ...


def build_system_prompt(packs: list[DomainPack], *, extra_instructions: str | None = None) -> str:
    """Build one clean, cacheable system prompt from the selected domain packs and verified examples."""
    if not packs:
        raise ValueError("At least one DomainPack is required.")

    sections: list[str] = [
        "You are an institutional financial, private equity, M&A, real-asset, and real-estate data extractor.",
        "Hard rules:",
        "1. verbatim_quote MUST be copied character-for-character from the PASSAGE (never paraphrase, round, convert units, or stitch distant words).",
        "2. ALWAYS set context_snippet to a unique 4 to 10 word verbatim phrase containing verbatim_quote for every numeric fact (CRITICAL when the same number appears twice on a page or in the same sentence, e.g. '95% in 2024' vs '95% in 2025' so each occurrence resolves uniquely).",
        "3. Never average a printed range: use value_min and value_max and leave value_numeric null.",
        "4. Only extract facts explicitly printed in the PASSAGE. Use PAGE_HEADER and PREVIOUS_TAIL only to inherit table column headers, currency/scale banners (e.g. '$ in millions'), or subject names.",
        "5. Never extract numbers from rhetorical questions, hypotheticals, or empty boilerplate.",
        "6. Leave out any field that is not printed or does not apply.",
        "7. Brackets have two meanings. A result printed in brackets, such as 'net result (7.1)', is negative: quote it with its brackets and give a negative value. A conversion, an earlier year or a side note, such as 'CHF 20 million ($22 million)' or 'one tenant (31% of rent)', is not negative: quote the number without the brackets and give a positive value.",
    ]
    fields = pack_form(packs).fields
    if {"precision", "change"} & fields:
        sections.append(
            "8. Copy the words that change a number's meaning into verbatim_quote: 'approximately 13%', 'over $1 billion', 'decreased $352 million', 'net loss of $5 million'. Do this only when those words stand next to the number. If they are further away, quote the number alone and still set the field. "
            "For a change, value_numeric is the number as printed and change gives the direction."
        )
    if {"stand_in", "stand_in_definition_quote"} <= fields:
        sections.append(
            "9. If a company refers to itself as 'we' or 'the Company', set stand_in and copy the defining sentence into stand_in_definition_quote."
        )

    for pack in packs:
        metrics_list = ", ".join(pack.canonical_metrics)
        sections.append(f"\n### Domain: {pack.title} ({pack.domain!s})\n{pack.instructions}\nCanonical metrics: {metrics_list}")

    if extra_instructions:
        sections.append(f"\n### Additional Caller Instructions\n{extra_instructions.strip()}")

    example_blocks: list[str] = []
    for pack in packs:
        for idx, example in enumerate(pack.examples, start=1):
            payload = RawExtractionBatch(extractions=list(example.extractions)).model_dump_json(exclude_defaults=True)
            example_blocks.append(
                f"Example ({pack.domain!s} #{idx}):\nPASSAGE:\n{example.text}\nOUTPUT JSON:\n{payload}"
            )
    if example_blocks:
        sections.append("\n### Verified Few-Shot Examples\n" + "\n\n".join(example_blocks))

    return "\n".join(sections)


def build_chunk_user_prompt(chunk: TextChunk, *, pass_number: int = 1) -> str:
    """Build the per-chunk user message carrying page headers and neighbor tail as context only."""
    parts: list[str] = [f"Page {chunk.page_number}, Chunk {chunk.chunk_index + 1} (Pass {pass_number}):"]
    if chunk.page_head_context:
        parts.append(
            "PAGE_HEADER (context only for slide title, unit/currency banner, and table columns; do NOT extract numbers from here):\n"
            + chunk.page_head_context
        )
    if chunk.previous_tail_context:
        parts.append(
            "PREVIOUS_TAIL (context only for row/subject continuity; do NOT extract numbers from here):\n"
            + chunk.previous_tail_context
        )
    parts.append("PASSAGE (extract verbatim facts ONLY from this text):\n" + chunk.text)
    if pass_number > 1:
        parts.append("Review carefully for any missed metrics, counterparties, dates, or footnotes in the PASSAGE.")
    return "\n\n".join(parts)


def build_recheck_prompt(chunk: TextChunk, skipped: list[SkippedFigure]) -> str:
    """Ask again about the figures code found in the passage that the first answer left out."""
    listed = "\n".join(
        f"- {' '.join(figure.text.split())!r} in: {' '.join(figure.surrounding_text.split())}" for figure in skipped
    )
    return (
        f"{build_chunk_user_prompt(chunk)}\n\n"
        "SECOND LOOK: the PASSAGE was already extracted once. These printed figures were left out:\n"
        f"{listed}\n"
        "Return one extraction for each listed figure that states a fact, with the words shown around it as context_snippet. "
        "Leave out a listed figure that is only a date, a reference or a label. Do not return any figure that is not listed."
    )


async def _run_chunk_with_retry(
    client: StructuredModelClient,
    *,
    system_prompt: str,
    user_prompt: str,
    max_validation_retries: int,
    schema: type[RawExtractionBatch] = RawExtractionBatch,
    form: PackForm | None = None,
) -> tuple[RawExtractionBatch, int]:
    """Call the client, feeding exact schema errors and out-of-list values back for a bounded number of retries."""
    prompt = user_prompt
    retries = 0
    for attempt in range(max_validation_retries + 1):
        try:
            batch = await client.extract_structured(
                system_prompt=system_prompt,
                user_prompt=prompt,
                schema=schema,
            )
        except (ValidationError, json.JSONDecodeError) as exc:
            if attempt >= max_validation_retries:
                raise
            retries += 1
            prompt = (
                f"{user_prompt}\n\n"
                f"Your previous JSON failed schema validation with error:\n{exc}\n"
                "Return valid JSON matching RawExtractionBatch strictly."
            )
            continue
        problems = sorted({p for item in batch.extractions if (p := form.out_of_list(item))}) if form else []
        if not problems or attempt >= max_validation_retries:
            return batch, retries  # Any item still outside the lists is rejected on its own by the caller
        retries += 1
        prompt = f"{user_prompt}\n\nYour previous JSON used values outside the schema's enums:\n" + "\n".join(problems)
    raise RuntimeError("Unreachable retry loop exit")


def _table_facts_on_page(run: TableExtractionRun, table: TextTable, page_text: str) -> tuple[list[GroundedFact], list[RejectedCandidate]] | None:
    """Give each copied cell its exact place on the page. None when any printed cell was not read."""
    index = table.table.table_index
    facts: list[GroundedFact] = []
    for f in run.facts:
        if (f.cell.page_number, f.cell.table_index) != (table.table.page_number, index):
            continue
        spot = (f.cell.row_index, f.cell.col_index)
        if spot not in table.cells:
            return None
        start, end = table.cells[spot]
        year = table.table.headers[spot[1]]
        facts.append(
            GroundedFact(
                domain=f.domain,
                category=f.category,
                metric_or_field=f.metric_or_field,
                source=SourceSpan(
                    page_number=f.cell.page_number,
                    char_start=start,
                    char_end=end,
                    verbatim_quote=page_text[start:end],
                    grounding_method=GroundingMethod.TABLE_CELL,
                    document_id=run.document_id,
                    source_label=f.cell.source_label,
                ),
                subject=f.subject,
                value_numeric=f.value_numeric,
                value_min=f.value_min,
                value_max=f.value_max,
                unit=f.unit,
                currency=f.currency,
                period=f.period if f.period and year in f.period else year,  # the column header is certain
                qualifier=f.qualifier,
                precision=f.precision,
                attributes={"row_label": f.cell.row_label, "column_header": year},
            )
        )
    rejected = [
        RejectedCandidate(
            page_number=c.page_number,
            metric_or_field=c.row_label or "unnamed_row",
            verbatim_quote=c.cell_text,
            reason=RejectionReason.VALUE_QUOTE_MISMATCH,
            detail=c.reason,
        )
        for c in run.rejected_cells
        if (c.page_number, c.table_index) == (table.table.page_number, index)
    ]
    printed = sum(bool(re.search(r"\d", page_text[s:e])) for s, e in table.cells.values())
    return (facts, rejected) if len(facts) + len(rejected) >= printed else None


async def _read_text_tables(
    found: dict[int, list[TextTable]],
    pages: list[PageInput],
    *,
    client: StructuredModelClient,
    packs: list[DomainPack],
    document_id: str | None,
    max_validation_retries: int,
    semaphore: asyncio.Semaphore,
) -> tuple[dict[int, list[TextTable]], list[GroundedFact], list[RejectedCandidate], int]:
    """Read rebuilt tables. One that cannot be read completely is left out, so the model reads its text instead."""
    tables = [t for on_page in found.values() for t in on_page]
    if not tables:
        return {}, [], [], 0
    run = await extract_tables(
        [t.table for t in tables],
        client=client,
        packs=packs,
        document_id=document_id,
        max_validation_retries=max_validation_retries,
        semaphore=semaphore,
    )
    text = {page.page_number: page.text for page in pages}
    done: dict[int, list[TextTable]] = {}
    facts: list[GroundedFact] = []
    rejected: list[RejectedCandidate] = []
    for table in tables:
        page_number = table.table.page_number
        result = _table_facts_on_page(run, table, text[page_number])
        if result is not None:
            done.setdefault(page_number, []).append(table)
            facts += result[0]
            rejected += result[1]
    return done, facts, rejected, run.retries_used


async def extract_pages(
    pages: list[PageInput],
    *,
    client: StructuredModelClient,
    packs: list[DomainPack],
    document_id: str | None = None,
    max_char_buffer: int = 1_200,
    page_head_chars: int = 400,
    previous_tail_chars: int = 300,
    min_page_chars: int = 80,
    max_concurrency: int = 8,
    extraction_passes: int = 1,
    max_validation_retries: int = 1,
    extra_instructions: str | None = None,
    recheck_skipped: bool = False,
    rebuild_tables: bool | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> ExtractionRun:
    """Run strict, source-grounded extraction across document pages in parallel.

    Never silently swallows chunk failures: any failed chunk is recorded in `run.chunk_failures`
    and sets `run.is_partial == True`.

    Figures printed on a page that the model never returned are listed in `run.skipped_figures`; plain code finds
    them, at no model cost. With `recheck_skipped=True`, a passage with skipped figures gets one more call that asks
    about those figures only, and whatever is still missing stays in the list.

    Tables that can be read with certainty from the page text take the `extract_tables` route: one short call explains
    the columns, then code copies the numbers. Those facts are named after their row label. Everything else on the page
    is read by the model. `rebuild_tables=False` switches this off. Left unset, it is also off when
    `extra_instructions` are given, because copied tables do not follow them; `rebuild_tables=True` forces it on.
    """
    if not packs:
        raise ValueError("At least one DomainPack is required.")
    if extraction_passes < 1:
        raise ValueError("extraction_passes must be >= 1")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")

    primary_domain: ExtractionDomain | str = packs[0].domain
    system_prompt = build_system_prompt(packs, extra_instructions=extra_instructions)
    form = pack_form(packs)
    schema = build_extraction_schema(packs)
    sem = semaphore if semaphore is not None else asyncio.Semaphore(max_concurrency)

    if rebuild_tables is None:
        rebuild_tables = not (extra_instructions and extra_instructions.strip())
    found = {
        page.page_number: find_text_tables(page.text, page_number=page.page_number, source_label=page.source_label)
        for page in pages
        if rebuild_tables and len(page.text.strip()) >= min_page_chars
    }
    read_tables, table_facts, table_rejected, table_retries = await _read_text_tables(
        found, pages, client=client, packs=packs, document_id=document_id, max_validation_retries=max_validation_retries, semaphore=sem
    )

    pages_skipped = 0
    active_pages: list[tuple[PageInput, list[TextChunk]]] = []
    for page in pages:
        if len(page.text.strip()) < min_page_chars:
            pages_skipped += 1
            continue
        if read_tables.get(page.page_number):
            leftover = leftover_chunks(
                page.text,
                read_tables[page.page_number],
                page_number=page.page_number,
                max_char_buffer=max_char_buffer,
                page_head_chars=page_head_chars,
            )
            active_pages.append((page, leftover))
            continue
        chunks = chunk_page_text(
            page.text,
            page_number=page.page_number,
            max_char_buffer=max_char_buffer,
            page_head_chars=page_head_chars,
            previous_tail_chars=previous_tail_chars,
        )
        if not chunks:
            pages_skipped += 1
            continue
        active_pages.append((page, chunks))

    all_pass_facts: list[list[GroundedFact]] = []
    all_review: list[ReviewItem] = []
    all_rejected: list[RejectedCandidate] = [*table_rejected]
    all_failures: list[ChunkFailure] = []
    chunks_processed = 0
    chunks_rechecked = 0
    unread_pages: set[int] = set()
    retries_used = table_retries

    for pass_num in range(1, extraction_passes + 1):
        pass_facts: list[GroundedFact] = []

        async def _ask(
            page: PageInput, chunk: TextChunk, user_prompt: str
        ) -> tuple[list[GroundedFact], list[ReviewItem], list[RejectedCandidate], ChunkFailure | None, int]:
            async with sem:
                try:
                    batch, retries = await _run_chunk_with_retry(
                        client,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        max_validation_retries=max_validation_retries,
                        schema=schema,
                        form=form,
                    )
                except (ExtractionClientError, ValidationError, json.JSONDecodeError, KeyError, TimeoutError, OSError) as exc:
                    failure = ChunkFailure(
                        page_number=page.page_number,
                        chunk_index=chunk.chunk_index,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                    return [], [], [], failure, 0

            outside = [(item, problem) for item in batch.extractions if (problem := form.out_of_list(item))]
            grounded, review, rejected = ground_candidates_detailed(
                [item for item in batch.extractions if form.out_of_list(item) is None],
                domain=primary_domain,
                page_text=page.text,
                page_number=page.page_number,
                chunk=chunk,
                document_id=document_id,
                source_label=page.source_label,
            )
            rejected.extend(
                RejectedCandidate(
                    page_number=page.page_number,
                    metric_or_field=item.metric_or_field,
                    verbatim_quote=item.verbatim_quote,
                    reason=RejectionReason.VALUE_NOT_IN_PACK,
                    detail=problem,
                )
                for item, problem in outside
            )
            return grounded, review, rejected, None, retries

        async def _process_one(
            page: PageInput, chunk: TextChunk, current_pass: int
        ) -> tuple[list[GroundedFact], list[ReviewItem], list[RejectedCandidate], ChunkFailure | None, int, int]:
            """Read one chunk, then ask once more about figures it skipped. The last item is how many follow-ups ran."""
            answer = await _ask(page, chunk, build_chunk_user_prompt(chunk, pass_number=current_pass))
            facts, review, rejected, failure, retries = answer
            if failure is not None:
                unread_pages.add(page.page_number)
            if failure is not None or not recheck_skipped:
                return *answer, 0
            skipped = find_skipped_figures(
                page.text,
                page_number=page.page_number,
                facts=facts,
                needs_review=review,
                start=chunk.char_start,
                end=chunk.char_end,
            )
            if not skipped:
                return *answer, 0
            more_facts, more_review, more_rejected, failure, more_retries = await _ask(
                page, chunk, build_recheck_prompt(chunk, skipped)
            )

            def _was_asked(spots: list[SourceSpan]) -> bool:
                return any(s.char_start < g.char_end and s.char_end > g.char_start for s in spots for g in skipped)

            return (
                facts + [f for f in more_facts if _was_asked([f.source])],
                review + [i for i in more_review if _was_asked(list(i.possible_sources))],
                rejected + more_rejected,
                failure,  # the first answer is kept even if the follow-up call failed
                retries + more_retries,
                1,
            )

        tasks = [
            _process_one(page, chunk, pass_num)
            for page, chunks in active_pages
            for chunk in chunks
        ]
        results = await asyncio.gather(*tasks)
        for grounded, review, rejected, failure, retries, asked_again in results:
            chunks_processed += 1
            chunks_rechecked += asked_again
            retries_used += retries
            pass_facts.extend(grounded)
            all_review.extend(review)
            all_rejected.extend(rejected)
            if failure is not None:
                all_failures.append(failure)

        all_pass_facts.append(pass_facts)

    merged_facts = merge_grounded_facts([table_facts, *all_pass_facts])
    merged_review = merge_review_items(all_review, merged_facts)
    pages_read = sum(1 for page, _ in active_pages if page.page_number not in unread_pages)
    skipped_figures = [
        figure
        for page, _ in active_pages
        for figure in find_skipped_figures(page.text, page_number=page.page_number, facts=merged_facts, needs_review=merged_review)
    ]

    return ExtractionRun(
        document_id=document_id,
        domains=tuple(p.domain for p in packs),
        facts=tuple(merged_facts),
        needs_review=tuple(merged_review),
        rejected=tuple(all_rejected),
        skipped_figures=tuple(skipped_figures),
        chunk_failures=tuple(all_failures),
        pages_total=len(pages),
        pages_read=pages_read,
        pages_skipped=pages_skipped,
        chunks_processed=chunks_processed,
        retries_used=retries_used,
        model_id=getattr(client, "model_id", None),
        metadata={"extraction_passes": extraction_passes, "max_char_buffer": max_char_buffer, "chunks_rechecked": chunks_rechecked, "tables_rebuilt": sum(map(len, read_tables.values()))},
    )
