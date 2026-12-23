"""Sector packs: each sends only its own fields and allowed values, and nothing outside them is lost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ata_extract import (
    DomainPack,
    FewShotExample,
    PageInput,
    PartyRole,
    RawExtractionBatch,
    RawExtractionCandidate,
    RejectionReason,
    TableInput,
    build_extraction_schema,
    build_system_prompt,
    extract_pages,
    extract_tables,
    get_domain_pack,
    get_domain_packs,
    list_domains,
    load_pack,
    render_audit_html,
    save_pack,
)

TEXT = "Harbor Clinic Trust reported 412 enrolled patients in 2025, with Norwick Labs as sublessor of the site."


def _properties(packs: list[DomainPack]) -> dict[str, Any]:
    schema = build_extraction_schema(packs).model_json_schema()
    result: dict[str, Any] = schema["properties"]["extractions"]["items"]["properties"]
    return result


class _Client:
    model_id = "fake"

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any]] = []

    async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        self.prompts.append(user_prompt)
        self.schemas.append(schema.model_json_schema())
        return schema.model_validate(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


def _item(**extra: Any) -> dict[str, Any]:
    return {"category": "financial_metric", "metric_or_field": "patients", "verbatim_quote": "412", "value_numeric": 412, **extra}


def test_finance_form_leaves_out_landlords_and_is_over_35_percent_smaller() -> None:
    sent = json.dumps(build_extraction_schema([get_domain_pack("finance")]).model_json_schema())
    full = json.dumps(RawExtractionBatch.model_json_schema())
    assert "landlord" not in sent and "hard_cap" not in sent and "$ref" not in sent
    assert len(sent) < 0.65 * len(full)


@pytest.mark.parametrize("domain", list_domains())
def test_each_pack_example_fits_its_own_form(domain: str) -> None:
    pack = get_domain_pack(domain)
    properties = _properties([pack])
    for shot in pack.examples:
        for item in shot.extractions:
            for field, value in item.model_dump(mode="json", exclude_defaults=True).items():
                assert field in properties
                if "enum" in properties[field]:
                    assert value in properties[field]["enum"]


def test_several_packs_send_the_union_and_the_text_does_not_depend_on_their_order() -> None:
    finance, estate = get_domain_pack("finance"), get_domain_pack("real_estate")
    both = _properties([finance, estate])
    assert {"ltm", "prime"} <= set(both["qualifier"]["enum"])
    assert json.dumps(both) == json.dumps(_properties([estate, finance]))


def test_pack_that_declares_nothing_still_gets_every_built_in_option() -> None:
    pack = DomainPack(domain="mine", title="Mine", instructions="x", canonical_metrics=("a",), examples=())
    properties = _properties([pack])
    assert set(properties) == set(RawExtractionCandidate.model_fields)
    assert set(properties["party_role"]["enum"]) == set(PartyRole)


def test_stand_in_rule_is_only_sent_when_the_field_is() -> None:
    assert "stand_in" not in build_system_prompt([get_domain_pack("finance")])
    assert "stand_in" in build_system_prompt([get_domain_pack("ma")])


@pytest.mark.asyncio
async def test_own_values_work_from_prompt_to_audit_page() -> None:
    pack = get_domain_pack("finance").extend(categories=["clinical_trial"], party_roles=["sublessor"], fields=["party_name"])
    client = _Client({"extractions": [{"category": "clinical_trial", "metric_or_field": "site", "verbatim_quote": "Norwick Labs", "party_name": "Norwick Labs", "party_role": "sublessor"}]})
    pages = [PageInput(page_number=1, text=TEXT)]
    run = await extract_pages(pages, client=client, packs=[pack])
    assert run.rejected == ()
    assert (run.facts[0].category, run.facts[0].party_role) == ("clinical_trial", "sublessor")
    assert "sublessor=Norwick Labs" in render_audit_html(run, pages)
    assert get_domain_pack("finance").party_roles == ()


@pytest.mark.asyncio
async def test_value_outside_the_list_is_retried_then_recorded_while_good_facts_stay() -> None:
    client = _Client({"extractions": [_item(), _item(metric_or_field="odd", party_role="sublessor")]})
    run = await extract_pages([PageInput(page_number=1, text=TEXT)], client=client, packs=[get_domain_pack("finance")])
    assert "sublessor" in client.prompts[1] and run.retries_used == 1
    assert [f.metric_or_field for f in run.facts] == ["patients"]
    assert run.rejected[0].reason == RejectionReason.VALUE_NOT_IN_PACK
    assert "party_role='sublessor'" in (run.rejected[0].detail or "") and not run.is_partial


@pytest.mark.asyncio
async def test_value_outside_the_list_can_be_corrected_on_the_retry() -> None:
    client = _Client({"extractions": [_item(qualifier="estimated")]}, {"extractions": [_item(qualifier="forecast")]})
    run = await extract_pages([PageInput(page_number=1, text=TEXT)], client=client, packs=[get_domain_pack("finance")])
    assert run.facts[0].qualifier == "forecast" and run.rejected == ()


@pytest.mark.asyncio
async def test_tables_use_the_same_lists_and_record_an_unknown_value_as_a_failure() -> None:
    table = TableInput(page_number=1, headers=("Asset", "Rent"), rows=(("Park A", "142"),))
    columns = [{"column_index": 1, "category": "real_estate_metric", "metric_or_field": "rent", "qualifier": "asking"}]
    good = _Client({"subject_column_index": 0, "columns": columns})
    run = await extract_tables([table], client=good, packs=[get_domain_pack("real_estate")])
    assert run.facts[0].value_numeric == 142 and not run.failures
    defs = good.schemas[0]["$defs"]
    assert defs["PartyRole"]["enum"] == [r.value for r in PartyRole]  # Tables keep the full form
    own = _Client({"subject_column_index": 0, "columns": [{**columns[0], "qualifier": "headline"}]})
    run = await extract_tables([table], client=own, packs=[get_domain_pack("real_estate").extend(qualifiers=["headline"])])
    assert run.facts[0].qualifier == "headline" and "headline" in own.schemas[0]["$defs"]["ValueQualifier"]["enum"]

    bad = _Client({"subject_column_index": 0, "columns": [{**columns[0], "qualifier": "headline"}]})
    run = await extract_tables([table], client=bad, packs=[get_domain_pack("real_estate")])
    assert "headline" in run.failures[0].message and run.facts == ()


@pytest.mark.parametrize(
    "change",
    [{"fields": ("landlords",)}, {"categories": ()}, {"qualifiers": ("Net Zero",)}, {"party_roles": ("tenant",)}, {"fields": ("qualifier",)}],
)
def test_pack_mistakes_are_caught_when_the_pack_is_created(change: dict[str, Any]) -> None:
    shot = FewShotExample(
        text=TEXT,
        extractions=(RawExtractionCandidate(category="financial_metric", metric_or_field="x", verbatim_quote="Norwick Labs", party_role="seller"),),
    )
    with pytest.raises(ValidationError):
        DomainPack(domain="d", title="D", instructions="x", canonical_metrics=("x",), examples=(shot,), **change)


def test_all_packs_together_never_exceed_the_full_form() -> None:
    together = json.dumps(build_extraction_schema(get_domain_packs()).model_json_schema())
    assert len(together) < len(json.dumps(RawExtractionBatch.model_json_schema()))


@pytest.mark.parametrize("domain", list_domains())
def test_a_sector_survives_saving_and_loading(domain: str, tmp_path: Path) -> None:
    pack = get_domain_pack(domain)
    assert load_pack(save_pack(pack, tmp_path / "copy.toml")) == pack


def test_every_sector_file_is_named_after_its_domain() -> None:
    folder = Path(__file__).parents[1] / "src/ata_extract/domains"
    assert {f.stem for f in folder.glob("*.toml")} == {str(d) for d in list_domains()}


def test_saving_never_overwrites_and_mistakes_in_a_file_are_named(tmp_path: Path) -> None:
    path = save_pack(get_domain_pack("real_estate"), tmp_path / "hotels.toml")
    with pytest.raises(FileExistsError):
        save_pack(get_domain_pack("finance"), path)
    good = path.read_text(encoding="utf-8")
    for old, new, message in (
        ("party_roles", "party_rolls", "party_rolls"),
        ('party_role = "tenant"', 'party_role = "tennant"', "tennant"),
        ('verbatim_quote = "7.6%"', 'verbatim_quote = "7.7%"', "7.7%"),
        ("title =", "title", "not valid TOML"),
    ):
        path.write_text(good.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_pack(path)


@pytest.mark.asyncio
async def test_edited_file_runs_next_to_a_built_in_sector(tmp_path: Path) -> None:
    path = save_pack(get_domain_pack("real_estate"), tmp_path / "hotels.toml")
    text = path.read_text(encoding="utf-8").replace('domain = "real_estate"', 'domain = "hotels"').replace('"landlord"', '"franchisor"')
    path.write_text(text, encoding="utf-8")
    client = _Client({"extractions": [{"category": "counterparty_role", "metric_or_field": "franchisor", "verbatim_quote": "Norwick Labs", "party_role": "franchisor"}]})
    run = await extract_pages([PageInput(page_number=1, text=TEXT)], client=client, packs=[load_pack(path), get_domain_pack("finance")])
    assert (run.facts[0].domain, run.facts[0].party_role) == ("hotels", "franchisor")


def test_without_removes_values_and_the_examples_that_used_them() -> None:
    pack = get_domain_pack("real_estate")
    assert "prime" not in _properties([pack.without(qualifiers=["prime"])])["qualifier"]["enum"]
    assert pack.without(qualifiers=["prime"]).examples == pack.examples
    slim = pack.without(fields=["attributes"], party_roles=["tenant"])
    assert "attributes" not in _properties([slim]) and slim.examples == ()
    with pytest.raises(ValueError, match="sublessor"):
        pack.without(party_roles=["sublessor"])


def test_unknown_sector_name_lists_the_choices() -> None:
    with pytest.raises(ValueError, match="real_estate"):
        get_domain_pack("hotels")
