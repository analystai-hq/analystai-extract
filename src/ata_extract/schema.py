"""Turn the selected domain packs into the answer form the model sees.

Only the fields and allowed values those packs declare are sent. Replies are still parsed into the full typed models,
and an answer outside the lists is reported by name, so the caller can record it instead of losing it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, TypeVar

from pydantic import BaseModel, GetJsonSchemaHandler
from pydantic_core import CoreSchema

from .contracts import (
    OPTIONAL_FIELDS,
    DomainPack,
    FactCategory,
    PartyRole,
    RawExtractionBatch,
    ValueQualifier,
)

M = TypeVar("M", bound=BaseModel)

_CORE_VALUES: dict[str, tuple[str, ...]] = {
    "category": tuple(v.value for v in FactCategory),
    "party_role": tuple(v.value for v in PartyRole),
    "qualifier": tuple(v.value for v in ValueQualifier),
}
_PACK_LIST = {"category": "categories", "party_role": "party_roles", "qualifier": "qualifiers"}


class PackForm(NamedTuple):
    """The optional fields and allowed values for one set of packs."""

    fields: frozenset[str]
    values: dict[str, tuple[str, ...]]

    def out_of_list(self, item: BaseModel) -> str | None:
        """Explain the first answer that is not an allowed value, or return None when all are allowed."""
        for field, allowed in self.values.items():
            value = getattr(item, field)
            if value is None or value in allowed:
                continue
            if field != "category" and field not in self.fields and value in _CORE_VALUES[field]:
                continue  # Not asked for, but a known value: harmless
            return f"{field}={str(value)!r} is not an allowed value for these packs. Add it with DomainPack.extend({_PACK_LIST[field]}=...)."
        return None


def pack_form(packs: Sequence[DomainPack], *, for_tables: bool = False) -> PackForm:
    """Combine what each pack declares. A pack that declares nothing keeps every built-in field and value."""
    fields: set[str] = set()
    values: dict[str, tuple[str, ...]] = {}
    for pack in packs:
        fields.update(OPTIONAL_FIELDS if pack.fields is None else pack.fields)
    for field, core in _CORE_VALUES.items():
        wanted: dict[str, None] = {}
        for pack in packs:
            declared = getattr(pack, _PACK_LIST[field])
            wanted.update(dict.fromkeys(core if declared is None else declared))
        if field == "category" and for_tables:
            wanted[FactCategory.FINANCIAL_METRIC.value] = None  # The table prompt uses it for financial statements
        if field == "party_role":
            wanted[PartyRole.UNKNOWN.value] = None
        if field == "qualifier":
            wanted[ValueQualifier.UNSPECIFIED.value] = None
        # Built-in values first, in their own order, so the same packs always give the same text (prompt caching)
        values[field] = (*(v for v in core if v in wanted), *(v for v in wanted if v not in core))
    return PackForm(frozenset(fields), values)


def _compact(node: Any, defs: dict[str, Any]) -> Any:
    """Inline references and drop titles, defaults and null branches. Unfilled fields are simply left out."""
    if isinstance(node, list):
        return [_compact(n, defs) for n in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = {k: v for k, v in defs[node["$ref"].rsplit("/", 1)[-1]].items() if k != "description"}
        return _compact({**target, **{k: v for k, v in node.items() if k != "$ref"}}, defs)
    if "anyOf" in node:
        options = [o for o in node["anyOf"] if o.get("type") != "null"]
        rest = {k: v for k, v in node.items() if k != "anyOf"}
        if len(options) == 1 or "enum" in _compact(options[0], defs):
            return _compact({**options[0], **rest}, defs)
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in {"$defs", "default", "title"} and not isinstance(value, dict):
            continue
        if key == "$defs" or (key == "default" and value == {}):
            continue
        out[key] = {k: _compact(v, defs) for k, v in value.items()} if key == "properties" else _compact(value, defs)
    return out


def compact_form_schema(base: type[BaseModel], items_field: str, form: PackForm) -> dict[str, Any]:
    """JSON schema of `base`, with its item fields and allowed values limited to `form`."""
    full = base.model_json_schema()
    schema: dict[str, Any] = _compact(full, full.get("$defs", {}))
    properties: dict[str, Any] = schema["properties"][items_field]["items"]["properties"]
    for field in OPTIONAL_FIELDS:
        if field not in form.fields:
            properties.pop(field, None)
    for field, allowed in form.values.items():
        if field in properties:
            properties[field] = {"type": "string", "enum": list(allowed)}
    return schema


def with_form(base: type[M], items_field: str, form: PackForm) -> type[M]:
    """A subclass of `base` that parses the same way but shows the model the smaller schema."""
    schema = compact_form_schema(base, items_field, form)

    def _schema(cls: type[BaseModel], core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> dict[str, Any]:
        return schema

    return type(base.__name__, (base,), {"__module__": base.__module__, "__get_pydantic_json_schema__": classmethod(_schema)})


def build_extraction_schema(packs: Sequence[DomainPack]) -> type[RawExtractionBatch]:
    """The answer form `extract_pages` sends for these packs. Print `.model_json_schema()` to see it."""
    return with_form(RawExtractionBatch, "extractions", pack_form(packs))
