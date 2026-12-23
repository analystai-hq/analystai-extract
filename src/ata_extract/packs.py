"""Read and write a domain pack as one plain TOML file."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .contracts import DomainPack


def parse_pack(text: str, *, name: str) -> DomainPack:
    """Turn the text of a pack file into a checked `DomainPack`. `name` is only used in error messages."""
    try:
        pack = DomainPack.model_validate(tomllib.loads(text))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{name} is not valid TOML: {exc}") from exc
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'pack'}: {e['msg']}" for e in exc.errors())
        raise ValueError(f"{name} is not a valid domain pack. {problems}") from exc
    for shot in pack.examples:
        for item in shot.extractions:
            if item.verbatim_quote not in shot.text:
                raise ValueError(f"{name}: the example quote {item.verbatim_quote!r} is not word for word in its text.")
    return pack


def load_pack(path: str | Path) -> DomainPack:
    """Load your own sector from a TOML file. Spelling mistakes in field names and values are reported here."""
    return parse_pack(Path(path).read_text(encoding="utf-8"), name=str(path))


def save_pack(pack: DomainPack, path: str | Path) -> Path:
    """Write a pack to a new TOML file, ready to edit. Never overwrites an existing file."""
    target = Path(path)
    with target.open("x", encoding="utf-8") as handle:
        handle.write(format_pack(pack))
    return target


def format_pack(pack: DomainPack) -> str:
    """The TOML text of a pack."""
    data = pack.model_dump(mode="json", exclude_none=True)
    examples = data.pop("examples")
    lines = [f"{key} = {_value(value)}" for key, value in data.items()]
    for shot in examples:
        lines += ["", "[[examples]]", f"text = {_value(shot['text'])}"]
        for item in shot["extractions"]:
            filled = {k: v for k, v in item.items() if v is not None and v != {} and (k, v) != ("qualifier", "unspecified")}
            lines += ["", "[[examples.extractions]]", *(f"{key} = {_value(value)}" for key, value in filled.items())]
    return "\n".join(lines) + "\n"


def _value(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_quote(k)} = {_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        inline = f"[{', '.join(map(_value, value))}]"
        return inline if len(inline) <= 100 else "[\n" + "".join(f"    {_value(v)},\n" for v in value) + "]"
    if isinstance(value, str):
        plain = '"' not in value and "\\" not in value and all(ch == "\n" or ch.isprintable() for ch in value)
        return f'"""\n{value}"""' if plain and "\n" in value else _quote(value)
    return json.dumps(value)


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")
