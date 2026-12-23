# Contributing

The most useful contribution is sector knowledge: a role, a qualifier or a whole sector we do not cover yet.

## Suggest a value

Look at `run.rejected`. When the model uses a value a pack does not list, it is recorded there with the reason `value_not_in_pack` and the value's name. If that value belongs in the sector, [suggest it](https://github.com/analystai-hq/analystai-extract/issues/new?template=suggest-a-value.yml) with a sentence showing it in use.

You do not have to wait for us. Add it in your own code:

```python
from analystai_extract import get_domain_pack

pack = get_domain_pack("real_estate").extend(party_roles=["sublessor"], canonical_metrics=["parking_ratio"])
```

## Suggest a sector

A sector is one file. No Python needed.

Copy [`real_estate.toml`](src/ata_extract/domains/real_estate.toml) in the same folder, name it after your sector, and change:

1. **`domain` and `title`:** `domain` must match the file name.
2. **`instructions`:** what to look for, and what is easy to confuse.
3. **`canonical_metrics`:** the names each figure should be filed under.
4. **`fields`:** the optional blanks this sector needs. Leave out the rest, because every field costs tokens on every call.
5. **`categories`, `party_roles`, `qualifiers`:** the allowed answers. Use existing names where they fit, or add your own in lower case with underscores.
6. **`examples`:** a short invented passage with its correct answers. Do not paste text from a private document.

The library finds the file by itself, and the tests check it.

## What we check before merging

- A value earns its place when a real document uses it and no listed value already means the same thing.
- Every quote in the example is found word for word in its passage. The tests check this for each pack.
- Existing sectors do not get worse on the public benchmark. We run that ourselves, so you need no API key.

```bash
uvx ruff check .
uv run --with mypy mypy --strict src
uv run --with pytest --with pytest-asyncio python -m pytest -q
```
