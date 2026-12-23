"""The built-in sectors. Each one is a `.toml` file in this folder; adding a file adds a sector."""

from __future__ import annotations

from importlib.resources import files

from ..contracts import DomainPack, ExtractionDomain
from ..packs import parse_pack


def _load_all() -> dict[str, DomainPack]:
    packs = {
        str(pack.domain): pack
        for entry in files(__name__).iterdir()
        if entry.name.endswith(".toml")
        for pack in [parse_pack(entry.read_text(encoding="utf-8"), name=entry.name)]
    }
    first = [d.value for d in ExtractionDomain]  # Fixed order, so the same request always builds the same prompt
    return {name: packs[name] for name in (*first, *sorted(packs.keys() - set(first)))}


_REGISTRY = _load_all()

FINANCE_PACK = _REGISTRY[ExtractionDomain.FINANCE]
PRIVATE_EQUITY_PACK = _REGISTRY[ExtractionDomain.PRIVATE_EQUITY]
INSTITUTIONAL_LP_PACK = _REGISTRY[ExtractionDomain.INSTITUTIONAL_LP]
MA_PACK = _REGISTRY[ExtractionDomain.MA]
REAL_ASSETS_PACK = _REGISTRY[ExtractionDomain.REAL_ASSETS]
REAL_ESTATE_PACK = _REGISTRY[ExtractionDomain.REAL_ESTATE]


def get_domain_pack(domain: ExtractionDomain | str) -> DomainPack:
    """Return one built-in pack by name, such as "real_estate"."""
    if domain not in _REGISTRY:
        raise ValueError(f"No built-in sector {str(domain)!r}. Choose from {list(_REGISTRY)}, or use load_pack() for your own file.")
    return _REGISTRY[domain]


def get_domain_packs(domains: list[ExtractionDomain | str] | None = None) -> list[DomainPack]:
    """Return selected domain packs, or all built-in packs when `domains` is None."""
    if domains is None:
        return list(_REGISTRY.values())
    if not domains:
        raise ValueError("domains cannot be empty; pass None for all domains.")
    return [get_domain_pack(d) for d in domains]


def list_domains() -> tuple[ExtractionDomain | str, ...]:
    """Return the name of every built-in sector."""
    return tuple(p.domain for p in _REGISTRY.values())


__all__ = [
    "FINANCE_PACK",
    "INSTITUTIONAL_LP_PACK",
    "MA_PACK",
    "PRIVATE_EQUITY_PACK",
    "REAL_ASSETS_PACK",
    "REAL_ESTATE_PACK",
    "get_domain_pack",
    "get_domain_packs",
    "list_domains",
]
