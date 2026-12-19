"""Registry of built-in financial, PE, M&A, real-asset, and real-estate domain packs."""

from __future__ import annotations

from ..contracts import DomainPack, ExtractionDomain
from .finance import FINANCE_PACK
from .institutional_lp import INSTITUTIONAL_LP_PACK
from .ma import MA_PACK
from .private_equity import PRIVATE_EQUITY_PACK
from .real_assets import REAL_ASSETS_PACK
from .real_estate import REAL_ESTATE_PACK

_REGISTRY: dict[ExtractionDomain, DomainPack] = {
    ExtractionDomain.FINANCE: FINANCE_PACK,
    ExtractionDomain.PRIVATE_EQUITY: PRIVATE_EQUITY_PACK,
    ExtractionDomain.INSTITUTIONAL_LP: INSTITUTIONAL_LP_PACK,
    ExtractionDomain.MA: MA_PACK,
    ExtractionDomain.REAL_ASSETS: REAL_ASSETS_PACK,
    ExtractionDomain.REAL_ESTATE: REAL_ESTATE_PACK,
}


def get_domain_pack(domain: ExtractionDomain | str) -> DomainPack:
    """Return the built-in DomainPack for one canonical domain."""
    key = ExtractionDomain(domain)
    return _REGISTRY[key]


def get_domain_packs(domains: list[ExtractionDomain | str] | None = None) -> list[DomainPack]:
    """Return selected domain packs, or all five built-in packs when `domains` is None."""
    if domains is None:
        return list(_REGISTRY.values())
    if not domains:
        raise ValueError("domains cannot be empty; pass None for all domains.")
    return [get_domain_pack(d) for d in domains]


def list_domains() -> tuple[ExtractionDomain, ...]:
    """Return all registered domain keys."""
    return tuple(_REGISTRY.keys())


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
