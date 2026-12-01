"""Provider-independent canonical damage vocabulary for Vehicle IQ.

Vehicle IQ receives damage classifications from two independent providers that
do **not** share a label vocabulary:

* Local YOLO11m checkpoint (``app/damage/inference.py``): em-dash labels
  ``dent``, ``scratch``, ``crack``, ``shattered_glass``,
  ``broken_lamp``, ``flat_tire``.
* External Gradio Space (``app/damage/gradio_provider.py``): space-separated
  labels ``dent``, ``paint scratch``, ``hole``, ``torn``,
  ``lost parts``, ``broken glass``, ``broken lamp``, plus the sentinel
  ``no damage``.

This module maps the documented labels of both providers onto one canonical
vocabulary so downstream consumers can reason about damage types without
knowing which provider produced them. Canonical serialization is stable: the
enum member value is the canonical string, so ``CanonicalDamageType.DENT.value
== "dent"`` always.

Contract:

* Matching is **case-insensitive** and **whitespace-safe**: leading/trailing
  whitespace is stripped and internal runs of whitespace are collapsed.
  Underscores and spaces are treated as equivalent separators, so
  ``"Shattered  Glass"``, ``"shattered_glass"`` and ``"shattered glass"`` all
  resolve to ``ShatteredGlass``.
* The **original provider label is always preserved** in the result.
* **Provider identity is always preserved** (caller passes it in, unchanged).
* Labels that are not in the documented mapping resolve to ``unknown`` and the
  raw value is retained; no similarity-based guessing is ever performed.
* No severity, component, or affected-area inference happens here.

The two documented non-damage sentinel ``"no damage"`` is recognised as such
(marked ``is_no_damage=True``) and still normalizes to ``unknown`` because it
is * not* a canonical damage category. The provider layer already filters it,
so it should rarely reach this module, but the distinction is kept explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

_WHITESPACE_RE = re.compile(r"\s+")


class CanonicalDamageType(str, Enum):
    """Canonical damage categories shared by all providers."""

    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    SHATTERED_GLASS = "shattered_glass"
    BROKEN_LAMP = "broken_lamp"
    FLAT_TIRE = "flat_tire"
    LOST_PARTS = "lost_parts"
    TORN = "torn"
    HOLE = "hole"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


def _canonical_key(raw: str) -> str:
    """Normalize a label for matching: strip, collapse whitespace, lowercase.

    Underscores and spaces are treated as equivalent separators so provider
    label styles (``broken_lamp`` vs ``"broken lamp"``) compare equal. This is
    a pure lexical canonicalization, *not* a similarity heuristic.
    """
    collapsed = _WHITESPACE_RE.sub(" ", raw.strip()).casefold()
    return collapsed.replace("_", " ")


# Canonical key -> canonical type. Keys are produced by ``_canonical_key``.
_DAMAGE_LABEL_MAP: dict[str, CanonicalDamageType] = {
    "dent": CanonicalDamageType.DENT,
    "scratch": CanonicalDamageType.SCRATCH,
    "paint scratch": CanonicalDamageType.SCRATCH,
    "crack": CanonicalDamageType.CRACK,
    "shattered glass": CanonicalDamageType.SHATTERED_GLASS,
    "broken glass": CanonicalDamageType.SHATTERED_GLASS,
    "broken lamp": CanonicalDamageType.BROKEN_LAMP,
    "flat tire": CanonicalDamageType.FLAT_TIRE,
    "lost parts": CanonicalDamageType.LOST_PARTS,
    "torn": CanonicalDamageType.TORN,
    "hole": CanonicalDamageType.HOLE,
}

# The external Space's non-damage sentinel. Canonicalizes to ``unknown`` (it is
# not a damage category) but is flagged so callers can distinguish a known
# clean-vehicle sentinel from a genuinely unrecognized label.
NO_DAMAGE_SENTINELS: frozenset[str] = frozenset({"no damage"})


@dataclass(frozen=True)
class NormalizedDamageLabel:
    """Result of mapping one provider label onto the canonical vocabulary."""

    raw_label: str
    provider_name: str
    canonical: CanonicalDamageType
    known: bool
    is_no_damage: bool = False


def normalize_label(raw_label: str, provider_name: str = "") -> NormalizedDamageLabel:
    """Map a provider damage label to a canonical type.

    ``provider_name`` is preserved verbatim in the result (default ``""``).
    The raw label is never discarded, even for unknown inputs.
    """
    if not isinstance(raw_label, str):
        canonical = CanonicalDamageType.UNKNOWN
        return NormalizedDamageLabel(
            raw_label=raw_label,
            provider_name=provider_name,
            canonical=canonical,
            known=False,
            is_no_damage=False,
        )

    key = _canonical_key(raw_label)
    if key in NO_DAMAGE_SENTINELS:
        return NormalizedDamageLabel(
            raw_label=raw_label,
            provider_name=provider_name,
            canonical=CanonicalDamageType.UNKNOWN,
            known=False,
            is_no_damage=True,
        )
    canonical = _DAMAGE_LABEL_MAP.get(key)
    if canonical is None:
        return NormalizedDamageLabel(
            raw_label=raw_label,
            provider_name=provider_name,
            canonical=CanonicalDamageType.UNKNOWN,
            known=False,
            is_no_damage=False,
        )
    return NormalizedDamageLabel(
        raw_label=raw_label,
        provider_name=provider_name,
        canonical=canonical,
        known=True,
        is_no_damage=False,
    )
