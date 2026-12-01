"""Transparent, evidence-limited damage severity heuristic for Vehicle IQ.

This module assigns a coarse severity level to a damage detection using **only**
evidence that the current system can actually defend:

* the **canonical damage type** (``app/damage/canonical.py``), which encodes
  what the damage *looks like* (a provider label mapped onto the shared
  vocabulary), and
* the **relative bounding-box occupancy** (``app/damage/occupancy.py``), a
  normalized proxy for how much of the original image the detection's bounding
  rectangle encloses.

Intentional limits (these are *features* of the heuristic, not gaps):

* **Confidence is never used.** Detection confidence measures how *sure* the
  model was that the detection exists; it says nothing about the *physical*
  seriousness of the damage. It is therefore not an input to this module at
  all. It is never treated as a severity signal or an area multiplier.
* **Occupancy is a bounding-box proxy, not a physical area.** It is not the
  actual damaged surface area, not a physical area (no ``cm^2``), and not a
  severity score by itself. A large box does **not** prove severe damage.
* **No component inference.** Nothing here infers which vehicle part is damaged.
* **No fabrication.** If the evidence cannot support a classification, the
  result is ``INSUFFICIENT_EVIDENCE`` — never an invented level.

Design
-----
Severity is derived from two independent signals:

1. **Category floor** (semantics of the canonical type). Certain damage types
   indicate structural/functional involvement regardless of how small the
   visible patch is. These types are assigned a floor of ``MODERATE`` and can
   never be ``MINOR``:

       crack, shattered_glass, broken_lamp, flat_tire,
       lost_parts, torn, hole

   Cosmetic types (``dent``, ``scratch``) start at ``MINOR``.

2. **Occupancy extension** (only for cosmetic types). For ``dent``/``scratch``
   with a *valid* occupancy at or above ``MODERATE_OCCUPANCY_THRESHOLD``, the
   level is raised one step from ``MINOR`` to ``MODERATE``. This documents the
   intuition that a visibly large cosmetic patch likely needs more involved
   work. This is a deliberately weak, single-step signal.

Safeguards encoded in the rules:

* ``shattered_glass`` / ``broken_lamp`` / ``flat_tire`` are **never** ``MINOR``
  regardless of how small their box is (category floor).
* A large bounding box never yields ``SEVERE``. ``SEVERE`` is deliberately
  **unreachable** in this heuristic: claiming severe damage would require
  structural/component evidence that this system does not collect. The enum
  member exists to document the full scale and to reserve it for future
  integration, but it is never emitted here.
* Missing/invalid occupancy is **never** treated as zero damage — it is
  recorded as ``occupancy_unavailable`` and the classification is based solely
  on the category floor, with that limitation made explicit.

Every result preserves the evidence that produced it (raw label, provider,
canonical type, the full occupancy result, rule ids) and is deterministic and
independently testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from app.damage.canonical import CanonicalDamageType
from app.damage.occupancy import OccupancyResult, relative_box_occupancy

# --- Documented thresholds and constants ------------------------------------

#: Cosmetic types (dent/scratch) at or above this occupancy are raised one step
#: from MINOR to MODERATE. 0.05 = 5% of the original image area.
#:
#: Limitation: this is a heuristic. Occupancy is a bounding-box proxy, not true
#: surface area, and it depends on how tightly the photograph frames the car (a
#: close-up inflates occupancy for the same real damage). Because of this it can
#: only justify a single upward step to MODERATE, never SEVERE.
MODERATE_OCCUPANCY_THRESHOLD: float = 0.05

#: Canonical types with structural/functional significance: their severity floor
#: is MODERATE and they can never be MINOR.
_HIGH_SIGNIFICANCE_TYPES: frozenset[CanonicalDamageType] = frozenset(
    {
        CanonicalDamageType.CRACK,
        CanonicalDamageType.SHATTERED_GLASS,
        CanonicalDamageType.BROKEN_LAMP,
        CanonicalDamageType.FLAT_TIRE,
        CanonicalDamageType.LOST_PARTS,
        CanonicalDamageType.TORN,
        CanonicalDamageType.HOLE,
    }
)

#: Cosmetic types: they start at MINOR and may be raised one step by large
#: occupancy.
_LOW_SIGNIFICANCE_TYPES: frozenset[CanonicalDamageType] = frozenset(
    {
        CanonicalDamageType.DENT,
        CanonicalDamageType.SCRATCH,
    }
)


class SeverityLevel(str, Enum):
    """Coarse damage severity scale (see module docstring for limits).

    ``SEVERE`` exists to document the full scale and is reserved for future
    evidence sources; the current heuristic never emits it.
    """

    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    def __str__(self) -> str:
        return self.value


class SeverityBasis(str, Enum):
    """What evidence determined the level.

    * ``CATEGORY_FLOOR`` — determined by the canonical type's semantic floor.
    * ``OCCUPANCY_EXTENSION`` — category floor raised one step by large valid
      occupancy (cosmetic types only).
    * ``INSUFFICIENT_EVIDENCE`` — could not be classified; no fabrication.
    """

    CATEGORY_FLOOR = "category_floor"
    OCCUPANCY_EXTENSION = "occupancy_extension"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class SeverityAssessment:
    """Outcome of the severity heuristic for one detection.

    All evidence supporting the classification is preserved: the canonical
    type, the raw provider label, the provider name, the full occupancy result,
    and the rule ids that fired. ``severity`` is deterministic for a given set
    of inputs.
    """

    severity: SeverityLevel
    basis: SeverityBasis
    rule_ids: tuple[str, ...]
    canonical: CanonicalDamageType
    raw_label: str | None
    provider_name: str
    occupancy: OccupancyResult | None
    explanation: str

    def as_dict(self) -> dict[str, object]:
        """Stable serialization for storage/debugging."""
        return {
            "severity": self.severity.value,
            "basis": self.basis.value,
            "rule_ids": list(self.rule_ids),
            "canonical": self.canonical.value,
            "raw_label": self.raw_label,
            "provider_name": self.provider_name,
            "occupancy": self.occupancy.as_dict() if self.occupancy is not None else None,
            "explanation": self.explanation,
        }


def assess_severity(
    canonical: CanonicalDamageType,
    box: tuple[float, float, float, float] | list[float] | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    *,
    raw_label: str | None = None,
    provider_name: str = "",
) -> SeverityAssessment:
    """Assess severity for one canonical damage detection.

    Parameters
    ----------
    canonical:
        The canonical damage type (already mapped via
        ``app/damage/canonical.py``). ``UNKNOWN`` yields
        ``INSUFFICIENT_EVIDENCE``.
    box, image_width, image_height:
        Raw pixel-space ``xyxy`` box and original image dimensions, passed
        through to ``relative_box_occupancy``. ``None``/missing values produce
        an invalid occupancy result, which is recorded as
        ``occupancy_unavailable`` — never treated as zero damage.
    raw_label, provider_name:
        Preserved verbatim for provenance (optional).

    Returns
    -------
    SeverityAssessment
        Deterministic severity outcome with preserved evidence and rule ids.
    """
    occupancy = relative_box_occupancy(box, image_width, image_height)

    # Unknown damage type: there is no semantic basis to classify. Never invent.
    if canonical is CanonicalDamageType.UNKNOWN:
        return SeverityAssessment(
            severity=SeverityLevel.INSUFFICIENT_EVIDENCE,
            basis=SeverityBasis.INSUFFICIENT_EVIDENCE,
            rule_ids=("R-UNKNOWN",),
            canonical=canonical,
            raw_label=raw_label,
            provider_name=provider_name,
            occupancy=occupancy,
            explanation=(
                "Damage type is unknown; no semantic basis for a severity "
                "classification. Returned insufficient_evidence rather than "
                "inventing one."
            ),
        )

    occupancy_note = _occupancy_note(occupancy)
    has_valid_occupancy = occupancy.valid and occupancy.relative_box_occupancy is not None

    # --- High-significance category floor --------------------------------
    if canonical in _HIGH_SIGNIFICANCE_TYPES:
        return SeverityAssessment(
            severity=SeverityLevel.MODERATE,
            basis=SeverityBasis.CATEGORY_FLOOR,
            rule_ids=("R-CAT-FLOOR-HIGH",),
            canonical=canonical,
            raw_label=raw_label,
            provider_name=provider_name,
            occupancy=occupancy,
            explanation=(
                f"Canonical type '{canonical.value}' indicates structural/"
                f"functional significance, so it is floored at moderate and "
                f"can never be minor regardless of box size. Occupancy does not "
                f"downgrade this.{occupancy_note}"
            ),
        )

    # --- Low-significance (cosmetic) category ----------------------------
    if canonical in _LOW_SIGNIFICANCE_TYPES:
        base_rule = ("R-CAT-FLOOR-LOW",)
        if has_valid_occupancy:
            assert occupancy.relative_box_occupancy is not None
            if occupancy.relative_box_occupancy >= MODERATE_OCCUPANCY_THRESHOLD:
                return SeverityAssessment(
                    severity=SeverityLevel.MODERATE,
                    basis=SeverityBasis.OCCUPANCY_EXTENSION,
                    rule_ids=base_rule + ("R-OCC-RAISE-MODERATE",),
                    canonical=canonical,
                    raw_label=raw_label,
                    provider_name=provider_name,
                    occupancy=occupancy,
                    explanation=(
                        f"Cosmetic type '{canonical.value}' floored at minor, "
                        f"raised one step to moderate because valid occupancy "
                        f"{occupancy.relative_box_occupancy:.4f} >= threshold "
                        f"{MODERATE_OCCUPANCY_THRESHOLD}. This is a weak, "
                        f"single-step signal; it can never imply severe."
                    ),
                )
            return SeverityAssessment(
                severity=SeverityLevel.MINOR,
                basis=SeverityBasis.CATEGORY_FLOOR,
                rule_ids=base_rule,
                canonical=canonical,
                raw_label=raw_label,
                provider_name=provider_name,
                occupancy=occupancy,
                explanation=(
                    f"Cosmetic type '{canonical.value}' floored at minor; "
                    f"valid occupancy "
                    f"{occupancy.relative_box_occupancy:.4f} is below threshold "
                    f"{MODERATE_OCCUPANCY_THRESHOLD}, so no upgrade."
                ),
            )
        # Invalid/missing occupancy: keep the category floor, do NOT treat it
        # as zero damage.
        return SeverityAssessment(
            severity=SeverityLevel.MINOR,
            basis=SeverityBasis.CATEGORY_FLOOR,
            rule_ids=base_rule,
            canonical=canonical,
            raw_label=raw_label,
            provider_name=provider_name,
            occupancy=occupancy,
            explanation=(
                f"Cosmetic type '{canonical.value}' floored at minor. "
                f"Occupancy is unavailable ({occupancy.reason or 'n/a'}), so no "
                f"upgrade is possible; this is not treated as zero damage."
            ),
        )

    # Defensive: any canonical member must be in one of the two sets above.
    return SeverityAssessment(
        severity=SeverityLevel.INSUFFICIENT_EVIDENCE,
        basis=SeverityBasis.INSUFFICIENT_EVIDENCE,
        rule_ids=("R-UNDEFINED-CATEGORY",),
        canonical=canonical,
        raw_label=raw_label,
        provider_name=provider_name,
        occupancy=occupancy,
        explanation=(
            f"Canonical type '{canonical.value}' has no defined severity rule; "
            f"returned insufficient_evidence rather than inventing one."
        ),
    )


def _occupancy_note(occupancy: OccupancyResult) -> str:
    """Describe the occupancy evidence state for explanation strings."""
    if occupancy.valid and occupancy.relative_box_occupancy is not None:
        return (
            f" Valid occupancy is "
            f"{occupancy.relative_box_occupancy:.4f}."
        )
    return f" Occupancy is unavailable ({occupancy.reason or 'n/a'})."
