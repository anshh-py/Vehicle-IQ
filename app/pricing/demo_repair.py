"""Deterministic, rule-based **Indicative Demo Repair Allowance**.

This is a presentation-only, customer-facing *demo* path. It is NOT a
verified repair quote, a workshop estimate, an evidence-backed price, or a
professional appraisal. It consumes the existing damage findings (canonical
type, severity, confidence) purely as inputs to a fixed, transparent banding
rule.

The strict evidence-backed estimator (``app/damage/repair_estimator.py``) and
its eligibility rules are left fully intact. Nothing here activates unverified
OEM catalogue records or fabricates workshop evidence.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from app.damage.canonical import CanonicalDamageType, normalize_label

# --------------------------------------------------------------------------- #
# Pricing bands (INR). Lower==upper represents a single approximate allowance.
# --------------------------------------------------------------------------- #
BAND_MINOR_COSMETIC = (Decimal("10000"), Decimal("10000"))
BAND_MORE_COSMETIC = (Decimal("20000"), Decimal("20000"))
BAND_MIXED = (Decimal("25000"), Decimal("50000"))

INSPECTION_WARNING = (
    "Unavailable — professional inspection required. Severe, structural, "
    "safety-critical or otherwise high-risk damage cannot be demo-priced."
)

# Safety-critical / high-risk canonical types: never given a demo price.
SAFETY_CRITICAL_TYPES = frozenset({
    CanonicalDamageType.SHATTERED_GLASS,
    CanonicalDamageType.BROKEN_LAMP,
    CanonicalDamageType.FLAT_TIRE,
    CanonicalDamageType.TORN,
    CanonicalDamageType.HOLE,
})

# Repairable structural / non-cosmetic types push a mix into the upper band.
STRUCTURAL_REPAIRABLE_TYPES = frozenset({
    CanonicalDamageType.CRACK,
    CanonicalDamageType.LOST_PARTS,
})

COSMETIC_TYPES = frozenset({
    CanonicalDamageType.DENT,
    CanonicalDamageType.SCRATCH,
})


def _finding_canonical(finding: dict[str, Any]) -> CanonicalDamageType:
    """Map one finding to its canonical damage type (never guessed)."""
    raw = finding.get("damage_type")
    if not isinstance(raw, str) or not raw.strip():
        return CanonicalDamageType.UNKNOWN
    return normalize_label(raw).canonical


def _finding_severity_level(finding: dict[str, Any]) -> str | None:
    """Extract a severity level string if present and parseable."""
    raw = finding.get("severity")
    if isinstance(raw, dict):
        raw = raw.get("level")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().casefold()
    return None


def _distinct_finding_canonicals(findings: list[dict[str, Any]]) -> list[CanonicalDamageType]:
    """Canonical types for the findings, deduplicated by (image, canonical).

    Duplicate detections of the same damage type on the same image are counted
    once so they cannot inflate the allowance. Confidence is never treated as
    a physical damage measurement.
    """
    seen: set[tuple[Any, str]] = set()
    result: list[CanonicalDamageType] = []
    for finding in findings:
        canonical = _finding_canonical(finding)
        image_id = finding.get("image_id")
        key = (image_id, canonical.value)
        if key in seen:
            continue
        seen.add(key)
        result.append(canonical)
    return result


def compute_demo_repair_allowance(
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute a deterministic rule-based demo repair allowance.

    ``findings`` is a list of dicts, each with ``damage_type`` (raw label) and
    optional ``severity`` / ``image_id`` / ``confidence`` fields.

    Returns a dict with ``status`` one of:

    * ``"available"`` — an indicative allowance band is provided.
    * ``"unavailable"`` — severe / structural / safety-critical / high-risk
      damage; professional inspection required, no demo price.
    * ``"no_findings"`` — nothing detected; no arbitrary cost is produced.
    * ``"no_classifiable_findings"`` — only unknown/unparseable labels.

    The result is always labelled as a rule-based demo estimate and never as a
    verified quote or evidence-backed price.
    """
    if not findings:
        return {
            "status": "no_findings",
            "is_demo": True,
            "is_evidence_backed": False,
            "allowance_range_inr": None,
            "representative_inr": None,
            "explanation": (
                "No damage findings were recorded, so no indicative repair "
                "allowance is computed."
            ),
            "requires_professional_inspection": False,
            "warning": None,
        }

    # Safety-critical / high-risk findings never receive a demo price.
    for finding in findings:
        if _finding_canonical(finding) in SAFETY_CRITICAL_TYPES:
            return {
                "status": "unavailable",
                "is_demo": True,
                "is_evidence_backed": False,
                "allowance_range_inr": None,
                "representative_inr": None,
                "explanation": (
                    "A safety-critical or high-risk damage type was detected. "
                    "No demo price is offered."
                ),
                "requires_professional_inspection": True,
                "warning": INSPECTION_WARNING,
            }
        if _finding_severity_level(finding) == "severe":
            return {
                "status": "unavailable",
                "is_demo": True,
                "is_evidence_backed": False,
                "allowance_range_inr": None,
                "representative_inr": None,
                "explanation": (
                    "Severe damage was classified. No demo price is offered."
                ),
                "requires_professional_inspection": True,
                "warning": INSPECTION_WARNING,
            }

    canonicals = _distinct_finding_canonicals(findings)
    classified = [c for c in canonicals if c is not CanonicalDamageType.UNKNOWN]
    if not classified:
        return {
            "status": "no_classifiable_findings",
            "is_demo": True,
            "is_evidence_backed": False,
            "allowance_range_inr": None,
            "representative_inr": None,
            "explanation": (
                "The recorded damage labels are not in the canonical vocabulary, "
                "so no rule-based allowance is computed."
            ),
            "requires_professional_inspection": False,
            "warning": None,
        }

    cosmetic_count = sum(1 for c in classified if c in COSMETIC_TYPES)
    structural_count = sum(1 for c in classified if c in STRUCTURAL_REPAIRABLE_TYPES)

    if structural_count > 0:
        low, high = BAND_MIXED
        band_key = "mixed"
        band_label = "Multiple mixed findings (dents, scratches, cracks or missing parts)"
        contributing = [
            CanonicalDamageType(c).value
            for c in classified
            if c in COSMETIC_TYPES or c in STRUCTURAL_REPAIRABLE_TYPES
        ]
    elif cosmetic_count >= 4:
        low, high = BAND_MORE_COSMETIC
        band_key = "more_cosmetic"
        band_label = "Multiple scratches and dents"
        contributing = [CanonicalDamageType(c).value for c in classified if c in COSMETIC_TYPES]
    elif cosmetic_count >= 2:
        low, high = BAND_MINOR_COSMETIC
        band_key = "minor_cosmetic"
        band_label = "2–3 minor scratches/cosmetic findings"
        contributing = [CanonicalDamageType(c).value for c in classified if c in COSMETIC_TYPES]
    else:
        # A single cosmetic finding is not covered by the multi-finding demo
        # band rules; no indicative amount is invented for it.
        return {
            "status": "unavailable",
            "is_demo": True,
            "is_evidence_backed": False,
            "allowance_range_inr": None,
            "representative_inr": None,
            "explanation": (
                "The recorded finding is a single cosmetic item, which is not "
                "covered by the multi-finding demo band. No indicative amount is "
                "estimated; obtain a professional repair assessment."
            ),
            "requires_professional_inspection": True,
            "warning": INSPECTION_WARNING,
        }

    contributing = sorted(set(contributing))
    representative = (low + high) / Decimal("2")
    if low == high:
        range_text = f"approximately ₹{low:,.0f}"
    else:
        range_text = f"₹{low:,.0f}–₹{high:,.0f}"

    return {
        "status": "available",
        "is_demo": True,
        "is_evidence_backed": False,
        "allowance_range_inr": [str(low), str(high)],
        "representative_inr": str(representative),
        "band": band_key,
        "band_label": band_label,
        "range_text": range_text,
        "contributed_findings": contributing,
        "explanation": (
            f"Rule-based demo allowance ({band_label}): {range_text}. "
            "Detected findings that contributed: "
            + (", ".join(contributing) if contributing else "none")
            + "."
        ),
        "requires_professional_inspection": False,
        "warning": (
            "This is a rule-based demo estimate, not a verified repair quote, "
            "workshop estimate, or evidence-backed price. Actual repair costs "
            "require component identification and professional inspection."
        ),
    }
