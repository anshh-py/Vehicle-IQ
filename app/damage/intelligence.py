"""Separate damage-intelligence report block builder.

This module assembles the ``damage_intelligence`` section of the vehicle report
from the existing, already-validated damage-intelligence pieces:

* ``app/damage/canonical.py`` — provider-independent canonical damage category.
* ``app/damage/bbox.py`` — validated/normalized bounding box.
* ``app/damage/occupancy.py`` — relative bounding-box occupancy proxy.
* ``app/damage/severity.py`` — transparent heuristic severity with rule ids.

It is a **pure** function of a ``DamageFinding`` and its image metadata: no
database access, no writes, no network, no model inference. It is used by the
report builder (``app/api/v1/reports.py``) to emit a report block that is
fully **separate** from ``condition_assessment`` (unchanged) and from
``pricing_decision`` / ``market_valuation`` / ``ml_prediction`` (independent).

Intentional safeguards (each is enforced and unit-tested):

* Missing image dimensions or an invalid box produce **unavailable** occupancy
  (``valid=False`` with a reason) — never zero.
* Unknown labels stay ``unknown``; no similarity guessing.
* Occupancy is explicitly labeled a **bounding-box proxy**, never physical
  damaged area (no ``cm^2`` claim).
* Severity is explicitly labeled a **heuristic**, never a professional
  inspection.
* No component identity, repair cost, valuation, or pricing inference.
"""

from __future__ import annotations

from typing import Any

from app.damage.bbox import BoxNormalizationResult, normalize_box
from app.damage.canonical import normalize_label
from app.damage.occupancy import OccupancyResult, relative_box_occupancy
from app.damage.severity import SeverityAssessment, assess_severity
from app.images.classification import DIMENSION_METADATA_KEY


def _image_dimensions_from_metadata(image_metadata: Any) -> tuple[int | None, int | None]:
    """Extract ``(width, height)`` from persisted ``image_metadata``.

    Older records may lack dimensions; both values are then ``None`` (which the
    downstream normalizer treats as ``missing_image_dimensions`` — never zero).
    """
    if not isinstance(image_metadata, dict):
        return None, None
    dims = image_metadata.get(DIMENSION_METADATA_KEY)
    if not isinstance(dims, dict):
        return None, None
    width = dims.get("width")
    height = dims.get("height")
    if isinstance(width, bool) or isinstance(height, bool):
        return None, None
    if not isinstance(width, int) or not isinstance(height, int):
        return None, None
    return width, height


def _bounding_box_from_finding(finding: Any) -> tuple[float, float, float, float] | None:
    """Extract a raw pixel-space ``(x1, y1, x2, y2)`` tuple from a finding.

    The persisted ``bounding_box`` is a JSON document of the form
    ``{"x1": ..., "y1": ..., "x2": ..., "y2": ..., "coordinate_space": "original_image_pixels"}``.
    Malformed documents yield ``None`` (invalid downstream, never fabricate).
    """
    bbox = getattr(finding, "bounding_box", None)
    if not isinstance(bbox, dict):
        return None
    try:
        coords = (float(bbox["x1"]), float(bbox["y1"]), float(bbox["x2"]), float(bbox["y2"]))
    except (KeyError, TypeError, ValueError):
        return None
    return coords  # type: ignore[return-value]


def _limitations(canonical_value: str, occupancy: OccupancyResult) -> list[str]:
    """Explicit limitations/unavailable-evidence notes for the block."""
    notes: list[str] = []
    if canonical_value == "unknown":
        notes.append("Damage label is not in the canonical vocabulary; category is unknown.")
    if not occupancy.valid:
        notes.append(
            "Relative bounding-box occupancy is unavailable: "
            f"{occupancy.reason or 'n/a'}."
        )
    else:
        notes.append(
            "Relative bounding-box occupancy is a bounding-box proxy, not the "
            "actual damaged surface area and not a physical area."
        )
    notes.append(
        "Severity is a transparent heuristic over category semantics and "
        "bounding-box occupancy; it is not a professional inspection."
    )
    return notes


def build_damage_intelligence(finding: Any, image_metadata: Any) -> dict[str, Any]:
    """Build the ``damage_intelligence`` block for one damage finding.

    Parameters
    ----------
    finding:
        A ``DamageFinding``-like object (has ``damage_type``, ``model_name``,
        ``confidence``, ``bounding_box``, ``image_id``, ``id``).
    image_metadata:
        The associated image's ``image_metadata`` dict (may be ``None`` for
        older records).

    Returns
    -------
    dict
        A stable, serializable, self-describing block. It never invents
        component identity, repair costs, physical area, or a professional
        verdict.
    """
    raw_label = getattr(finding, "damage_type", None)
    provider = getattr(finding, "model_name", None) or ""
    raw_label = raw_label if isinstance(raw_label, str) else ""

    normalized = normalize_label(raw_label, provider)

    width, height = _image_dimensions_from_metadata(image_metadata)
    raw_box = _bounding_box_from_finding(finding)

    norm: BoxNormalizationResult = normalize_box(raw_box, width, height)
    occupancy: OccupancyResult = relative_box_occupancy(raw_box, width, height)
    severity: SeverityAssessment = assess_severity(
        normalized.canonical,
        raw_box,
        width,
        height,
        raw_label=raw_label,
        provider_name=provider,
    )

    return {
        "finding_id": str(getattr(finding, "id", "")),
        "image_id": str(finding.image_id) if getattr(finding, "image_id", None) is not None else None,
        "original_label": raw_label,
        "canonical_category": normalized.canonical.value,
        "known_category": normalized.known,
        "provider_model": provider,
        "confidence": getattr(finding, "confidence", None),
        "bounding_box": {
            "valid": norm.valid,
            "reason": norm.reason,
            "normalized": list(norm.normalized) if norm.normalized is not None else None,
            "raw": list(norm.raw_box) if norm.raw_box is not None else None,
            "image_width": norm.image_width,
            "image_height": norm.image_height,
        },
        "relative_box_occupancy": {
            "value": occupancy.relative_box_occupancy,
            "valid": occupancy.valid,
            "reason": occupancy.reason,
        },
        "severity": {
            "level": severity.severity.value,
            "basis": severity.basis.value,
            "rule_ids": list(severity.rule_ids),
            "explanation": severity.explanation,
        },
        "limitations": _limitations(normalized.canonical.value, occupancy),
    }
