"""Relative bounding-box occupancy for validated damage detections.

This module computes a small, deterministic proxy for how much of the
*original image* is enclosed by a damage detection's bounding rectangle:

    relative_box_occupancy = ((x2 - x1) * (y2 - y1)) / (width * height)

It is strictly a **bounding-box occupancy proxy** — the area of the axis
aligned rectangle around a detection divided by the original image area. It is
*not* the actual damaged surface area, *not* a damage severity score, and
*not* a physical area (no ``cm^2``/``m^2`` claim). It is expressed as the
fraction ``[0, 1]`` of the image the bounding rectangle occupies.

Rationale (see M-A.3 / M-A.4):

* The metric is scale-invariant under aspect-preserving resize of the source
  image because both numerator and denominator are derived from the same pixel
  space. Different image resolutions/aspect ratios are therefore comparable
  only as *relative occupancy*, never as absolute area.
* All validation is delegated to ``app/damage/bbox.py:normalize_box`` — this
  module never duplicates box validation. Occupancy is computed only when
  normalization succeeds; otherwise an explicit invalid result with a reason
  is returned.

Contract:

* Accepts a raw pixel-space ``xyxy`` box and the original image dimensions.
* Reuses ``normalize_box``; does not re-validate.
* Computes occupancy only when normalization succeeds.
* Returns an explicit unavailable/invalid result (``valid=False``) with a
  reason when image dimensions are missing/invalid, normalization fails, or
  the resulting ratio is non-finite or outside ``[0, 1]``.
* Preserves the raw coordinates and the normalized box in the result.
* The stable field name is ``relative_box_occupancy``.
* The internal calculation is **not rounded**. If serialization needs
  rounding, the caller round at the display boundary; the value returned and
  stored by ``as_dict`` is the exact float64 result, so it is reproducible.
* Aggregation is *not* performed here: this computes per-finding occupancy
  only. No summation, union, or maximum across findings is computed. Overlapping
  boxes remain independent findings.

No severity, component, or repair-cost inference happens here. Confidence is
never used as a severity signal or an area multiplier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from app.damage.bbox import BoxNormalizationResult, normalize_box


@dataclass(frozen=True)
class OccupancyResult:
    """Outcome of computing relative bounding-box occupancy for one box.

    ``valid`` is ``True`` only when ``relative_box_occupancy`` is a finite
    value in ``[0, 1]``. When ``valid`` is ``False``, ``relative_box_occupancy``
    is ``None`` and ``reason`` explains why. ``raw_box`` and
    ``normalized_box`` preserve provenance.
    """

    relative_box_occupancy: float | None
    valid: bool
    reason: str | None
    normalized_box: tuple[float, float, float, float] | None
    raw_box: tuple[float, float, float, float] | None
    image_width: int | None
    image_height: int | None

    def as_dict(self) -> dict[str, object]:
        """Stable serialization for storage/debugging.

        The occupancy value is the exact computed float64; it is not rounded.
        Float64 (~15 significant decimal digits) is sufficient for
        reproducibility.
        """
        return {
            "relative_box_occupancy": self.relative_box_occupancy,
            "valid": self.valid,
            "reason": self.reason,
            "normalized_box": list(self.normalized_box) if self.normalized_box is not None else None,
            "raw_box": list(self.raw_box) if self.raw_box is not None else None,
            "image_width": self.image_width,
            "image_height": self.image_height,
        }


def relative_box_occupancy(
    box: Sequence[float] | None,
    image_width: int | None,
    image_height: int | None,
) -> OccupancyResult:
    """Compute the relative bounding-box occupancy of a damage detection.

    Parameters
    ----------
    box:
        Raw pixel-space ``xyxy`` box ``(x1, y1, x2, y2)`` as produced by a
        provider (see ``app/damage/bbox.py``).
    image_width, image_height:
        Original image dimensions (positive integers).

    Returns
    -------
    OccupancyResult
        ``relative_box_occupancy`` is ``(x2 - x1) * (y2 - y1) / (width * height)``
        when the box normalizes successfully within valid image dimensions; the
        ratio is guaranteed finite and within ``[0, 1]``. Otherwise the result
        is invalid with a reason.
    """
    norm: BoxNormalizationResult = normalize_box(box, image_width, image_height)
    if not norm.valid:
        return OccupancyResult(
            relative_box_occupancy=None,
            valid=False,
            reason=norm.reason,
            normalized_box=None,
            raw_box=norm.raw_box,
            image_width=image_width,
            image_height=image_height,
        )

    # normalize_box guarantees dims are positive ints, so the denominator is
    # strictly positive here; guard anyway per the explicit contract.
    image_area = float(image_width) * float(image_height)
    if not (image_area > 0.0 and math.isfinite(image_area)):
        return OccupancyResult(
            relative_box_occupancy=None,
            valid=False,
            reason="invalid_image_dimensions",
            normalized_box=norm.normalized,
            raw_box=norm.raw_box,
            image_width=image_width,
            image_height=image_height,
        )

    x1, y1, x2, y2 = norm.normalized  # type: ignore[misc]
    box_area = (x2 - x1) * (y2 - y1)
    ratio = box_area / image_area

    if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
        return OccupancyResult(
            relative_box_occupancy=None,
            valid=False,
            reason="ratio_out_of_bounds",
            normalized_box=norm.normalized,
            raw_box=norm.raw_box,
            image_width=image_width,
            image_height=image_height,
        )

    return OccupancyResult(
        relative_box_occupancy=ratio,
        valid=True,
        reason=None,
        normalized_box=norm.normalized,
        raw_box=norm.raw_box,
        image_width=image_width,
        image_height=image_height,
    )
