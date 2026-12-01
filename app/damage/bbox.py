"""Normalization and validation for pixel-space damage bounding boxes.

Vehicle IQ stores damage detections as pixel-space ``xyxy`` boxes in
``original_image_pixels`` coordinates (see ``app/api/v1/damage.py`` and the
``DamageFinding.bounding_box`` column). Different providers emit boxes with
different guarantees:

* The external Gradio Space clips and orders coordinates while converting
  normalized YOLO boxes to pixels (``app/damage/gradio_provider.py``).
* The local YOLO11m checkpoint passes ``boxes.xyxy`` through as-is
  (``app/damage/inference.py``). These are *not* guaranteed to be clipped to
  the image bounds or ordered (``x2 >= x1``).

Before any downstream metric (for example the relative area ratio from
M-A.3) can be computed, boxes must be normalized to a well-defined contract.
This module is a pure, side-effect-free utility for that step. It never
mutates the provider's original response; the raw coordinates stay available
for debugging and provenance.

Contract:

* Accepts an existing pixel-space ``xyxy`` box and the original image
  ``width``/``height`` (positive integers).
* Returns a ``BoxNormalizationResult`` that is either valid (with a clipped,
  ordered, in-bounds normalized box) or explicitly invalid (with a reason).
* Rejects malformed, non-finite, reversed (``x2 < x1`` / ``y2 < y1``),
  zero-area, negative-area, fully out-of-bounds boxes, and invalid or missing
  image dimensions. Reversed coordinates are never silently swapped into a
  valid box.
* Clips partially out-of-bounds coordinates to the image boundaries.
* Preserves the original raw coordinates in the result.

No severity, component, or affected-area inference happens here, and no image
area ratio is computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BoxNormalizationResult:
    """Outcome of normalizing one bounding box.

    ``valid`` is ``True`` only when a usable, clipped, in-bounds box was
    produced. When ``valid`` is ``False``, ``normalized`` is ``None`` and
    ``reason`` explains why. ``raw_box`` always carries the caller's original
    coordinates verbatim for provenance.
    """

    valid: bool
    reason: str | None
    normalized: tuple[float, float, float, float] | None
    raw_box: tuple[float, float, float, float] | None
    image_width: int | None
    image_height: int | None

    def as_dict(self) -> dict[str, object]:
        """Stable serialization for storage/debugging."""
        return {
            "valid": self.valid,
            "reason": self.reason,
            "normalized": list(self.normalized) if self.normalized is not None else None,
            "raw_box": list(self.raw_box) if self.raw_box is not None else None,
            "image_width": self.image_width,
            "image_height": self.image_height,
        }


VALID_BOX_KEYS = ("x1", "y1", "x2", "y2")


def normalize_box(
    box: Sequence[float] | None,
    image_width: int | None,
    image_height: int | None,
) -> BoxNormalizationResult:
    """Normalize a pixel-space ``xyxy`` box against an image's dimensions.

    Parameters
    ----------
    box:
        Expected to be a sequence of four finite numbers ``(x1, y1, x2, y2)``
        in original-image pixel coordinates. A value that is not a sequence of
        four numbers yields an invalid result.
    image_width, image_height:
        The original image dimensions (positive integers). ``None`` or
        non-positive values (older records with missing dimensions) yield an
        invalid result.
    """
    if image_width is None or image_height is None:
        return _invalid("missing_image_dimensions", box, image_width, image_height)
    if not (isinstance(image_width, int) and isinstance(image_height, int)):
        return _invalid("invalid_image_dimensions", box, image_width, image_height)
    if image_width <= 0 or image_height <= 0:
        return _invalid("invalid_image_dimensions", box, image_width, image_height)

    if box is None:
        return _invalid("malformed_box", None, image_width, image_height)
    try:
        coords = tuple(float(value) for value in box)
    except (TypeError, ValueError):
        return _invalid("malformed_box", None, image_width, image_height)
    if len(coords) != 4:
        return _invalid("malformed_box", box, image_width, image_height)
    if not all(math.isfinite(value) for value in coords):
        return _invalid("non_finite", box, image_width, image_height)

    x1, y1, x2, y2 = coords

    # Reversed coordinates are invalid; never silently swap them.
    if x2 < x1 or y2 < y1:
        return _invalid("reversed", coords, image_width, image_height)

    # Zero-area and negative-area boxes are invalid.
    if x2 == x1 or y2 == y1:
        return _invalid("zero_area", coords, image_width, image_height)

    # Fully out-of-bounds: no intersection with the image rectangle.
    if x2 <= 0 or y2 <= 0 or x1 >= image_width or y1 >= image_height:
        return _invalid("out_of_bounds", coords, image_width, image_height)

    # Clip partially out-of-bounds coordinates to the image boundaries.
    nx1 = max(0.0, x1)
    ny1 = max(0.0, y1)
    nx2 = min(float(image_width), x2)
    ny2 = min(float(image_height), y2)

    if nx2 <= nx1 or ny2 <= ny1:
        return _invalid("degenerate_after_clip", coords, image_width, image_height)

    return BoxNormalizationResult(
        valid=True,
        reason=None,
        normalized=(nx1, ny1, nx2, ny2),
        raw_box=coords,
        image_width=image_width,
        image_height=image_height,
    )


def _invalid(
    reason: str,
    raw_box: Sequence[float] | None,
    image_width: int | None,
    image_height: int | None,
) -> BoxNormalizationResult:
    raw: tuple[float, float, float, float] | None = None
    if raw_box is not None:
        try:
            raw = tuple(float(value) for value in raw_box)
        except (TypeError, ValueError):
            raw = None
    return BoxNormalizationResult(
        valid=False,
        reason=reason,
        normalized=None,
        raw_box=raw,
        image_width=image_width,
        image_height=image_height,
    )
