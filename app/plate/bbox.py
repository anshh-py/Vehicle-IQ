"""Bounding-box validation and proportional padding for plate regions.

Coordinate-system contract
==========================
All coordinates in this module are expressed in the **EXIF-transposed RGB
image coordinate system** -- the coordinate space of the image produced by
applying ``ImageOps.exif_transpose`` followed by ``convert("RGB")`` to the
raw file bytes. This matches the convention used for the plate crop pipeline
(``geometry``) and is distinct from raw file-byte pixel space.

Detector input dimensions and the returned bbox coordinates must refer to the
exact same EXIF-transposed image. Validation rejects boxes that are
non-finite, reversed, degenerate, or outside the transposed image bounds.
Padding is proportional to the box size and is clamped to the image edges.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from app.plate.core import PlateBBoxError


def _coerce_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise PlateBBoxError("bbox must be a sequence of four numbers.")
    try:
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError):
        raise PlateBBoxError("bbox must contain only numeric values.") from None

    if not all(math.isfinite(value) for value in values):
        raise PlateBBoxError("bbox contains non-finite (NaN/infinity) coordinates.")

    x1, y1, x2, y2 = values
    if not (x1 < x2 and y1 < y2):
        raise PlateBBoxError("bbox must satisfy x1 < x2 and y1 < y2.")
    return values


def validate_bbox(
    bbox: Sequence[float], *, image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    """Validate a bbox against the EXIF-transposed image dimensions.

    Args:
        bbox: ``(x1, y1, x2, y2)`` in EXIF-transposed RGB image pixels.
        image_width: Width of the EXIF-transposed image in pixels.
        image_height: Height of the EXIF-transposed image in pixels.

    Returns:
        The validated bbox as a tuple of floats (for downstream chaining).

    Raises:
        PlateBBoxError: If the box is degenerate, non-finite, or falls
            outside the EXIF-transposed image boundaries.
    """
    if image_width <= 0 or image_height <= 0:
        raise PlateBBoxError("image dimensions must be positive.")
    values = _coerce_bbox(bbox)
    x1, y1, x2, y2 = values
    if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
        raise PlateBBoxError("bbox extends outside the image boundaries.")
    return values


def proportion_min_side(bbox: Sequence[float], *, proportion: float) -> float:
    """Return a padding amount proportional to the bbox's shorter side."""
    x1, y1, x2, y2 = _coerce_bbox(bbox)
    side = min(x2 - x1, y2 - y1)
    return side * proportion


def pad_bbox(
    bbox: Sequence[float],
    *,
    image_width: int,
    image_height: int,
    proportion: float = 0.08,
    max_pad: float | None = None,
) -> tuple[int, int, int, int]:
    """Pad a bbox proportionally and clamp it to the image edges.

    The pad amount is ``proportion * min(box width, box height)``, optionally
    capped by ``max_pad``. The result is clamped to the image bounds and
    rounded outward to integer pixel coordinates so the crop box is stable.

    Returns:
        An integer ``(x1, y1, x2, y2)`` crop box, always within the image.
    """
    if proportion < 0:
        raise PlateBBoxError("padding proportion must be non-negative.")
    if max_pad is not None and max_pad < 0:
        raise PlateBBoxError("max_pad must be non-negative.")

    x1, y1, x2, y2 = validate_bbox(bbox, image_width=image_width, image_height=image_height)
    pad = proportion_min_side((x1, y1, x2, y2), proportion=proportion)
    if max_pad is not None:
        pad = min(pad, max_pad)

    cx1 = max(0, math.floor(x1 - pad))
    cy1 = max(0, math.floor(y1 - pad))
    cx2 = min(image_width, math.ceil(x2 + pad))
    cy2 = min(image_height, math.ceil(y2 + pad))
    return cx1, cy1, cx2, cy2
