"""Plate detection domain types for the Vehicle IQ number-plate pipeline.

This module defines the immutable result type and the typed error hierarchy
for plate processing. It intentionally contains no inference logic: plate
detection itself is executed in the isolated inference environment (M2+).
The types here are shared by bounding-box validation (``bbox``) and crop
extraction (``geometry``), which are pure, dependency-light operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PlateProcessingError(RuntimeError):
    """Base class for all plate-processing errors."""


class PlateInputError(PlateProcessingError):
    """Raised when the input image is corrupt, unsupported, or not decodable."""


class PlateBBoxError(PlateProcessingError):
    """Raised when a bounding box is degenerate, non-finite, or out of image bounds."""


@dataclass(frozen=True)
class PlateDetection:
    """A validated number-plate detection.

    Coordinate system contract
    ==========================
    All bounding boxes in this module (and in ``bbox`` / ``geometry``) are
    expressed in the **EXIF-transposed RGB image coordinate system**: the
    coordinate space of the image produced by applying ``ImageOps.exif_transpose``
    followed by ``convert("RGB")`` to the raw file bytes. x grows right and
    y grows down, measured in pixels of that transposed image.

    Detector input dimensions and the returned bbox coordinates MUST refer to
    the exact same EXIF-transposed image. ``image_width`` / ``image_height``
    are the dimensions of that transposed image, NOT of the raw bytes.

    Attributes:
        bbox_xyxy: The detected plate rectangle as ``(x1, y1, x2, y2)`` in
            EXIF-transposed RGB image pixels.
        confidence: Detector confidence in ``[0.0, 1.0]``.
        detector_id: Stable identifier of the detector/checkpoint that produced
            this detection (e.g. ``"yolov8n_plate_v1"``).
        image_width: Width of the EXIF-transposed image in pixels.
        image_height: Height of the EXIF-transposed image in pixels.
        crop: Optional metadata describing a derived crop (original bbox,
            padded bbox, crop dimensions). Populated by ``geometry``.
    """

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    detector_id: str
    image_width: int
    image_height: int
    crop: dict[str, Any] | None = field(default=None)
