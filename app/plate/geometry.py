"""Crop extraction for number-plate regions.

This module converts a validated plate bbox into an actual image crop. It
reuses the same PIL-based loading convention as ``app.ocr.preprocessing``
(EXIF transpose + RGB conversion) so pixel coordinates stay consistent with
the preprocessed image that upstream stages operate on.

Perspective correction and deskew are intentionally NOT implemented here; that
is a later, separately gated milestone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from app.plate import bbox as bbox_ops
from app.plate.core import PlateInputError


MIN_CROP_WIDTH = 32
MIN_CROP_HEIGHT = 16


@dataclass(frozen=True)
class PlateCrop:
    """A cropped plate region plus its provenance metadata.

    Attributes:
        image: The cropped RGB image (PIL Image), in the EXIF-transposed RGB
            coordinate system described in :mod:`app.plate.core`.
        metadata: Describes the original bbox, the padded bbox actually used,
            and the final crop dimensions. ``image_size`` and all bbox
            coordinates refer to the EXIF-transposed RGB image.
    """

    image: Image.Image
    metadata: dict[str, Any] = field(default_factory=dict)


def load_image(content: bytes) -> Image.Image:
    """Decode image bytes into an EXIF-transposed RGB PIL image.

    Raises:
        PlateInputError: If the bytes are not a decodable/unsupported image.
    """
    try:
        with Image.open(BytesIO(content)) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PlateInputError("Image could not be decoded.") from exc


def extract_plate_crop(
    content: bytes,
    bbox,
    *,
    proportion: float = 0.08,
    max_pad: float | None = None,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> PlateCrop:
    """Extract a validated, padded crop for a plate bbox.

    Coordinate-system contract: the bbox is interpreted in the EXIF-transposed
    RGB image coordinate system. The image is first decoded with
    :func:`load_image` (which applies ``ImageOps.exif_transpose`` then
    ``convert("RGB")``); the bbox is then validated against the dimensions of
    that transposed image, so coordinates can never drift from the real image
    the crop is cut from. ``metadata["image_size"]`` likewise refers to the
    EXIF-transposed image.

    If the resulting crop is smaller than ``min_width`` x ``min_height`` the
    crop is rejected with :class:`PlateInputError` rather than silently
    stretched.

    Raises:
        PlateInputError: For corrupt/unsupported images or undersized crops.
        PlateBBoxError: For degenerate, non-finite, or out-of-bounds boxes.
    """
    image = load_image(content)
    width, height = image.size
    x1, y1, x2, y2 = bbox_ops.validate_bbox(bbox, image_width=width, image_height=height)
    cx1, cy1, cx2, cy2 = bbox_ops.pad_bbox(
        (x1, y1, x2, y2),
        image_width=width,
        image_height=height,
        proportion=proportion,
        max_pad=max_pad,
    )

    crop_width = cx2 - cx1
    crop_height = cy2 - cy1
    if crop_width < min_width or crop_height < min_height:
        raise PlateInputError(
            f"Plate crop {crop_width}x{crop_height} is smaller than the minimum "
            f"crop of {min_width}x{min_height}; refusing to stretch."
        )

    cropped = image.crop((cx1, cy1, cx2, cy2))

    metadata = {
        "original_bbox_xyxy_pixels": [float(x1), float(y1), float(x2), float(y2)],
        "padded_bbox_xyxy_pixels": [cx1, cy1, cx2, cy2],
        "crop_size": {"width": crop_width, "height": crop_height},
        "image_size": {"width": width, "height": height},
    }
    return PlateCrop(image=cropped, metadata=metadata)
