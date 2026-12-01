"""M3 orchestration: connect isolated plate inference to crop extraction.

This layer is intentionally narrow. It does NOT integrate OCR, does NOT do
registration normalization or validation, and does NOT decide plate eligibility
beyond the ambiguity policy below. Detector confidence is kept distinct from
any future OCR confidence.

Coordinate-system contract: the worker's detections and the crop pipeline both
operate in the EXIF-transposed RGB image coordinate system (see
:mod:`app.plate.core`). This module verifies that the inference dimensions
reported by the worker match the actually decoded (EXIF-transposed) image
before trusting any detection.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.plate.bbox import validate_bbox
from app.plate.core import PlateBBoxError, PlateDetection
from app.plate.geometry import (
    MIN_CROP_HEIGHT,
    MIN_CROP_WIDTH,
    PlateCrop,
    extract_plate_crop,
    load_image,
)
from app.plate.worker import IsolatedPlateProvider, PlateWorkerInvalidResponse


@dataclass(frozen=True)
class PlateOrchestrationResult:
    """Outcome of one detection-to-crop orchestration run.

    Status is one of:

        - ``"plate_detected"``: exactly one valid detection; ``crop`` and
          ``detection`` are populated.
        - ``"no_plate_detected"``: no qualifying detections; no crop.
        - ``"multiple_plates_detected"``: more than one qualifying detection;
          no crop is produced and no highest-confidence selection occurs.
    """

    status: str
    crop: PlateCrop | None = None
    detection: PlateDetection | None = None
    detections: tuple[PlateDetection, ...] = ()
    inference_seconds: float | None = None


def orchestrate_plate_detection(
    content: bytes,
    extension: str,
    provider: IsolatedPlateProvider,
    *,
    proportion: float = 0.08,
    max_pad: float | None = None,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> PlateOrchestrationResult:
    """Run isolated plate detection, validate output, and crop a unique plate.

    Raises:
        PlateInputError: If the image bytes are undecodable.
        PlateWorkerUnavailable: If the isolated runtime/checkpoint is missing.
        PlateWorkerTimeout: If inference exceeds the configured timeout.
        PlateWorkerInferenceFailed: If the worker starts but inference fails.
        PlateWorkerInvalidResponse: If the worker output is malformed, the
            image dimensions are mismatched, or a detection fails validation.
    """
    image = load_image(content)
    width, height = image.size

    inference = provider.detect_plate(content, extension)
    if (inference.image_width, inference.image_height) != (width, height):
        raise PlateWorkerInvalidResponse(
            "Plate inference worker reported image dimensions inconsistent with the decoded image."
        )

    detections = inference.detections
    if not detections:
        return PlateOrchestrationResult(
            status="no_plate_detected", inference_seconds=inference.inference_seconds
        )
    if len(detections) > 1:
        return PlateOrchestrationResult(
            status="multiple_plates_detected",
            detections=tuple(detections),
            inference_seconds=inference.inference_seconds,
        )

    detection = detections[0]
    try:
        coordinates = validate_bbox(
            detection.bbox_xyxy, image_width=width, image_height=height
        )
    except PlateBBoxError as exc:
        raise PlateWorkerInvalidResponse(
            "Plate inference worker returned an invalid bounding box."
        ) from exc

    crop = extract_plate_crop(
        content,
        coordinates,
        proportion=proportion,
        max_pad=max_pad,
        min_width=min_width,
        min_height=min_height,
    )
    return PlateOrchestrationResult(
        status="plate_detected",
        crop=crop,
        detection=detection,
        detections=(detection,),
        inference_seconds=inference.inference_seconds,
    )
