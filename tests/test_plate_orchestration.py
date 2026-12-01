"""Focused tests for M3 detection-to-crop orchestration.

These tests mock the isolated worker (``IsolatedPlateProvider``) so no real
model is loaded, downloaded, or run. They exercise the orchestration logic in
:mod:`app.plate.orchestrate` and the interaction with the existing M1 crop
utilities.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageChops, ImageOps

from app.plate.core import PlateDetection
from app.plate.orchestrate import orchestrate_plate_detection
from app.plate.worker import (
    PlateInferenceResult,
    PlateWorkerInferenceFailed,
    PlateWorkerInvalidResponse,
    PlateWorkerTimeout,
)


def _image_bytes(width: int = 800, height: int = 600, *, orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), (200, 200, 200))
    buf = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation  # EXIF Orientation tag
        img.save(buf, format="PNG", exif=exif)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeProvider:
    """Stand-in for IsolatedPlateProvider: returns a canned result or raises."""

    def __init__(self, result: PlateInferenceResult | None = None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls: list[tuple[bytes, str]] = []

    def detect_plate(self, content: bytes, extension: str) -> PlateInferenceResult:
        self.calls.append((content, extension))
        if self.error is not None:
            raise self.error
        return self.result


def _result(*detections: PlateDetection, width: int = 800, height: int = 600, elapsed: float = 0.02):
    return PlateInferenceResult(
        detections=tuple(detections),
        inference_seconds=elapsed,
        image_width=width,
        image_height=height,
    )


def _det(**overrides):
    defaults = {
        "bbox_xyxy": (300, 200, 500, 260),
        "confidence": 0.9,
        "detector_id": "yolov8n_plate_v1",
        "image_width": 800,
        "image_height": 600,
    }
    defaults.update(overrides)
    return PlateDetection(**defaults)


def test_no_detections_returns_no_plate():
    content = _image_bytes()
    provider = _FakeProvider(result=_result())
    out = orchestrate_plate_detection(content, "png", provider)
    assert out.status == "no_plate_detected"
    assert out.crop is None
    assert out.detection is None
    assert out.inference_seconds == 0.02
    assert provider.calls == [(content, "png")]


def test_single_detection_returns_crop_with_metadata():
    content = _image_bytes()
    provider = _FakeProvider(result=_result(_det()))
    out = orchestrate_plate_detection(content, "png", provider)
    assert out.status == "plate_detected"
    assert out.crop is not None
    assert out.detection is not None
    assert out.detection.confidence == 0.9

    meta = out.crop.metadata
    assert meta["image_size"] == {"width": 800, "height": 600}
    assert meta["original_bbox_xyxy_pixels"] == [300.0, 200.0, 500.0, 260.0]
    pw = meta["padded_bbox_xyxy_pixels"]
    assert pw[0] < pw[2] and pw[1] < pw[3]
    assert meta["crop_size"]["width"] == pw[2] - pw[0]
    assert meta["crop_size"]["height"] == pw[3] - pw[1]
    assert out.crop.image.size == (meta["crop_size"]["width"], meta["crop_size"]["height"])


def test_multiple_detections_returns_multiple_and_never_selects_highest():
    content = _image_bytes()
    high = _det(bbox_xyxy=(100, 100, 300, 160), confidence=0.99)
    low = _det(bbox_xyxy=(400, 300, 600, 360), confidence=0.60)
    provider = _FakeProvider(result=_result(high, low))
    out = orchestrate_plate_detection(content, "png", provider)
    # Even though one detection has higher confidence, we must NOT select it.
    assert out.status == "multiple_plates_detected"
    assert out.crop is None
    assert out.detection is None
    assert len(out.detections) == 2


def test_invalid_non_finite_bbox_rejected():
    content = _image_bytes()
    bad = _det(bbox_xyxy=(float("nan"), 200, 500, 260))
    provider = _FakeProvider(result=_result(bad))
    with pytest.raises(PlateWorkerInvalidResponse):
        orchestrate_plate_detection(content, "png", provider)


def test_reversed_bbox_rejected():
    content = _image_bytes()
    bad = _det(bbox_xyxy=(500, 200, 300, 260))
    provider = _FakeProvider(result=_result(bad))
    with pytest.raises(PlateWorkerInvalidResponse):
        orchestrate_plate_detection(content, "png", provider)


def test_out_of_bounds_bbox_rejected():
    content = _image_bytes()
    bad = _det(bbox_xyxy=(700, 200, 900, 260))  # x2 > image width
    provider = _FakeProvider(result=_result(bad))
    with pytest.raises(PlateWorkerInvalidResponse):
        orchestrate_plate_detection(content, "png", provider)


def test_mismatched_image_dimensions_rejected():
    content = _image_bytes()  # decoded 800x600
    provider = _FakeProvider(
        result=_result(_det(bbox_xyxy=(300, 200, 500, 260)), width=640, height=480)
    )
    with pytest.raises(PlateWorkerInvalidResponse):
        orchestrate_plate_detection(content, "png", provider)


def test_exif_orientation_consistency():
    # Orientation 6: raw 200x100 raster -> EXIF-transposed 100x200 image.
    content = _image_bytes(200, 100, orientation=6)
    det = _det(bbox_xyxy=(20, 40, 80, 180), image_width=100, image_height=200)
    provider = _FakeProvider(result=_result(det, width=100, height=200))
    out = orchestrate_plate_detection(content, "png", provider)
    assert out.status == "plate_detected"
    assert out.crop.metadata["image_size"] == {"width": 100, "height": 200}


def test_exif_full_frame_crop_aligns_with_transposed_image():
    content = _image_bytes(200, 100, orientation=6)
    full = _det(bbox_xyxy=(0, 0, 100, 200), image_width=100, image_height=200)
    provider = _FakeProvider(result=_result(full, width=100, height=200))
    out = orchestrate_plate_detection(content, "png", provider)
    expected = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
    assert out.crop.image.size == expected.size
    # Exact pixel alignment: images must be identical (no transpose drift).
    diff = ImageChops.difference(out.crop.image, expected)
    assert diff.getbbox() is None


def test_worker_timeout_propagates():
    content = _image_bytes()
    provider = _FakeProvider(error=PlateWorkerTimeout("timeout"))
    with pytest.raises(PlateWorkerTimeout):
        orchestrate_plate_detection(content, "png", provider)


def test_worker_inference_failure_propagates():
    content = _image_bytes()
    provider = _FakeProvider(error=PlateWorkerInferenceFailed("inference failed"))
    with pytest.raises(PlateWorkerInferenceFailed):
        orchestrate_plate_detection(content, "png", provider)


def test_malformed_worker_response_propagates():
    content = _image_bytes()
    provider = _FakeProvider(error=PlateWorkerInvalidResponse("malformed"))
    with pytest.raises(PlateWorkerInvalidResponse):
        orchestrate_plate_detection(content, "png", provider)


def test_crop_rejects_undersized_plate():
    content = _image_bytes()
    tiny = _det(bbox_xyxy=(300, 200, 301, 200.5))  # < 32x16 after padding
    provider = _FakeProvider(result=_result(tiny))
    with pytest.raises(Exception) as excinfo:
        orchestrate_plate_detection(content, "png", provider)
    # The stored crop function raises PlateInputError; no silent stretching.
    assert "minimum" in str(excinfo.value)
