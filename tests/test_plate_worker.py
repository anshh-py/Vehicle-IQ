import json
from pathlib import Path
import subprocess

import pytest

from app.plate.worker import (
    IsolatedPlateProvider,
    PlateWorkerInferenceFailed,
    PlateWorkerInvalidResponse,
    PlateWorkerTimeout,
    PlateWorkerUnavailable,
    WORKER_MARKER,
)


def make_provider(tmp_path: Path) -> IsolatedPlateProvider:
    python = tmp_path / "python.exe"
    checkpoint = tmp_path / "plate_best.pt"
    runner = tmp_path / "runner.py"
    python.write_bytes(b"isolated interpreter placeholder")
    checkpoint.write_bytes(b"plate checkpoint placeholder")
    runner.write_text("# runner placeholder", encoding="utf-8")
    return IsolatedPlateProvider(python, checkpoint, runner_path=runner)


def _completed(command, payload, returncode=0):
    stdout = WORKER_MARKER + json.dumps(payload) if payload is not None else ""
    return subprocess.CompletedProcess(command, returncode, stdout, "")


def _plate_payload(**overrides):
    payload = {
        "ok": True,
        "device": "cpu",
        "detector_id": "yolov8n_plate_v1",
        "image_width": 1000,
        "image_height": 600,
        "inference_seconds": 0.5,
        "detections": [
            {
                "class": "license_plate",
                "confidence": 0.89,
                "bbox_xyxy_pixels": [120, 200, 420, 280],
            }
        ],
    }
    payload.update(overrides)
    return payload


def test_worker_returns_single_detection(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload()
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["env"] = kwargs["env"]
        observed["image_path"] = Path(command[2])
        return _completed(command, payload)

    monkeypatch.setenv("DATABASE_URL", "must-not-be-forwarded")
    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    result = provider.detect_plate(b"png image data", "png")

    assert len(result.detections) == 1
    detection = result.detections[0]
    assert detection.detector_id == "yolov8n_plate_v1"
    assert detection.confidence == 0.89
    assert detection.bbox_xyxy == (120.0, 200.0, 420.0, 280.0)
    assert detection.image_width == 1000
    assert detection.image_height == 600
    assert result.inference_seconds == 0.5
    assert "must-not-be-forwarded" not in repr(observed["env"])
    assert "DATABASE_URL" not in observed["env"]
    assert not observed["image_path"].exists()
    assert "--worker-protocol" in observed["command"]
    assert "--conf" in observed["command"]


def test_worker_preserves_multiple_detections(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(
        detections=[
            {"class": "license_plate", "confidence": 0.9, "bbox_xyxy_pixels": [10, 10, 100, 60]},
            {"class": "license_plate", "confidence": 0.7, "bbox_xyxy_pixels": [500, 400, 700, 470]},
        ]
    )

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    result = provider.detect_plate(b"png image data", "png")
    assert len(result.detections) == 2
    assert result.detections[0].bbox_xyxy == (10.0, 10.0, 100.0, 60.0)
    assert result.detections[1].bbox_xyxy == (500.0, 400.0, 700.0, 470.0)


def test_worker_returns_no_detections(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(detections=[])

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    result = provider.detect_plate(b"png image data", "png")
    assert result.detections == ()
    assert result.image_width == 1000


def test_worker_rejects_invalid_confidence(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(
        detections=[{"class": "license_plate", "confidence": 1.5, "bbox_xyxy_pixels": [1, 1, 50, 50]}]
    )

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_rejects_invalid_bbox(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(
        detections=[{"class": "license_plate", "confidence": 0.9, "bbox_xyxy_pixels": [1, 2, 0, 4]}]
    )

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_rejects_wrong_image_dimensions(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    # bbox extends beyond the declared small image dimensions.
    payload = _plate_payload(image_width=100, image_height=100)

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_rejects_zero_image_dimensions(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(image_width=0, image_height=100)

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_missing_interpreter(tmp_path):
    provider = make_provider(tmp_path)
    provider.python_executable = tmp_path / "does-not-exist.exe"
    with pytest.raises(PlateWorkerUnavailable):
        provider.detect_plate(b"png image data", "png")


def test_worker_missing_checkpoint(tmp_path):
    provider = make_provider(tmp_path)
    provider.checkpoint_path = tmp_path / "missing.pt"
    with pytest.raises(PlateWorkerUnavailable):
        provider.detect_plate(b"png image data", "png")


def test_worker_timeout(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], stderr="private worker details")

    monkeypatch.setattr("app.plate.worker.subprocess.run", timeout)

    with pytest.raises(PlateWorkerTimeout, match="exceeded its time limit") as error:
        provider.detect_plate(b"png image data", "png")

    assert "private worker details" not in str(error.value)


def test_worker_nonzero_exit_with_valid_payload(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload()

    def fake_run(command, **kwargs):
        return _completed(command, payload, returncode=1)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInferenceFailed):
        provider.detect_plate(b"png image data", "png")


def test_worker_nonzero_exit_without_marker(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "no marker here", "")

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInferenceFailed):
        provider.detect_plate(b"png image data", "png")


def test_worker_missing_marker_gives_invalid_response(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "no marker here", "")

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_malformed_json(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, WORKER_MARKER + "{bad", "")

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_reports_inference_failure(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = {"ok": False, "error": "inference_failed"}

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInferenceFailed):
        provider.detect_plate(b"png image data", "png")


def test_worker_maps_checkpoint_missing_to_unavailable(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = {"ok": False, "error": "checkpoint_missing"}

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerUnavailable):
        provider.detect_plate(b"png image data", "png")


def test_worker_maps_runtime_unavailable_to_unavailable(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = {"ok": False, "error": "runtime_unavailable"}

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerUnavailable):
        provider.detect_plate(b"png image data", "png")


def test_worker_maps_invalid_image_to_invalid_response(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = {"ok": False, "error": "invalid_image"}

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")


def test_worker_rejects_non_finite_bbox(tmp_path, monkeypatch):
    provider = make_provider(tmp_path)
    payload = _plate_payload(
        detections=[
            {"class": "license_plate", "confidence": 0.9, "bbox_xyxy_pixels": [float("nan"), 1, 50, 50]}
        ]
    )

    def fake_run(command, **kwargs):
        return _completed(command, payload)

    monkeypatch.setattr("app.plate.worker.subprocess.run", fake_run)

    with pytest.raises(PlateWorkerInvalidResponse):
        provider.detect_plate(b"png image data", "png")
