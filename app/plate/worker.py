"""Bridge the API process to the isolated CPU-only YOLO plate environment."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from typing import Protocol

from app.plate import bbox as bbox_ops
from app.plate.core import PlateDetection


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_plate_detection.py"
WORKER_MARKER = "VEHICLE_IQ_PLATE_RESULT="
DETECTOR_ID = "yolov8n_plate_v1"
_WORKER_LOCK = Lock()
_ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


class PlateWorkerError(RuntimeError):
    """Base error for the isolated plate inference process."""


class PlateWorkerUnavailable(PlateWorkerError):
    """The configured isolated runtime or local plate model is unavailable."""


class PlateWorkerTimeout(PlateWorkerError):
    """The CPU plate inference process exceeded its configured timeout."""


class PlateWorkerInvalidResponse(PlateWorkerError):
    """The plate worker did not return a documented, valid result payload."""


class PlateWorkerInferenceFailed(PlateWorkerError):
    """The plate worker started but could not complete model inference."""


class PlateProvider(Protocol):
    provider_name: str

    def detect_plate(self, content: bytes, extension: str) -> "PlateInferenceResult": ...


class IsolatedPlateProvider:
    """Invoke one CPU plate inference in the dedicated isolated virtual environment."""

    provider_name = DETECTOR_ID

    def __init__(
        self,
        python_executable: Path | str,
        checkpoint_path: Path | str,
        *,
        timeout_seconds: int = 120,
        runner_path: Path | str = RUNNER_PATH,
        image_size: int = 640,
        confidence_threshold: float = 0.35,
    ) -> None:
        self.python_executable = Path(python_executable).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.runner_path = Path(runner_path).expanduser().resolve()
        self.timeout_seconds = timeout_seconds
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold

    def detect_plate(self, content: bytes, extension: str) -> "PlateInferenceResult":
        extension = extension.lower().lstrip(".")
        if extension not in _ALLOWED_EXTENSIONS:
            raise PlateWorkerInvalidResponse("Unsupported image format for plate inference.")
        if not self.python_executable.is_file():
            raise PlateWorkerUnavailable("Dedicated plate inference environment is unavailable.")
        if not self.checkpoint_path.is_file():
            raise PlateWorkerUnavailable("Local plate checkpoint is unavailable.")
        if not self.runner_path.is_file():
            raise PlateWorkerUnavailable("Plate inference runner is unavailable.")

        try:
            with tempfile.TemporaryDirectory(prefix="vehicle-iq-plate-") as temp_dir:
                image_path = Path(temp_dir) / f"image.{extension}"
                image_path.write_bytes(content)
                command = [
                    str(self.python_executable),
                    str(self.runner_path),
                    str(image_path),
                    "--checkpoint",
                    str(self.checkpoint_path),
                    "--imgsz",
                    str(self.image_size),
                    "--conf",
                    str(self.confidence_threshold),
                    "--worker-protocol",
                ]
                with _WORKER_LOCK:
                    completed = subprocess.run(
                        command,
                        cwd=PROJECT_ROOT,
                        env=self._worker_environment(),
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
        except subprocess.TimeoutExpired as exc:
            raise PlateWorkerTimeout("Plate inference exceeded its time limit.") from exc
        except OSError as exc:
            raise PlateWorkerUnavailable("Unable to start the isolated plate inference process.") from exc

        payload = self._extract_payload(completed.stdout)
        if payload is None:
            if completed.returncode != 0:
                raise PlateWorkerInferenceFailed("Plate inference process failed.")
            raise PlateWorkerInvalidResponse("Plate inference worker returned an invalid response.")
        if payload.get("ok") is not True:
            error_code = payload.get("error")
            if error_code in {"checkpoint_missing", "runtime_unavailable"}:
                raise PlateWorkerUnavailable("Local plate model or inference runtime is unavailable.")
            if error_code == "invalid_image":
                raise PlateWorkerInvalidResponse("Plate inference worker rejected the image.")
            raise PlateWorkerInferenceFailed("Plate model inference failed.")
        if completed.returncode != 0:
            raise PlateWorkerInferenceFailed("Plate inference process failed.")
        return self._parse_success(payload)

    @staticmethod
    def _worker_environment() -> dict[str, str]:
        # Keep credentials and unrelated application settings out of the worker.
        safe_names = (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "HOMEDRIVE",
            "HOMEPATH",
            "LOCALAPPDATA",
        )
        environment = {name: os.environ[name] for name in safe_names if name in os.environ}
        environment["PYTHONUTF8"] = "1"
        environment["YOLO_CONFIG_DIR"] = str(
            PROJECT_ROOT / ".local-storage" / "damage-poc" / "ultralytics-config"
        )
        environment["ULTRALYTICS_AUTOUPDATE"] = "False"
        return environment

    @staticmethod
    def _extract_payload(stdout: str) -> dict | None:
        for line in reversed(stdout.splitlines()):
            if not line.startswith(WORKER_MARKER):
                continue
            try:
                payload = json.loads(line[len(WORKER_MARKER) :])
            except json.JSONDecodeError:
                return None
            return payload if isinstance(payload, dict) else None
        return None

    @classmethod
    def _parse_success(cls, payload: dict) -> "PlateInferenceResult":
        detections_data = payload.get("detections")
        elapsed = payload.get("inference_seconds")
        image_width = payload.get("image_width")
        image_height = payload.get("image_height")
        if not isinstance(detections_data, list):
            raise PlateWorkerInvalidResponse("Plate inference worker returned an invalid response.")
        if not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or elapsed < 0:
            raise PlateWorkerInvalidResponse("Plate inference worker returned an invalid response.")
        if not isinstance(image_width, int) or image_width <= 0:
            raise PlateWorkerInvalidResponse("Plate inference worker returned invalid image dimensions.")
        if not isinstance(image_height, int) or image_height <= 0:
            raise PlateWorkerInvalidResponse("Plate inference worker returned invalid image dimensions.")

        detections: list[PlateDetection] = []
        try:
            for item in detections_data:
                if not isinstance(item, dict):
                    raise ValueError
                confidence = item.get("confidence")
                bbox = item.get("bbox_xyxy_pixels")
                label = item.get("class", "license_plate")
                if not isinstance(label, str) or not label.strip():
                    raise ValueError
                if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                    raise ValueError
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    raise ValueError
                coordinates = bbox_ops.validate_bbox(
                    bbox, image_width=image_width, image_height=image_height
                )
                detections.append(
                    PlateDetection(
                        bbox_xyxy=coordinates,
                        confidence=float(confidence),
                        detector_id=DETECTOR_ID,
                        image_width=image_width,
                        image_height=image_height,
                    )
                )
        except (TypeError, ValueError, bbox_ops.PlateBBoxError):
            raise PlateWorkerInvalidResponse("Plate inference worker returned malformed detections.") from None
        return PlateInferenceResult(
            detections=tuple(detections),
            inference_seconds=float(elapsed),
            image_width=image_width,
            image_height=image_height,
        )


class PlateInferenceResult:
    """All plate detections returned by one isolated inference run.

    Attributes:
        detections: Every qualifying detection; multiple detections are all
            preserved (no highest-confidence selection is performed here).
        inference_seconds: Model inference duration in seconds.
        image_width: Width of the EXIF-transposed input image in pixels.
        image_height: Height of the EXIF-transposed input image in pixels.
    """

    def __init__(
        self,
        *,
        detections: tuple[PlateDetection, ...],
        inference_seconds: float,
        image_width: int,
        image_height: int,
    ) -> None:
        self.detections = detections
        self.inference_seconds = inference_seconds
        self.image_width = image_width
        self.image_height = image_height
