import builtins
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.run_plate_detection as runner
from scripts.run_plate_detection import (
    APPROVED_CHECKPOINT_DIRS,
    PlateCheckpointMissing,
    PlateInputError,
    WORKER_MARKER,
    _validate_checkpoint,
)


class FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return self._data


def _make_result():
    boxes = SimpleNamespace(
        xyxy=FakeTensor([[10.0, 20.0, 60.0, 70.0]]),
        conf=FakeTensor([0.9]),
        cls=FakeTensor([0]),
    )
    return SimpleNamespace(boxes=boxes, names={0: "license_plate"})


def _fake_model(*, load_error=None, predict_error=None):
    class FakeYOLO:
        def __init__(self, path, task="detect"):
            if load_error is not None:
                raise load_error

        def predict(self, **kwargs):
            if predict_error is not None:
                raise predict_error
            return [_make_result()]

    return FakeYOLO


def _call_main(monkeypatch, argv, *, load=None, model=None, validate=None):
    monkeypatch.setattr("sys.argv", ["run_plate_detection.py"] + argv)
    if validate is None:
        monkeypatch.setattr(runner, "_validate_checkpoint", lambda _cp: None)
    elif validate is not None:
        monkeypatch.setattr(runner, "_validate_checkpoint", validate)
    if load is not None:
        monkeypatch.setattr(runner, "_load_transposed_rgb", load)
    if model is not None:
        monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=model))
    return runner.main()


def _fake_load(*shape):
    def _load(path):
        return np.zeros((*shape, 3), dtype=np.uint8)

    return _load


def test_validate_checkpoint_accepts_approved_dir(tmp_path: Path, monkeypatch):
    approved = tmp_path / "plates"
    approved.mkdir()
    checkpoint = approved / "plate_best.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(
        "scripts.run_plate_detection.APPROVED_CHECKPOINT_DIRS", (approved,)
    )
    # Should not raise.
    _validate_checkpoint(checkpoint)


def test_validate_checkpoint_rejects_missing_file(tmp_path: Path, monkeypatch):
    approved = tmp_path / "plates"
    approved.mkdir()
    checkpoint = approved / "missing.pt"
    monkeypatch.setattr(
        "scripts.run_plate_detection.APPROVED_CHECKPOINT_DIRS", (approved,)
    )
    with pytest.raises(PlateCheckpointMissing):
        _validate_checkpoint(checkpoint)


def test_validate_checkpoint_rejects_path_outside_approved_dirs(tmp_path: Path):
    # A checkpoint in the damage directory must never be accepted as a plate
    # checkpoint (mirrors the "never use damage checkpoint" requirement).
    outside = tmp_path / "damage-poc"
    outside.mkdir()
    checkpoint = outside / "trained.pt"
    checkpoint.write_bytes(b"damage weights")
    assert not any(checkpoint.resolve().is_relative_to(base) for base in APPROVED_CHECKPOINT_DIRS)
    with pytest.raises(PlateCheckpointMissing):
        _validate_checkpoint(checkpoint)


# --- Runner exit-code and error-protocol tests (M4.1) ---


def test_runner_success_exit_zero_single_marker(monkeypatch, capsys):
    argv = ["img.png", "--checkpoint", "cp.pt", "--imgsz", "640", "--conf", "0.35", "--worker-protocol"]
    code = _call_main(monkeypatch, argv, load=_fake_load(200, 300), model=_fake_model())
    assert code == 0
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert len(lines) == 1
    payload = json.loads(lines[0][len(WORKER_MARKER):])
    assert payload["ok"] is True
    assert payload["image_width"] == 300
    assert payload["image_height"] == 200
    assert payload["detector_id"] == "yolov8n_plate_v1"
    assert len(payload["detections"]) == 1
    assert payload["detections"][0]["class"] == "license_plate"
    assert payload["detections"][0]["confidence"] == 0.9
    assert payload["detections"][0]["bbox_xyxy_pixels"] == [10.0, 20.0, 60.0, 70.0]


def test_runner_success_preserves_multiple_detections(monkeypatch):
    argv = ["img.png", "--checkpoint", "cp.pt", "--worker-protocol"]

    class FakeMultiYOLO:
        def __init__(self, path, task="detect"):
            pass

        def predict(self, **kwargs):
            boxes = SimpleNamespace(
                xyxy=FakeTensor([[0.0, 0.0, 50.0, 20.0], [100.0, 0.0, 150.0, 20.0]]),
                conf=FakeTensor([0.9, 0.7]),
                cls=FakeTensor([0, 0]),
            )
            return [SimpleNamespace(boxes=boxes, names={0: "license_plate"})]

    code = _call_main(monkeypatch, argv, load=_fake_load(200, 300), model=FakeMultiYOLO)
    assert code == 0


def test_runner_checkpoint_missing_worker_protocol_returns_2(monkeypatch, capsys):
    argv = ["img.png", "--checkpoint", "missing.pt", "--worker-protocol"]

    def fail_validate(_checkpoint):
        raise runner.PlateCheckpointMissing("Plate checkpoint not found.")

    code = _call_main(monkeypatch, argv, validate=fail_validate)
    assert code == 2
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert len(lines) == 1
    assert json.loads(lines[0][len(WORKER_MARKER):]) == {"ok": False, "error": "checkpoint_missing"}


def test_runner_runtime_unavailable_worker_protocol_returns_3(monkeypatch, capsys):
    real_import = builtins.__import__

    def no_ultralytics(name, *a, **kw):
        if name == "ultralytics":
            raise ImportError("no ultralytics")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_ultralytics)
    argv = ["img.png", "--checkpoint", "cp.pt", "--worker-protocol"]
    code = _call_main(monkeypatch, argv, load=_fake_load(200, 300))
    assert code == 3
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert json.loads(lines[0][len(WORKER_MARKER):]) == {"ok": False, "error": "runtime_unavailable"}


def test_runner_invalid_image_worker_protocol_returns_4(monkeypatch, capsys):
    argv = ["img.png", "--checkpoint", "cp.pt", "--worker-protocol"]

    def bad_load(_path):
        raise PlateInputError("bad image")

    monkeypatch.setattr(runner, "_load_transposed_rgb", bad_load)
    code = _call_main(monkeypatch, argv)
    assert code == 4
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert json.loads(lines[0][len(WORKER_MARKER):]) == {"ok": False, "error": "invalid_image"}


def test_runner_model_load_failure_worker_protocol_returns_5(monkeypatch, capsys):
    argv = ["img.png", "--checkpoint", "cp.pt", "--worker-protocol"]
    code = _call_main(monkeypatch, argv, load=_fake_load(200, 300), model=_fake_model(load_error=RuntimeError("load failed")))
    assert code == 5
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert json.loads(lines[0][len(WORKER_MARKER):]) == {"ok": False, "error": "inference_failed"}


def test_runner_inference_failure_worker_protocol_returns_5(monkeypatch, capsys):
    argv = ["img.png", "--checkpoint", "cp.pt", "--worker-protocol"]
    code = _call_main(monkeypatch, argv, load=_fake_load(200, 300), model=_fake_model(predict_error=RuntimeError("predict failed")))
    assert code == 5
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(WORKER_MARKER)]
    assert json.loads(lines[0][len(WORKER_MARKER):]) == {"ok": False, "error": "inference_failed"}


def test_runner_failure_without_worker_protocol_raises(monkeypatch):
    # Manual (non-worker-protocol) runs should raise so the traceback signals failure.
    argv = ["img.png", "--checkpoint", "missing.pt"]

    def fail_validate(_checkpoint):
        raise runner.PlateCheckpointMissing("Plate checkpoint not found.")

    with pytest.raises(runner.PlateCheckpointMissing):
        _call_main(monkeypatch, argv, validate=fail_validate)


def test_runner_invalid_arguments_argparse_exits_2(monkeypatch):
    argv = ["--not-a-real-option"]
    with pytest.raises(SystemExit) as excinfo:
        _call_main(monkeypatch, argv)
    assert excinfo.value.code == 2
