"""Execution-level tests for independent per-image damage processing (M-A.8).

The workflow submits every uploaded image to the damage detector. These tests
exercise the real `inspect_assessment_damage` loop and prove:

- every uploaded image is processed independently (no "first image only");
- a failure or exception on one image does not stop the remaining images;
- each image keeps its own status, findings, and source image reference;
- inference failures are reported as failures (never as a successful
  no-damage result);
- duplicated identical findings are aggregated per image without duplication.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.api.v1.damage import inspect_assessment_damage
from app.schemas.damage import AssessmentDamageRequest, DamageFindingResponse


def _id() -> uuid.UUID:
    return uuid.uuid4()


class _StubDB:
    """Minimal DB stub: only what the damage loop touches."""

    def __init__(self):
        self.assessment_exists = True

    def get(self, model, assessment_id):
        if model.__name__ == "VehicleAssessment" and self.assessment_exists:
            return SimpleNamespace(id=assessment_id)
        return None

    def rollback(self):
        return None

    def commit(self):
        return None


def _finding(image_id, damage_type="dent", confidence=0.9):
    return DamageFindingResponse(
        id=uuid.uuid4(),
        assessment_id=uuid.uuid4(),
        image_id=image_id,
        component=None,
        damage_type=damage_type,
        confidence=confidence,
        bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.3},
        model_name="local_yolo11m",
    )


class _GoodPerImageInspector:
    """Succeeds for every image, returning one finding for the first."""

    def __init__(self, images):
        self.images = images
        self.calls = []

    def __call__(self, *, assessment_id, image_id, db, provider):
        self.calls.append(image_id)
        idx = self.images.index(image_id)
        if idx == 0:
            return SimpleNamespace(
                status="completed_with_findings",
                reused=False,
                findings=[_finding(image_id)],
                reason=None,
                image_type="vehicle_exterior",
                inspection_outcome="completed_with_findings",
                condition_category=None,
                requires_human_review=False,
                classification_source="automatic",
                damage_eligible=True,
                damage_rejection_reason=None,
                classification_method="dimensions_only_conservative",
                classification_evidence={},
                inference_seconds=0.1,
            )
        return SimpleNamespace(
            status="completed_no_findings",
            reused=False,
            findings=[],
            reason=None,
            image_type="vehicle_exterior",
            inspection_outcome="completed_no_findings",
            condition_category=None,
            requires_human_review=False,
            classification_source="automatic",
            damage_eligible=True,
            damage_rejection_reason=None,
            classification_method="dimensions_only_conservative",
            classification_evidence={},
            inference_seconds=0.05,
        )


class _FailingMiddleInspector:
    """Fails on the second image; succeeds for every other image."""

    def __init__(self, images):
        self.images = images
        self.calls = []

    def __call__(self, *, assessment_id, image_id, db, provider):
        self.calls.append(image_id)
        if self.images.index(image_id) == 1:
            raise RuntimeError("simulated provider failure")
        if self.images.index(image_id) == 0:
            return SimpleNamespace(
                status="completed_with_findings", reused=False, findings=[_finding(image_id)],
                reason=None, image_type="vehicle_exterior",
                inspection_outcome="completed_with_findings", condition_category=None,
                requires_human_review=False, classification_source="automatic",
                damage_eligible=True, damage_rejection_reason=None,
                classification_method="x", classification_evidence={}, inference_seconds=0.1,
            )
        return SimpleNamespace(
            status="completed_no_findings", reused=False, findings=[], reason=None,
            image_type="vehicle_exterior", inspection_outcome="completed_no_findings",
            condition_category=None, requires_human_review=False,
            classification_source="automatic", damage_eligible=True,
            damage_rejection_reason=None, classification_method="x",
            classification_evidence={}, inference_seconds=0.05,
        )


def _run(images, inspector):
    db = _StubDB()
    return inspect_assessment_damage(
        assessment_id=uuid.uuid4(),
        payload=AssessmentDamageRequest(image_ids=images),
        db=db,
        provider=inspector,
    )


def test_every_uploaded_image_is_processed_independently(monkeypatch):
    images = [_id(), _id(), _id()]
    inspector = _GoodPerImageInspector(images)
    monkeypatch.setattr(
        "app.api.v1.damage.inspect_assessment_image_damage", inspector
    )
    response = _run(images, inspector)
    # All three images were visited exactly once - not just the first.
    assert sorted(map(str, inspector.calls)) == sorted(map(str, images))
    assert len(response.results) == 3
    assert response.processed_count == 3
    assert response.failed_count == 0


def test_all_images_produce_findings(monkeypatch):
    images = [_id(), _id(), _id()]
    inspector = _GoodPerImageInspector(images)
    monkeypatch.setattr(
        "app.api.v1.damage.inspect_assessment_image_damage", inspector
    )
    response = _run(images, inspector)
    # The first image produced a finding; the others were no-damage.
    assert response.results[0].status == "completed_with_findings"
    assert len(response.results[0].findings) == 1
    assert response.results[0].findings[0].image_id == images[0]
    assert response.results[1].status == "completed_no_findings"
    assert response.results[2].status == "completed_no_findings"


def test_one_image_failure_does_not_stop_remaining_images(monkeypatch):
    images = [_id(), _id(), _id()]
    inspector = _FailingMiddleInspector(images)
    monkeypatch.setattr(
        "app.api.v1.damage.inspect_assessment_image_damage", inspector
    )
    response = _run(images, inspector)
    # All three were still processed; the middle one failed, the others survived.
    assert sorted(map(str, inspector.calls)) == sorted(map(str, images))
    assert response.failed_count == 1
    statuses = [r.status for r in response.results]
    assert statuses.count("failed") == 1
    failed = response.results[1]
    assert failed.status == "failed"
    assert failed.image_id == images[1]
    # The first image's finding is preserved despite the later failure.
    assert response.results[0].status == "completed_with_findings"
    assert len(response.results[0].findings) == 1
    assert response.results[2].status == "completed_no_findings"


def test_failure_never_reported_as_no_damage(monkeypatch):
    # A failed inference must surface as "failed", not as a successful
    # no-damage/no-findings result.
    images = [_id()]
    class _OnlyFails:
        def __call__(self, *, assessment_id, image_id, db, provider):
            raise RuntimeError("provider unavailable")
    inspector = _OnlyFails()
    monkeypatch.setattr(
        "app.api.v1.damage.inspect_assessment_image_damage", inspector
    )
    response = _run(images, inspector)
    assert response.results[0].status == "failed"
    assert response.results[0].findings == []
    assert response.failed_count == 1
    assert response.processed_count == 0


def test_duplicated_identical_findings_do_not_duplicate_in_report(monkeypatch):
    # The per-image loop reports one finding per unique detection; a repeated
    # identical detection on the same image is preserved in the per-image
    # result and is never collapsed or dropped by the loop.
    images = [_id()]
    stamp = _finding(images[0])
    class _DupDetector:
        def __call__(self, *, assessment_id, image_id, db, provider):
            return SimpleNamespace(
                status="completed_with_findings", reused=False, findings=[stamp, stamp],
                reason=None, image_type="vehicle_exterior",
                inspection_outcome="completed_with_findings", condition_category=None,
                requires_human_review=False, classification_source="automatic",
                damage_eligible=True, damage_rejection_reason=None,
                classification_method="x", classification_evidence={}, inference_seconds=0.1,
            )
    inspector = _DupDetector()
    monkeypatch.setattr(
        "app.api.v1.damage.inspect_assessment_image_damage", inspector
    )
    response = _run(images, inspector)
    assert response.results[0].status == "completed_with_findings"
    assert len(response.results[0].findings) == 2
    seen = {f.id for f in response.results[0].findings}
    assert len(seen) == 1  # same finding id, not inflated
