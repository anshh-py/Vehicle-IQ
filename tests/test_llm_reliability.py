"""Focused reliability tests for AI narrative generation (Phase 2).

These use mocked LLM responses only; no paid provider calls are made.
"""
import json
from datetime import datetime, timezone
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import AssessmentReport, VehicleAssessment
from app.db.session import get_db
from app.main import app

from app.api.v1.reports import _attempt_llm_narrative
from app.llm.schemas import LLMReportNarrative as NarrativeSchema


def _narrative(prefix="n"):
    return NarrativeSchema(
        vehicle_overview=f"{prefix}-overview",
        overall_condition_summary=f"{prefix}-condition",
        detected_damage_explanation=f"{prefix}-damage",
        potential_inspection_risks=f"{prefix}-risks",
        buyer_recommendations=f"{prefix}-buyer",
        price_estimate_explanation=f"{prefix}-price",
        missing_information_and_limitations=f"{prefix}-missing",
    )


def test_attempt_success_first_try(monkeypatch):
    calls = []
    def fake_gen(_data):
        calls.append(1)
        return _narrative("ok")
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", fake_gen)
    narrative, status = _attempt_llm_narrative({"assessment": {}}, retries=3)
    assert narrative is not None
    assert status == {"status": "generated", "attempts": 1}
    assert len(calls) == 1


def test_attempt_retries_until_success(monkeypatch):
    calls = []
    def fake_gen(_data):
        calls.append(1)
        if len(calls) < 3:
            return None
        return _narrative("ok")
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", fake_gen)
    narrative, status = _attempt_llm_narrative({"assessment": {}}, retries=3)
    assert narrative is not None
    assert status == {"status": "generated", "attempts": 3}
    assert len(calls) == 3


def test_attempt_gives_up_after_retries(monkeypatch):
    calls = []
    def fake_gen(_data):
        calls.append(1)
        return None
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", fake_gen)
    narrative, status = _attempt_llm_narrative({"assessment": {}}, retries=2)
    assert narrative is None
    assert status["status"] == "unavailable"
    assert status["attempts"] == 3
    assert status["reason"] == "no_valid_structured_output"


def test_attempt_invalid_structured_output_returns_unavailable(monkeypatch):
    def fake_gen(_data):
        return None
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", fake_gen)
    narrative, status = _attempt_llm_narrative({"assessment": {}}, retries=1)
    assert narrative is None
    assert status["status"] == "unavailable"
    assert status["attempts"] == 2


def test_attempt_provider_error_returns_unavailable_with_reason(monkeypatch):
    def fake_gen(_data):
        raise RuntimeError("boom")
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", fake_gen)
    narrative, status = _attempt_llm_narrative({"assessment": {}}, retries=0)
    assert narrative is None
    assert status["status"] == "unavailable"
    assert status["reason"] == "RuntimeError"


# ----- API-level: status recording, duplicate prevention, preservation -----

@pytest.fixture
def report_api():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        assessment = VehicleAssessment(
            vin="TEST4567890123456",
            registration_number="RJ14CJ2238",
            vehicle_details={"make": "Hyundai", "model": "i10"},
        )
        session.add(assessment)
        session.commit()
        assessment_id = str(assessment.id)

    def override_get_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client, engine, assessment_id
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_report_records_generation_status_and_reuses_on_same_input(report_api, monkeypatch):
    client, engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    first_narrative = _narrative("first")
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: first_narrative,
    )

    first = client.post(path).json()["report_data"]
    assert first["llm_narrative"]["vehicle_overview"] == "first-overview"
    assert first["llm_generation"]["status"] == "generated"
    assert first["llm_generation"]["attempts"] == 1
    assert first["llm_generation"]["provider"]
    assert first["llm_generation"]["model"]
    assert first["llm_generation"]["recorded_at"]

    refreshed = client.post(path).json()["report_data"]
    # Same evidence hash -> narrative reused, no duplicate provider generation.
    assert refreshed["llm_narrative"] == first["llm_narrative"]
    assert refreshed["llm_generation"]["status"] == "reused"
    assert refreshed["llm_generation"]["attempts"] == 0


def test_report_preserves_previous_narrative_when_regeneration_fails(report_api, monkeypatch):
    client, engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    first_narrative = _narrative("first")
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: first_narrative,
    )
    first = client.post(path).json()["report_data"]
    assert first["llm_narrative"]["vehicle_overview"] == "first-overview"

    # Materially change evidence (a new damage finding) so regeneration is
    # actually attempted rather than reused.
    from app.db.models import DamageFinding, UploadedImage
    with Session(engine) as session:
        image = UploadedImage(
            assessment_id=UUID(assessment_id),
            storage_provider="local",
            storage_bucket="vehicle-images",
            object_key="k-reg",
            original_filename="car-reg.png",
            content_type="image/png",
            byte_size=1,
            sha256="r",
        )
        session.add(image)
        session.flush()
        session.add(DamageFinding(
            assessment_id=UUID(assessment_id),
            image_id=image.id,
            damage_type="dent",
            confidence=0.9,
            bounding_box={"x1": 1, "y1": 2, "x2": 5, "y2": 6},
        ))
        session.commit()

    # Now fail all subsequent generations.
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: None,
    )
    refreshed = client.post(path).json()["report_data"]
    # The stale narrative (generated from older evidence) must NOT be preserved
    # onto the new evidence; it is discarded so it cannot contradict the
    # freshly rebuilt structured sections.
    assert refreshed["llm_narrative"] is None
    assert refreshed["llm_generation"]["status"] == "unavailable"
    assert "stale narrative discarded" in refreshed["llm_generation"]["reason"]


def test_report_missing_llm_records_unavailable_status(report_api, monkeypatch):
    client, _engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: None,
    )
    data = client.post(path).json()["report_data"]
    assert "llm_narrative" not in data
    assert data["llm_generation"]["status"] == "unavailable"
    assert data["llm_generation"]["attempts"] >= 1


def test_report_withheld_valuation_enforced_in_narrative(report_api, monkeypatch):
    client, engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    # Provide a base ML estimate and a cosmetic damage finding so the condition
    # policy withholds the condition-adjusted value (minor_cosmetic).
    from decimal import Decimal
    from app.db.models import PriceEstimate

    from app.db.models import DamageFinding, UploadedImage
    with Session(engine) as session:
        session.add(PriceEstimate(
            assessment_id=UUID(assessment_id),
            amount=Decimal("625000.00"),
            currency="INR",
            method="test-provider",
            model_name="test-model",
        ))
        image = UploadedImage(
            assessment_id=UUID(assessment_id),
            storage_provider="local",
            storage_bucket="vehicle-images",
            object_key="k-val",
            original_filename="car-val.png",
            content_type="image/png",
            byte_size=1,
            sha256="v",
            image_metadata={"damage_eligibility": {"damage_eligible": True}},
        )
        session.add(image)
        session.flush()
        session.add(DamageFinding(
            assessment_id=UUID(assessment_id),
            image_id=image.id,
            damage_type="dent",
            confidence=0.9,
            bounding_box={"x1": 1, "y1": 2, "x2": 5, "y2": 6},
        ))
        session.commit()

    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: _narrative("val"),
    )
    data = client.post(path).json()["report_data"]
    assert data["pricing_decision"]["pricing_eligible"] is False
    # The LLM must not override the withheld policy: the price explanation is
    # replaced with the withholding message.
    narrative_price = data["llm_narrative"]["price_estimate_explanation"]
    assert narrative_price == data["pricing_decision"]["withholding_message"]


def test_report_damage_narrative_uses_stored_findings(report_api, monkeypatch):
    client, engine, assessment_id = report_api
    from app.db.models import DamageFinding, UploadedImage

    with Session(engine) as session:
        image = UploadedImage(
            assessment_id=UUID(assessment_id),
            storage_provider="local",
            storage_bucket="vehicle-images",
            object_key="k",
            original_filename="car.png",
            content_type="image/png",
            byte_size=1,
            sha256="d",
        )
        session.add(image)
        session.flush()
        session.add(DamageFinding(
            assessment_id=UUID(assessment_id),
            image_id=image.id,
            damage_type="dent",
            confidence=0.91,
            bounding_box={"x1": 1, "y1": 2, "x2": 5, "y2": 6},
        ))
        session.commit()

    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: _narrative("dmg"),
    )
    data = client.post(f"/api/v1/assessments/{assessment_id}/report").json()["report_data"]
    assert data["stages"]["damage_detection"]["status"] == "completed_with_findings"
    assert "dent" in data["llm_narrative"]["detected_damage_explanation"]
    assert "model-generated findings" in data["llm_narrative"]["detected_damage_explanation"]


# ----- Hash stability: volatile fields must not invalidate reuse -----

from app.llm.report import report_data_hash


def test_report_data_hash_stable_across_volatile_market_fields():
    base = {
        "market_valuation": {
            "valuation_date": "2024-01-01T00:00:00+00:00",
            "data_freshness_days": 2,
            "refresh_status": "fresh",
            "search_observability": {"queries_issued": 3},
            "evidence_count": 3,
            "market_asking_price_range": {
                "lower_inr": "1000",
                "upper_inr": "2000",
            },
        },
        "damage_findings": [{"damage_type": "dent", "confidence": 0.91}],
    }
    refreshed = {
        "market_valuation": {
            "valuation_date": "2024-06-01T00:00:00+00:00",
            "data_freshness_days": 90,
            "refresh_status": "stale",
            "search_observability": {"queries_issued": 9},
            "evidence_count": 3,
            "market_asking_price_range": {
                "lower_inr": "1000",
                "upper_inr": "2000",
            },
        },
        "damage_findings": [{"damage_type": "dent", "confidence": 0.91}],
    }
    # Identical evidence with only volatile market metadata changed -> same hash.
    assert report_data_hash(base) == report_data_hash(refreshed)


def test_report_data_hash_changes_only_on_material_evidence():
    a = {"market_valuation": {"evidence_count": 3, "market_asking_price_range": {"lower_inr": "1000", "upper_inr": "2000"}}}
    b = {"market_valuation": {"evidence_count": 3, "market_asking_price_range": {"lower_inr": "1500", "upper_inr": "2500"}}}
    assert report_data_hash(a) != report_data_hash(b)
    # Adding materially different evidence changes the hash.
    c = {"damage_findings": [{"damage_type": "dent", "confidence": 0.91}]}
    d = {"damage_findings": [{"damage_type": "dent", "confidence": 0.91}, {"damage_type": "scratch", "confidence": 0.7}]}
    assert report_data_hash(c) != report_data_hash(d)


def test_report_reuses_narrative_when_only_market_meta_fluctuates(report_api, monkeypatch):
    """Volatile market timestamps must not trigger a second provider call."""
    client, _, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    calls = []
    first_narrative = _narrative("stable")
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: (calls.append(1), first_narrative)[1],
    )
    first = client.post(path).json()["report_data"]
    second = client.post(path).json()["report_data"]
    assert calls == [1]  # generated exactly once
    assert second["llm_generation"]["status"] == "reused"
    assert second["llm_narrative"] == first["llm_narrative"]


def test_report_failed_first_attempt_retried_on_next_request(report_api, monkeypatch):
    """A failed first request (no prior narrative) can be retried by a later
    request; it is not falsely reused."""
    client, _, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    state = {"request": 0}
    def flaky(_data):
        if state["request"] == 0:
            return None  # entire first request fails on every retry
        return _narrative("retried")
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", flaky)

    first = client.post(path).json()["report_data"]
    assert first["llm_generation"]["status"] == "unavailable"
    assert "llm_narrative" not in first

    state["request"] = 1
    second = client.post(path).json()["report_data"]
    assert second["llm_generation"]["status"] == "generated"
    assert second["llm_narrative"]["vehicle_overview"] == "retried-overview"


def test_report_failed_regeneration_discards_stale_narrative_then_retries(report_api, monkeypatch):
    """Failed regeneration on changed evidence discards the stale narrative, so
    a later identical snapshot retries generation rather than reusing old text."""
    client, engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: _narrative("kept"),
    )
    first = client.post(path).json()["report_data"]

    # Materially change evidence: add a damage finding.
    from app.db.models import DamageFinding, UploadedImage
    with Session(engine) as session:
        image = UploadedImage(
            assessment_id=UUID(assessment_id),
            storage_provider="local",
            storage_bucket="vehicle-images",
            object_key="k2",
            original_filename="car2.png",
            content_type="image/png",
            byte_size=1,
            sha256="e",
        )
        session.add(image)
        session.flush()
        session.add(DamageFinding(
            assessment_id=UUID(assessment_id),
            image_id=image.id,
            damage_type="scratch",
            confidence=0.8,
            bounding_box={"x1": 1, "y1": 2, "x2": 5, "y2": 6},
        ))
        session.commit()

    # Fail regeneration on the changed evidence.
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: None,
    )
    second = client.post(path).json()["report_data"]
    assert second["llm_narrative"] is None
    assert second["llm_generation"]["status"] == "unavailable"
    assert "stale narrative discarded" in second["llm_generation"]["reason"]
    assert second["llm_narrative_input_hash"] is None

    # Retry on the next identical request: generation runs again, not reused.
    retried_calls = []
    def retry_gen(_data):
        retried_calls.append(1)
        return _narrative("retried")
    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", retry_gen)
    third = client.post(path).json()["report_data"]
    assert third["llm_generation"]["status"] == "generated"
    assert third["llm_narrative"]["vehicle_overview"] == "retried-overview"
    assert len(retried_calls) == 1


def test_report_serialization_never_exposes_base_url_or_secrets(report_api, monkeypatch):
    client, _engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"
    monkeypatch.setattr(
        "app.api.v1.reports.generate_llm_narrative",
        lambda _data: _narrative("narr"),
    )
    # Simulate a base URL that embeds a secret in the query string.
    monkeypatch.setattr(
        "app.core.config.settings.llm_base_url",
        "https://api.groq.com/openai/v1?api-key=sk-DUMMY-SECRET-0123456789abcdef",
    )
    data = client.post(path).json()["report_data"]
    payload = json.dumps(data)

    # Sanitized provider identifier is present, not the full base URL.
    assert data["llm_generation"]["provider"] == "groq"
    assert "api.groq.com" not in payload
    assert "openai/v1" not in payload
    # No dummy secret, endpoint URL, or query string leaks through.
    assert "sk-DUMMY-SECRET-0123456789abcdef" not in payload
    assert "api-key" not in payload
    assert "https://" not in payload


def test_report_exception_reason_never_leaks_message_or_body(report_api, monkeypatch):
    client, _engine, assessment_id = report_api
    path = f"/api/v1/assessments/{assessment_id}/report"

    class SecretLeakingError(Exception):
        pass

    def failing_gen(_data):
        # Provider error whose message contains a placeholder secret and URL.
        raise SecretLeakingError(
            "request failed: sk-REAL-SECRET at https://api.groq.com/openai/v1/chat/completions"
        )

    monkeypatch.setattr("app.api.v1.reports.generate_llm_narrative", failing_gen)
    data = client.post(path).json()["report_data"]
    payload = json.dumps(data)
    reason = data["llm_generation"]["reason"]

    # Only the exception type name is recorded, never its message.
    assert reason == "SecretLeakingError"
    assert "sk-REAL-SECRET" not in payload
    assert "api.groq.com" not in payload
    assert "chat/completions" not in payload
