"""Focused tests for the buyer-facing price perspective builder.

Pins the required calculations and safety rules:
  repair_adjusted_asking_price = seller_asking_price - indicative_repair_allowance
  reference_price = average(repair_adjusted_asking_price, model_estimated_price)
  final indicative range communicates the spread, rounded to buyer-friendly INR.
No fabricated model price, adjusted price, or misleading final range.
"""

from decimal import Decimal

from app.pricing.price_perspective import build_price_perspective, round_to_nearest
from app.pricing.demo_repair import compute_demo_repair_allowance

_DEMO_15000 = {
    "status": "available",
    "representative_inr": "15000",
    "allowance_range_inr": ["15000", "15000"],
}


def _severe_demo():
    return compute_demo_repair_allowance(
        [{"damage_type": "shattered_glass", "image_id": 1}]
    )


# ---- example calculation (spec formula) ----

def test_example_calculation_matches_spec_formula():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=_DEMO_15000,
    )
    assert pp["repair_adjusted_asking_price_inr"] == "85000"
    assert pp["reference_price_inr"] == "88939.5"
    # Spread between adjusted asking (85,000) and rounded model (90,000).
    assert pp["final_indicative_range_inr"] == ["85000", "90000"]


def test_round_to_nearest_10k():
    assert round_to_nearest(Decimal("92879"), Decimal("10000")) == Decimal("90000")
    assert round_to_nearest(Decimal("95000"), Decimal("10000")) == Decimal("100000")
    assert round_to_nearest(Decimal("20000"), Decimal("10000")) == Decimal("20000")


# ---- model price display ----

def test_model_price_shown_even_when_evidence_repair_unavailable():
    # Demo allowance available => a full perspective is produced; the model
    # price is always surfaced from the stored estimate.
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=compute_demo_repair_allowance(
            [{"damage_type": "dent", "image_id": 1}]
        ),
    )
    assert pp["model_estimated_price_inr"] == "92879"
    assert pp["model_estimated_unavailable_reason"] is None


def test_missing_model_prediction_is_not_fabricated():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=None,
        demo_repair_allowance=_DEMO_15000,
    )
    assert pp["model_estimated_price_inr"] is None
    assert pp["model_estimated_unavailable_reason"] == "model_estimate_missing_or_inference_failed"
    assert pp["final_indicative_range_inr"] is None
    # No fabricated range label claims a number.
    assert "missing" in pp["final_indicative_range_label"]


def test_missing_asking_price_does_not_fabricate_adjusted():
    pp = build_price_perspective(
        seller_asking_price_inr=None,
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=_DEMO_15000,
    )
    assert pp["repair_adjusted_asking_price_inr"] is None
    assert pp["repair_adjusted_unavailable_reason"] == "seller_asking_price_missing"
    assert pp["final_indicative_range_inr"] is None


# ---- severe damage ----

def test_severe_damage_does_not_produce_misleading_final_range():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=_severe_demo(),
    )
    assert pp["demo_repair_allowance"]["status"] == "unavailable"
    assert pp["repair_adjusted_asking_price_inr"] is None
    assert pp["repair_adjusted_unavailable_reason"] == "demo_allowance_unavailable_severe_structural"
    assert pp["final_indicative_range_inr"] is None
    assert any("severe" in t for t in pp["limitations"])


# ---- reference average calculation ----

def test_reference_price_average_calculated_correctly():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("200000"),
        model_estimated_price_inr=Decimal("180000"),
        demo_repair_allowance=_DEMO_15000,
    )
    # adjusted = 200000 - 15000 = 185000
    assert pp["repair_adjusted_asking_price_inr"] == "185000"
    # reference = (185000 + 180000)/2 = 182500
    assert pp["reference_price_inr"] == "182500"
