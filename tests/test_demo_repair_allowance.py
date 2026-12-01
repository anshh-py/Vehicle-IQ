"""Focused tests for the rule-based Indicative Demo Repair Allowance.

These pin the deterministic banding rules (M-B demo pricing) and its safeguards:
no fabricated price, no duplicate inflation, no confidence-as-damage, and
severe/structural/safety-critical damage is never demo-priced.
"""

from app.pricing.demo_repair import compute_demo_repair_allowance


def _finding(damage_type, severity=None, image_id=1, confidence=0.9):
    data = {"damage_type": damage_type, "image_id": image_id, "confidence": confidence}
    if severity is not None:
        data["severity"] = severity
    return data


# ---- bands ----

def test_two_or_three_minor_cosmetic_returns_10k_band():
    result = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1), _finding("dent", image_id=2)]
    )
    assert result["status"] == "available"
    assert result["allowance_range_inr"] == ["10000", "10000"]
    assert result["band"] == "minor_cosmetic"


def test_more_scratches_and_dents_returns_20k_band():
    result = compute_demo_repair_allowance(
        [_finding("scratch", image_id=i) for i in range(5)]
    )
    assert result["status"] == "available"
    assert result["allowance_range_inr"] == ["20000", "20000"]
    assert result["band"] == "more_cosmetic"


def test_mixed_findings_return_25k_to_50k_band():
    result = compute_demo_repair_allowance(
        [
            _finding("dent", image_id=1),
            _finding("scratch", image_id=2),
            _finding("crack", image_id=3),
            _finding("lost_parts", image_id=4),
        ]
    )
    assert result["status"] == "available"
    assert result["allowance_range_inr"] == ["25000", "50000"]
    assert result["band"] == "mixed"


# ---- severe / structural / safety-critical ----

def test_safety_critical_type_is_unavailable_with_inspection_warning():
    for label in ("shattered_glass", "broken_lamp", "flat_tire", "torn", "hole"):
        result = compute_demo_repair_allowance([_finding(label)])
        assert result["status"] == "unavailable", label
        assert result["requires_professional_inspection"] is True
        assert result["allowance_range_inr"] is None
        assert "professional inspection" in result["warning"]


def test_severe_severity_is_unavailable():
    result = compute_demo_repair_allowance([_finding("dent", severity="severe")])
    assert result["status"] == "unavailable"
    assert result["requires_professional_inspection"] is True


# ---- duplicate / confidence safeguards ----

def test_duplicate_findings_do_not_inflate_allowance():
    same = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1), _finding("scratch", image_id=1)]
    )
    assert same["allowance_range_inr"] == ["10000", "10000"]
    distinct = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1), _finding("scratch", image_id=2)]
    )
    assert distinct["allowance_range_inr"] == ["10000", "10000"]


def test_confidence_is_not_treated_as_damage_measurement():
    low_confidence = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1, confidence=0.2)]
    )
    high_confidence = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1, confidence=0.99)]
    )
    assert low_confidence["allowance_range_inr"] == high_confidence["allowance_range_inr"]


def test_no_findings_produce_no_arbitrary_cost():
    result = compute_demo_repair_allowance([])
    assert result["status"] == "no_findings"
    assert result["allowance_range_inr"] is None
    assert result["representative_inr"] is None


def test_unknown_labels_produce_no_arbitrary_cost():
    result = compute_demo_repair_allowance([_finding("unrecognized_label")])
    assert result["status"] == "no_classifiable_findings"
    assert result["allowance_range_inr"] is None


# ---- always labelled as a demo estimate ----

def test_result_is_always_labelled_demo_and_not_evidence_backed():
    for findings in (
        [_finding("scratch")],
        [_finding("dent"), _finding("scratch"), _finding("crack")],
        [_finding("shattered_glass")],
    ):
        result = compute_demo_repair_allowance(findings)
        assert result["is_demo"] is True
        assert result["is_evidence_backed"] is False
