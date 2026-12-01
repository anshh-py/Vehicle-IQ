"""Focused tests for the separate ``damage_intelligence`` report block.

Coverage (M-A.7):
* Complete evidence (known label, valid box, dimensions) → valid occupancy, severity.
* Missing dimensions → unavailable occupancy (never zero).
* Invalid/reversed/zero-area/OOB boxes → unavailable occupancy (never zero).
* Unknown labels → canonical ``unknown`` and insufficient_evidence severity.
* Multiple detections → independent entries, each self-contained.
* Older records (no dimensions / no canonical metadata) → still serialize.
* Stable serialization (as JSON-able dict).
* Regression assertions: valuation/pricing outputs in the report remain
  unchanged by the new block.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.damage.intelligence import build_damage_intelligence


def _finding(**overrides):
    base = {
        "id": "11111111-1111-1111-1111-111111111111",
        "image_id": "22222222-2222-2222-2222-222222222222",
        "damage_type": "dent",
        "model_name": "local_yolo11m",
        "confidence": 0.91,
        "bounding_box": {"x1": 10, "y1": 20, "x2": 110, "y2": 120, "coordinate_space": "original_image_pixels"},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _metadata(width=1000, height=800):
    return {"image_dimensions": {"width": width, "height": height}}


# --- Complete evidence ------------------------------------------------------


def test_complete_evidence_yields_valid_occupancy_and_severity():
    result = build_damage_intelligence(_finding(), _metadata())
    assert result["canonical_category"] == "dent"
    assert result["known_category"] is True
    assert result["provider_model"] == "local_yolo11m"
    assert result["bounding_box"]["valid"] is True
    assert result["bounding_box"]["normalized"] == [10.0, 20.0, 110.0, 120.0]
    assert result["relative_box_occupancy"]["valid"] is True
    # 100 x 100 / (1000 x 800)
    assert result["relative_box_occupancy"]["value"] == pytest.approx(10000 / 800000)
    assert result["severity"]["level"] in {"minor", "moderate"}
    assert result["severity"]["rule_ids"]


# --- Missing dimensions -----------------------------------------------------


def test_missing_dimensions_yield_unavailable_occupancy_not_zero():
    result = build_damage_intelligence(_finding(), {})
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["relative_box_occupancy"]["value"] is None
    assert result["relative_box_occupancy"]["reason"] == "missing_image_dimensions"
    # Severity still derives from the category floor; occupancy is not zero.
    assert result["severity"]["level"] in {"minor", "moderate"}


def test_missing_metadata_object_yields_unavailable_occupancy():
    result = build_damage_intelligence(_finding(), None)
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["relative_box_occupancy"]["value"] is None


def test_invalid_dimensions_types_yield_unavailable_occupancy():
    result = build_damage_intelligence(_finding(), {"image_dimensions": {"width": "big", "height": 800}})
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["relative_box_occupancy"]["value"] is None


# --- Invalid boxes ----------------------------------------------------------


def test_reversed_box_yields_unavailable_occupancy():
    f = _finding(bounding_box={"x1": 110, "y1": 120, "x2": 10, "y2": 20})
    result = build_damage_intelligence(f, _metadata())
    assert result["bounding_box"]["valid"] is False
    assert result["bounding_box"]["reason"] == "reversed"
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["relative_box_occupancy"]["value"] is None


def test_zero_area_box_yields_unavailable_occupancy():
    f = _finding(bounding_box={"x1": 10, "y1": 20, "x2": 10, "y2": 120})
    result = build_damage_intelligence(f, _metadata())
    assert result["bounding_box"]["reason"] == "zero_area"
    assert result["relative_box_occupancy"]["valid"] is False


def test_fully_out_of_bounds_box_yields_unavailable_occupancy():
    f = _finding(bounding_box={"x1": 9990, "y1": 20, "x2": 9999, "y2": 120})
    result = build_damage_intelligence(f, _metadata())
    assert result["bounding_box"]["reason"] == "out_of_bounds"
    assert result["relative_box_occupancy"]["valid"] is False


def test_malformed_box_yields_unavailable_occupancy():
    f = _finding(bounding_box={"x1": 1})
    result = build_damage_intelligence(f, _metadata())
    assert result["bounding_box"]["valid"] is False
    assert result["relative_box_occupancy"]["valid"] is False


def test_partially_out_of_bounds_box_is_clipped_and_valid():
    f = _finding(bounding_box={"x1": -50, "y1": 20, "x2": 110, "y2": 120})
    result = build_damage_intelligence(f, _metadata())
    assert result["bounding_box"]["valid"] is True
    assert result["bounding_box"]["normalized"][0] == 0.0
    assert result["relative_box_occupancy"]["valid"] is True


# --- Unknown labels ---------------------------------------------------------


def test_unknown_label_stays_unknown_with_insufficient_evidence():
    f = _finding(damage_type="alien damage")
    result = build_damage_intelligence(f, _metadata())
    assert result["canonical_category"] == "unknown"
    assert result["known_category"] is False
    assert result["severity"]["level"] == "insufficient_evidence"


def test_unknown_label_preserves_raw_label():
    f = _finding(damage_type="some weird label")
    result = build_damage_intelligence(f, _metadata())
    assert result["original_label"] == "some weird label"
    assert result["canonical_category"] == "unknown"


# --- Multiple detections ----------------------------------------------------


def test_multiple_detections_remain_independent():
    findings = [
        _finding(id="a", damage_type="dent", bounding_box={"x1": 10, "y1": 20, "x2": 60, "y2": 70}),
        _finding(id="b", damage_type="shattered_glass", bounding_box={"x1": 200, "y1": 200, "x2": 400, "y2": 400}),
    ]
    blocks = [build_damage_intelligence(f, _metadata()) for f in findings]
    assert len(blocks) == 2
    assert blocks[0]["finding_id"] != blocks[1]["finding_id"]
    assert blocks[0]["canonical_category"] == "dent"
    assert blocks[1]["canonical_category"] == "shattered_glass"
    # Each is self-contained; no aggregation/summing.
    assert blocks[0]["relative_box_occupancy"]["value"] is not None
    assert blocks[1]["relative_box_occupancy"]["value"] is not None


def test_overlapping_detections_do_not_merge():
    box = {"x1": 10, "y1": 20, "x2": 200, "y2": 200}
    a = build_damage_intelligence(_finding(id="a", bounding_box=dict(box)), _metadata())
    b = build_damage_intelligence(_finding(id="b", bounding_box=dict(box)), _metadata())
    assert a["relative_box_occupancy"]["value"] == b["relative_box_occupancy"]["value"]


# --- Older records ----------------------------------------------------------


def test_older_record_without_dimensions_serializes():
    result = build_damage_intelligence(_finding(), None)
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["severity"]["level"] in {"minor", "moderate"}
    assert "unavailable" in result["limitations"][0] or "unavailable" in str(result["limitations"])


def test_older_record_without_canonical_metadata_serializes():
    f = _finding(damage_type="scratch", bounding_box=None)
    result = build_damage_intelligence(f, {})
    assert result["bounding_box"]["valid"] is False
    assert result["relative_box_occupancy"]["valid"] is False
    assert result["canonical_category"] == "scratch"


# --- Serialization ----------------------------------------------------------


def test_serialization_is_json_able_and_stable():
    result = build_damage_intelligence(_finding(), _metadata())
    payload = json.dumps(result)
    assert isinstance(payload, str)
    reloaded = json.loads(payload)
    assert reloaded == result
    # Re-running is deterministic.
    again = build_damage_intelligence(_finding(), _metadata())
    assert again == result


def test_limitations_never_call_occupancy_physical_area():
    result = build_damage_intelligence(_finding(), _metadata())
    joined = " ".join(result["limitations"]).lower()
    assert "occupancy" in joined
    assert "not the actual damaged surface area" in " ".join(result["limitations"]).lower()


# --- Regression: valuation/pricing untouched --------------------------------


def test_block_contains_no_valuation_or_pricing_keys():
    result = build_damage_intelligence(_finding(), _metadata())
    for key in ("price", "valuation", "pricing", "repair_cost", "component"):
        assert key not in result, f"damage_intelligence must not emit {key!r}"


def test_block_never_invents_component_or_repair_cost():
    result = build_damage_intelligence(_finding(), _metadata())
    assert "component" not in result
    assert "repair" not in json.dumps(result).lower()
