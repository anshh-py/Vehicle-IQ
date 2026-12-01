"""Tests for the transparent damage severity heuristic (app/damage/severity.py)."""

import pickle

import pytest

from app.damage.canonical import CanonicalDamageType
from app.damage.severity import (
    MODERATE_OCCUPANCY_THRESHOLD,
    SeverityAssessment,
    SeverityBasis,
    SeverityLevel,
    assess_severity,
)

W, H = 1000, 800


def _box_for_area_fraction(fraction: float) -> tuple[float, float, float, float]:
    """Return an in-bounds box whose occupancy is ~``fraction`` of the image."""
    image_area = float(W * H)
    # Use a square-ish box; compute needed side for the given fraction.
    import math

    side = math.sqrt(fraction * image_area)
    # Keep inside bounds.
    x1, y1 = 100.0, 100.0
    return (x1, y1, x1 + side, y1 + side)


# ---------------------------------------------------------------------------
# Every canonical damage type
# ---------------------------------------------------------------------------

def test_every_canonical_type_is_classified_or_explicitly_unknown():
    for typ in CanonicalDamageType:
        result = assess_severity(typ, box=(10, 10, 20, 20), image_width=W, image_height=H)
        assert isinstance(result, SeverityAssessment)
        # Never an unhandled type; unknown maps to insufficient evidence.
        if typ is CanonicalDamageType.UNKNOWN:
            assert result.severity is SeverityLevel.INSUFFICIENT_EVIDENCE
            assert result.basis is SeverityBasis.INSUFFICIENT_EVIDENCE
        else:
            assert result.severity in {
                SeverityLevel.MINOR,
                SeverityLevel.MODERATE,
                SeverityLevel.SEVERE,
                SeverityLevel.INSUFFICIENT_EVIDENCE,
            }
            assert result.canonical is typ


def test_high_significance_categories_never_minor():
    high = [
        CanonicalDamageType.CRACK,
        CanonicalDamageType.SHATTERED_GLASS,
        CanonicalDamageType.BROKEN_LAMP,
        CanonicalDamageType.FLAT_TIRE,
        CanonicalDamageType.LOST_PARTS,
        CanonicalDamageType.TORN,
        CanonicalDamageType.HOLE,
    ]
    for typ in high:
        # Tiny box -> must still not be minor.
        result = assess_severity(typ, box=(490, 390, 495, 394), image_width=W, image_height=H)
        assert result.severity is SeverityLevel.MODERATE, typ
        assert result.basis is SeverityBasis.CATEGORY_FLOOR
        # Rule id present and stable.
        assert "R-CAT-FLOOR-HIGH" in result.rule_ids


def test_cosmetic_categories_minor_when_small():
    for typ in (CanonicalDamageType.DENT, CanonicalDamageType.SCRATCH):
        result = assess_severity(typ, box=(10, 10, 30, 30), image_width=W, image_height=H)
        assert result.severity is SeverityLevel.MINOR, typ
        assert result.basis is SeverityBasis.CATEGORY_FLOOR
        assert "R-CAT-FLOOR-LOW" in result.rule_ids


# ---------------------------------------------------------------------------
# Occupancy-driven single-step upgrade (cosmetic only)
# ---------------------------------------------------------------------------

def test_cosmetic_raised_to_moderate_when_large_occupancy():
    big = _box_for_area_fraction(0.30)
    for typ in (CanonicalDamageType.DENT, CanonicalDamageType.SCRATCH):
        result = assess_severity(typ, box=big, image_width=W, image_height=H)
        assert result.basis is SeverityBasis.OCCUPANCY_EXTENSION
        assert result.severity is SeverityLevel.MODERATE
        assert "R-OCC-RAISE-MODERATE" in result.rule_ids


def test_cosmetic_stays_minor_below_threshold():
    small = _box_for_area_fraction(0.005)
    for typ in (CanonicalDamageType.DENT, CanonicalDamageType.SCRATCH):
        result = assess_severity(typ, box=small, image_width=W, image_height=H)
        assert result.severity is SeverityLevel.MINOR
        assert result.basis is SeverityBasis.CATEGORY_FLOOR


def test_threshold_boundary_exact_value_raises():
    # Exact threshold value -> >= fires.
    box = _box_for_area_fraction(MODERATE_OCCUPANCY_THRESHOLD)
    result = assess_severity(
        CanonicalDamageType.DENT, box=box, image_width=W, image_height=H
    )
    assert result.severity is SeverityLevel.MODERATE


def test_threshold_boundary_just_below_does_not_raise():
    # Slightly below threshold -> stays minor.
    fr = MODERATE_OCCUPANCY_THRESHOLD * 0.999
    box = _box_for_area_fraction(fr)
    result = assess_severity(
        CanonicalDamageType.DENT, box=box, image_width=W, image_height=H
    )
    assert result.severity is SeverityLevel.MINOR


def test_full_image_occupancy_is_moderate_not_severe():
    # A box covering the whole image is still only moderate for a cosmetic type.
    result = assess_severity(
        CanonicalDamageType.SCRATCH, box=(0, 0, W, H), image_width=W, image_height=H
    )
    assert result.severity is SeverityLevel.MODERATE
    # Occupancy is exactly 1.0.
    assert result.occupancy is not None
    assert result.occupancy.relative_box_occupancy == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Invalid / missing occupancy
# ---------------------------------------------------------------------------

def test_missing_dimensions_yields_floor_not_zero_damage():
    result = assess_severity(CanonicalDamageType.DENT, box=(10, 10, 30, 30))
    # Still classified from category floor; not treated as zero damage.
    assert result.severity is SeverityLevel.MINOR
    assert result.occupancy is not None
    assert result.occupancy.valid is False
    assert "missing_image_dimensions" in (result.occupancy.reason or "")


def test_missing_box_yields_floor_not_zero_damage():
    result = assess_severity(CanonicalDamageType.SCRATCH, box=None, image_width=W, image_height=H)
    assert result.severity is SeverityLevel.MINOR
    assert result.occupancy is not None
    assert result.occupancy.valid is False


def test_invalid_box_is_not_zero_damage():
    # Reversed box -> invalid occupancy; still floored, never zero/invented.
    result = assess_severity(
        CanonicalDamageType.DENT, box=(30, 30, 10, 10), image_width=W, image_height=H
    )
    assert result.occupancy is not None
    assert result.occupancy.valid is False
    assert result.occupancy.reason == "reversed"
    assert result.severity is SeverityLevel.MINOR


# ---------------------------------------------------------------------------
# Non-finite / malformed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_box",
    [
        (float("nan"), 0, 10, 10),
        (0, float("inf"), 10, 10),
        (0, 0, float("-inf"), 10),
        (0, 0, 10, 10, 5),
        ("a", "b", "c", "d"),
        None,
    ],
)
def test_malformed_and_non_finite_boxes_never_zero_damage(bad_box):
    result = assess_severity(CanonicalDamageType.DENT, box=bad_box, image_width=W, image_height=H)
    # Occupancy invalid, but classification still floored at minor.
    assert result.occupancy is not None
    assert result.occupancy.valid is False
    assert result.severity is SeverityLevel.MINOR


# ---------------------------------------------------------------------------
# Determinism and serialization
# ---------------------------------------------------------------------------

def test_result_is_deterministic():
    args = dict(box=(10, 10, 200, 200), image_width=W, image_height=H)
    a = assess_severity(CanonicalDamageType.DENT, **args)
    b = assess_severity(CanonicalDamageType.DENT, **args)
    assert a == b
    assert a.as_dict() == b.as_dict()


def test_stable_serialization_fields():
    result = assess_severity(CanonicalDamageType.SCRATCH, box=(10, 10, 200, 200), image_width=W, image_height=H)
    d = result.as_dict()
    assert d["severity"] == result.severity.value
    assert d["basis"] == result.basis.value
    assert isinstance(d["rule_ids"], list)
    assert d["canonical"] == "scratch"
    assert d["occupancy"]["relative_box_occupancy"] is not None
    # Field name is stable.
    assert "relative_box_occupancy" in d["occupancy"]
    # Pickle round-trip (frozen dataclass).
    assert pickle.loads(pickle.dumps(result)) == result


# ---------------------------------------------------------------------------
# Confidence / severity separation
# ---------------------------------------------------------------------------

def test_confidence_is_not_an_input():
    # The function signature has no confidence parameter; verify it does not
    # appear and that severity is independent of any confidence value.
    import inspect

    sig = inspect.signature(assess_severity)
    assert "confidence" not in sig.parameters


def test_severity_never_severe_from_current_evidence():
    # Sweep all canonical types and several occupancy values; SEVERE must never
    # be emitted by this heuristic.
    for typ in CanonicalDamageType:
        for box in [
            (0, 0, W, H),
            (10, 10, 500, 400),
            (100, 100, 250, 200),
            (10, 10, 30, 30),
            None,
        ]:
            result = assess_severity(typ, box=box, image_width=W, image_height=H)
            assert result.severity is not SeverityLevel.SEVERE, (typ, box)
