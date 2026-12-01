"""Tests for ``app/damage/occupancy.py`` (M-A.5).

Covers the relative bounding-box occupancy metric. The metric is strictly a
bounding-box occupancy proxy: not damaged surface area, not severity, not
physical area.
"""

import math
import pickle

import pytest

from app.damage.occupancy import relative_box_occupancy


def _ratio(box, width, height):
    result = relative_box_occupancy(box, width, height)
    assert result.valid, f"expected valid result, got: {result.reason} ({result})"
    return result.relative_box_occupancy


# --- Known box/image ratios -------------------------------------------------


def test_known_ratio_quarter():
    # 960x540 box in a 1920x1080 image -> (960*540)/(1920*1080) = 0.25
    assert _ratio((0, 0, 960, 540), 1920, 1080) == pytest.approx(0.25)


def test_known_ratio_half_width():
    # 960x1080 in 1920x1080 -> 0.5
    assert _ratio((0, 0, 960, 1080), 1920, 1080) == pytest.approx(0.5)


def test_known_ratio_center_offset():
    # box (160, 120, 480, 360) in 640x480 -> (320*240)/(640*480) = 0.25
    assert _ratio((160, 120, 480, 360), 640, 480) == pytest.approx(0.25)


def test_known_ratio_tenth():
    assert _ratio((0, 0, 100, 100), 1000, 1000) == pytest.approx(0.01)


# --- Full-image occupancy ---------------------------------------------------


def test_full_image_occupancy():
    assert _ratio((0, 0, 640, 480), 640, 480) == pytest.approx(1.0)


def test_full_image_occupancy_after_clip():
    # Larger than the image, clipped down to full image.
    assert _ratio((-100, -100, 1000, 900), 640, 480) == pytest.approx(1.0)


# --- Proportional scaling ---------------------------------------------------


def test_equivalent_proportions_different_resolutions():
    # Same fraction at two resolutions -> identical ratio.
    r1 = _ratio((0, 0, 320, 180), 640, 360)  # 0.25
    r2 = _ratio((0, 0, 1920, 1080), 3840, 2160)  # 0.25
    assert r1 == pytest.approx(0.25)
    assert r2 == pytest.approx(0.25)
    assert r1 == r2


def test_small_image_and_large_image_same_proportion():
    small = _ratio((0, 0, 10, 10), 100, 100)
    large = _ratio((0, 0, 500, 500), 5000, 5000)
    assert small == pytest.approx(0.01)
    assert large == pytest.approx(0.01)
    assert small == large


# --- Fractional coordinates -------------------------------------------------


def test_fractional_coordinates():
    r = _ratio((0.5, 0.5, 320.5, 240.5), 640, 480)
    expected = (320.0 * 240.0) / (640.0 * 480.0)
    assert r == pytest.approx(expected)


# --- Partially out-of-bounds (clipped) --------------------------------------


def test_clip_left_out_of_bounds():
    # x1 = -100 clips to 0. box (0,0,200,200) in 400x400 -> 0.25
    assert _ratio((-100, 0, 200, 200), 400, 400) == pytest.approx(0.25)


def test_clip_right_out_of_bounds():
    # x2 = 600 clips to 400. box (200,0,600,200) -> (200*200)/(400*400)=0.25
    assert _ratio((200, 0, 600, 200), 400, 400) == pytest.approx(0.25)


def test_clip_bottom_out_of_bounds():
    # y2 = 500 clips to 400. (0,200,400,500) -> (400*200)/(400*400)=0.5
    assert _ratio((0, 200, 400, 500), 400, 400) == pytest.approx(0.5)


def test_clip_after_clip_can_cover_whole_image():
    assert _ratio((-50, -50, 450, 450), 400, 400) == pytest.approx(1.0)


# --- Missing / invalid image dimensions -------------------------------------


def test_missing_dimensions():
    result = relative_box_occupancy((0, 0, 10, 10), None, None)
    assert not result.valid
    assert result.reason == "missing_image_dimensions"
    assert result.relative_box_occupancy is None


def test_partially_missing_dimensions():
    result = relative_box_occupancy((0, 0, 10, 10), 100, None)
    assert not result.valid
    assert result.reason == "missing_image_dimensions"


def test_non_positive_dimensions():
    result = relative_box_occupancy((0, 0, 10, 10), 0, 100)
    assert not result.valid
    assert result.reason == "invalid_image_dimensions"


def test_float_dimensions_rejected():
    result = relative_box_occupancy((0, 0, 10, 10), 100.0, 100)
    assert not result.valid
    assert result.reason == "invalid_image_dimensions"


# --- Invalid / reversed / zero-area boxes -----------------------------------


@pytest.mark.parametrize(
    "box",
    [
        (10, 10, 5, 20),  # reversed x
        (5, 20, 10, 10),  # reversed y
        (0, 0, 0, 50),  # zero width
        (0, 0, 50, 0),  # zero height
    ],
)
def test_invalid_boxes(box):
    result = relative_box_occupancy(box, 100, 100)
    assert not result.valid
    assert result.relative_box_occupancy is None


def test_reversed_never_becomes_valid():
    result = relative_box_occupancy((10, 10, 5, 20), 100, 100)
    assert result.reason == "reversed"


def test_zero_area_reason():
    result = relative_box_occupancy((0, 0, 50, 0), 100, 100)
    assert result.reason == "zero_area"


def test_fully_out_of_bounds():
    result = relative_box_occupancy((200, 200, 300, 300), 100, 100)
    assert not result.valid
    assert result.reason == "out_of_bounds"


# --- Non-finite values ------------------------------------------------------


@pytest.mark.parametrize(
    "box",
    [
        (float("nan"), 0, 10, 10),
        (0, 0, float("inf"), 10),
        (0, 0, 10, float("-inf")),
    ],
)
def test_non_finite_coordinates(box):
    result = relative_box_occupancy(box, 100, 100)
    assert not result.valid
    assert result.reason == "non_finite"


# --- Ratio bounds & provenance ---------------------------------------------


def test_ratio_within_bounds():
    result = relative_box_occupancy((10, 10, 110, 110), 200, 200)
    assert result.valid
    assert 0.0 <= result.relative_box_occupancy <= 1.0


def test_raw_box_preserved():
    raw = (10.0, 10.0, 110.0, 110.0)
    result = relative_box_occupancy(raw, 200, 200)
    assert result.raw_box == raw


def test_normalized_box_present_on_valid():
    result = relative_box_occupancy((-50, 0, 150, 100), 200, 200)
    assert result.valid
    assert result.normalized_box == (0.0, 0.0, 150.0, 100.0)


# --- Deterministic serialization -------------------------------------------


def test_stable_serialization():
    result = relative_box_occupancy((0, 0, 50, 50), 100, 100)
    d = result.as_dict()
    assert d["relative_box_occupancy"] == pytest.approx(0.25)
    assert d["valid"] is True
    assert d["reason"] is None
    assert d["normalized_box"] == [0.0, 0.0, 50.0, 50.0]
    assert d["raw_box"] == [0.0, 0.0, 50.0, 50.0]
    assert d["image_width"] == 100
    assert d["image_height"] == 100


def test_invalid_serialization():
    result = relative_box_occupancy((0, 0, 50, 50), None, None)
    d = result.as_dict()
    assert d["relative_box_occupancy"] is None
    assert d["valid"] is False
    assert d["reason"] == "missing_image_dimensions"


def test_pickle_roundtrip():
    result = relative_box_occupancy((0, 0, 50, 50), 100, 100)
    loaded = pickle.loads(pickle.dumps(result))
    assert loaded == result
    assert loaded.relative_box_occupancy == result.relative_box_occupancy


def test_internal_calculation_not_rounded():
    # 1/3 box -> ratio 1/3, which is not representable in binary; assert the
    # stored value is the exact float64 and not a rounded 0.33.
    ratio = _ratio((0, 0, 100, 100), 300, 100)
    assert ratio == pytest.approx(1.0 / 3.0)
    assert ratio != pytest.approx(0.33)


# --- Overlapping detections remain independent ------------------------------


def test_overlapping_detections_remain_independent():
    # Two overlapping boxes are computed independently; neither is merged, and
    # we never sum across findings in this milestone.
    box_a = (0, 0, 200, 200)
    box_b = (100, 100, 300, 300)
    ra = _ratio(box_a, 400, 400)  # 0.25
    rb = _ratio(box_b, 400, 400)  # 0.25
    assert ra == pytest.approx(0.25)
    assert rb == pytest.approx(0.25)
    # They do overlap, but no union/max/sum is computed here.
    assert ra == rb
