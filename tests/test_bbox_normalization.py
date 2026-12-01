import math

import pytest

from app.damage.bbox import normalize_box


def test_valid_in_bounds_box_passes_through():
    result = normalize_box((10, 20, 90, 80), 100, 100)
    assert result.valid is True
    assert result.reason is None
    assert result.normalized == (10.0, 20.0, 90.0, 80.0)
    assert result.raw_box == (10.0, 20.0, 90.0, 80.0)
    assert result.image_width == 100
    assert result.image_height == 100


def test_partially_out_of_bounds_box_is_clipped():
    result = normalize_box((-5, 10, 105, 110), 100, 100)
    assert result.valid is True
    assert result.normalized == (0.0, 10.0, 100.0, 100.0)
    # Raw coordinates preserved for provenance.
    assert result.raw_box == (-5.0, 10.0, 105.0, 110.0)


def test_partially_out_of_bounds_box_clips_left_and_top():
    result = normalize_box((-20, -30, 50, 40), 100, 100)
    assert result.valid is True
    assert result.normalized == (0.0, 0.0, 50.0, 40.0)


def test_fully_out_of_bounds_box_is_invalid():
    result = normalize_box((110, 110, 200, 200), 100, 100)
    assert result.valid is False
    assert result.reason == "out_of_bounds"


def test_fully_out_of_bounds_negative_is_invalid():
    result = normalize_box((-50, -50, -10, -10), 100, 100)
    assert result.valid is False
    assert result.reason == "out_of_bounds"


def test_box_left_of_image_is_invalid():
    result = normalize_box((-100, 10, -5, 20), 100, 100)
    assert result.valid is False
    assert result.reason == "out_of_bounds"


def test_reversed_coordinates_are_invalid_not_swapped():
    result = normalize_box((90, 20, 10, 80), 100, 100)
    assert result.valid is False
    assert result.reason == "reversed"


def test_reversed_y_coordinates_are_invalid():
    result = normalize_box((10, 80, 90, 20), 100, 100)
    assert result.valid is False
    assert result.reason == "reversed"


def test_zero_area_box_is_invalid():
    # Collapsed width.
    assert normalize_box((10, 20, 10, 80), 100, 100).reason == "zero_area"
    # Collapsed height.
    assert normalize_box((10, 20, 90, 20), 100, 100).reason == "zero_area"


def test_negative_area_is_reversed_and_invalid():
    # x2 < x1 yields negative area; treated as reversed, never swapped.
    result = normalize_box((50, 20, 30, 80), 100, 100)
    assert result.valid is False
    assert result.reason == "reversed"


def test_nan_is_invalid():
    result = normalize_box((math.nan, 20, 90, 80), 100, 100)
    assert result.valid is False
    assert result.reason == "non_finite"


def test_infinity_is_invalid():
    result = normalize_box((10, 20, math.inf, 80), 100, 100)
    assert result.valid is False
    assert result.reason == "non_finite"


def test_non_finite_negative_infinity_is_invalid():
    result = normalize_box((10, 20, 90, -math.inf), 100, 100)
    assert result.valid is False
    assert result.reason == "non_finite"


def test_missing_image_dimensions_are_invalid():
    result = normalize_box((10, 20, 90, 80), None, 100)
    assert result.valid is False
    assert result.reason == "missing_image_dimensions"
    result = normalize_box((10, 20, 90, 80), 100, None)
    assert result.valid is False
    assert result.reason == "missing_image_dimensions"


def test_non_positive_image_dimensions_are_invalid():
    assert normalize_box((10, 20, 90, 80), 0, 100).reason == "invalid_image_dimensions"
    assert normalize_box((10, 20, 90, 80), 100, 0).reason == "invalid_image_dimensions"
    assert normalize_box((10, 20, 90, 80), -100, 100).reason == "invalid_image_dimensions"
    assert normalize_box((10, 20, 90, 80), 100, -100).reason == "invalid_image_dimensions"


def test_non_integer_image_dimensions_are_invalid():
    result = normalize_box((10, 20, 90, 80), 100.0, 100)
    assert result.valid is False
    assert result.reason == "invalid_image_dimensions"


def test_malformed_box_is_invalid():
    assert normalize_box(None, 100, 100).reason == "malformed_box"
    assert normalize_box((10, 20, 90), 100, 100).reason == "malformed_box"
    assert normalize_box("not-a-box", 100, 100).reason == "malformed_box"
    assert normalize_box((10, "a", 90, 80), 100, 100).reason == "malformed_box"


def test_original_provider_response_is_not_mutated():
    original = [-5, 10, 105, 110]
    result = normalize_box(original, 100, 100)
    assert result.valid is True
    # The caller's list is unchanged.
    assert original == [-5, 10, 105, 110]


def test_stable_serialization():
    result = normalize_box((10, 20, 90, 80), 100, 100)
    serialized = result.as_dict()
    assert serialized == {
        "valid": True,
        "reason": None,
        "normalized": [10.0, 20.0, 90.0, 80.0],
        "raw_box": [10.0, 20.0, 90.0, 80.0],
        "image_width": 100,
        "image_height": 100,
    }
    invalid = normalize_box((90, 20, 10, 80), 100, 100)
    assert invalid.as_dict()["valid"] is False
    assert invalid.as_dict()["normalized"] is None
    assert invalid.as_dict()["reason"] == "reversed"


def test_float_coordinates_are_accepted():
    result = normalize_box((10.5, 20.25, 89.75, 79.5), 100, 100)
    assert result.valid is True
    assert result.normalized == (10.5, 20.25, 89.75, 79.5)
