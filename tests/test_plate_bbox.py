"""Focused unit tests for the Phase 3.5 M1 plate bbox/crop modules."""

import math
from io import BytesIO

from PIL import Image, ImageOps
import pytest

from app.plate.bbox import pad_bbox, validate_bbox
from app.plate.core import PlateBBoxError, PlateInputError, PlateProcessingError
from app.plate.geometry import extract_plate_crop, load_image


def make_png(size=(200, 100), color="gray") -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


# ---- validate_bbox ---------------------------------------------------------------

def test_valid_bbox_within_image_is_accepted():
    result = validate_bbox((10.0, 20.0, 110.0, 70.0), image_width=200, image_height=100)
    assert result == (10.0, 20.0, 110.0, 70.0)


def test_bbox_accepts_integer_values_and_returns_floats():
    result = validate_bbox((1, 2, 10, 20), image_width=200, image_height=100)
    assert result == (1.0, 2.0, 10.0, 20.0)


def test_bbox_accepts_boundary_touching_coordinates():
    result = validate_bbox((0.0, 0.0, 200.0, 100.0), image_width=200, image_height=100)
    assert result == (0.0, 0.0, 200.0, 100.0)


def test_bbox_rejects_nan():
    with pytest.raises(PlateBBoxError):
        validate_bbox((float("nan"), 0.0, 100.0, 50.0), image_width=200, image_height=100)


def test_bbox_rejects_infinity():
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, math.inf, 50.0), image_width=200, image_height=100)
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, 100.0, -math.inf), image_width=200, image_height=100)


def test_bbox_rejects_reversed_x_coordinates():
    with pytest.raises(PlateBBoxError):
        validate_bbox((100.0, 0.0, 10.0, 50.0), image_width=200, image_height=100)


def test_bbox_rejects_reversed_y_coordinates():
    with pytest.raises(PlateBBoxError):
        validate_bbox((10.0, 50.0, 100.0, 10.0), image_width=200, image_height=100)


def test_bbox_rejects_zero_area_box():
    with pytest.raises(PlateBBoxError):
        validate_bbox((10.0, 10.0, 10.0, 50.0), image_width=200, image_height=100)


def test_bbox_rejects_out_of_bounds_x():
    with pytest.raises(PlateBBoxError):
        validate_bbox((-5.0, 0.0, 100.0, 50.0), image_width=200, image_height=100)
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, 205.0, 50.0), image_width=200, image_height=100)


def test_bbox_rejects_out_of_bounds_y():
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, -1.0, 100.0, 50.0), image_width=200, image_height=100)
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, 100.0, 101.0), image_width=200, image_height=100)


def test_bbox_rejects_non_numeric_values():
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, "oops", 100.0, 50.0), image_width=200, image_height=100)


def test_bbox_rejects_wrong_length():
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, 100.0), image_width=200, image_height=100)


def test_bbox_rejects_non_positive_image_dimensions():
    with pytest.raises(PlateBBoxError):
        validate_bbox((0.0, 0.0, 100.0, 50.0), image_width=0, image_height=100)


# ---- pad_bbox --------------------------------------------------------------------

def test_pad_is_proportional_to_min_side():
    # box 100 wide x 50 tall -> min side 50 -> pad = 0.08*50 = 4.0
    padded = pad_bbox((10.0, 20.0, 110.0, 70.0), image_width=200, image_height=100)
    assert padded == (6, 16, 114, 74)


def test_pad_clamps_to_image_edges():
    padded = pad_bbox((0.0, 0.0, 20.0, 20.0), image_width=100, image_height=100)
    assert padded[0] == 0 and padded[1] == 0


def test_pad_does_not_exceed_image_bounds():
    padded = pad_bbox((90.0, 90.0, 100.0, 100.0), image_width=100, image_height=100)
    assert padded[2] == 100 and padded[3] == 100
    assert padded[0] >= 0 and padded[1] >= 0


def test_pad_max_pad_caps_padding():
    padded = pad_bbox(
        (10.0, 10.0, 110.0, 60.0), image_width=200, image_height=100, max_pad=1.0
    )
    # min side = 50 -> pad 4.0, capped at 1.0
    assert padded == (9, 9, 111, 61)


def test_pad_rejects_negative_proportion():
    with pytest.raises(PlateBBoxError):
        pad_bbox((10.0, 10.0, 50.0, 40.0), image_width=200, image_height=100, proportion=-0.1)


def test_pad_rejects_negative_max_pad():
    with pytest.raises(PlateBBoxError):
        pad_bbox((10.0, 10.0, 50.0, 40.0), image_width=200, image_height=100, max_pad=-1.0)


# ---- geometry / crop extraction --------------------------------------------------

def test_extract_crop_returns_metadata_and_sized_crop():
    content = make_png(size=(200, 100))
    crop = extract_plate_crop(content, (40.0, 30.0, 140.0, 70.0))
    assert crop.image.size == (108, 48)  # padded crop 36..144 x 26..74

    meta = crop.metadata
    assert meta["original_bbox_xyxy_pixels"] == [40.0, 30.0, 140.0, 70.0]
    assert meta["padded_bbox_xyxy_pixels"] == [36, 26, 144, 74]
    assert meta["crop_size"] == {"width": 108, "height": 48}
    assert meta["image_size"] == {"width": 200, "height": 100}


def test_extract_crop_clamps_at_image_edge():
    content = make_png(size=(200, 100))
    crop = extract_plate_crop(content, (0.0, 0.0, 30.0, 20.0))
    padded = crop.metadata["padded_bbox_xyxy_pixels"]
    assert padded[0] == 0 and padded[1] == 0


def test_extract_crop_rejects_undersized_crop_without_stretching():
    # 2x2 box -> even after padding stays far below the 32x16 minimum
    content = make_png(size=(200, 100))
    with pytest.raises(PlateInputError):
        extract_plate_crop(content, (100.0, 50.0, 102.0, 52.0))


def test_extract_crop_rejects_corrupt_image():
    with pytest.raises(PlateInputError):
        extract_plate_crop(b"not an image at all", (0.0, 0.0, 10.0, 10.0))


def test_load_image_rejects_corrupt_bytes():
    with pytest.raises(PlateInputError):
        load_image(b"\x00\x01\x02garbage")


def test_extract_crop_rejects_invalid_bbox():
    content = make_png(size=(200, 100))
    with pytest.raises(PlateBBoxError):
        extract_plate_crop(content, (10.0, 10.0, 500.0, 50.0))


def test_plate_errors_share_base_class():
    assert issubclass(PlateBBoxError, PlateProcessingError)
    assert issubclass(PlateInputError, PlateProcessingError)


# ---- EXIF-orientation coordinate contract ----------------------------------------

def _make_png_with_exif(src_size=(200, 100), orientation=6):
    """A PNG whose raw raster is ``src_size`` but whose EXIF orientation tag
    causes ``ImageOps.exif_transpose`` to rotate it on load (orientation 6
    is a 90-degree rotation, which swaps width and height)."""
    buf = BytesIO()
    img = Image.new("RGB", src_size, color="white")
    exif = Image.Exif()
    exif[274] = orientation  # 274 = Orientation tag
    img.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


def test_load_image_applies_exif_transpose_dimensions():
    content = _make_png_with_exif(src_size=(200, 100), orientation=6)
    img = load_image(content)
    # Orientation 6 is a 90-degree rotation, so the loaded image is 100x200.
    assert img.size == (100, 200)


def test_extract_crop_validates_against_exif_transposed_dims():
    content = _make_png_with_exif(src_size=(200, 100), orientation=6)
    # After transpose the image is 100x200, so x2=180 is out of bounds even
    # though it lies inside the raw 200x100 raster. This proves validation
    # uses the EXIF-transposed dimensions, not the raw byte raster.
    with pytest.raises(PlateBBoxError):
        extract_plate_crop(content, (0.0, 0.0, 180.0, 50.0))
    # A box inside the transposed 100x200 boundary is accepted, and the
    # metadata reports the transposed image dimensions.
    crop = extract_plate_crop(content, (10.0, 10.0, 60.0, 50.0))
    assert crop.metadata["image_size"] == {"width": 100, "height": 200}


def test_extract_crop_aligns_with_exif_transposed_image():
    content = _make_png_with_exif(src_size=(200, 100), orientation=6)
    # A full-frame bbox in transposed coordinates extracts the entire
    # transposed image; the crop must byte-match the transposed image.
    crop = extract_plate_crop(content, (0.0, 0.0, 100.0, 200.0))
    expected = ImageOps.exif_transpose(Image.open(BytesIO(content))).convert("RGB")
    assert crop.image.size == expected.size
    assert crop.image.tobytes() == expected.tobytes()
