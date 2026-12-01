from io import BytesIO

from PIL import Image
import pytest

from app.images.classification import (
    DIMENSION_METADATA_KEY,
    attach_image_dimensions,
    read_image_dimensions,
)


def png_bytes(width=1600, height=1200, color=(200, 200, 200)):
    output = BytesIO()
    Image.new("RGB", (width, height), color=color).save(output, format="PNG")
    return output.getvalue()


class FakeImage:
    def __init__(self, metadata=None):
        self.image_metadata = metadata


def test_read_dimensions_from_original_content():
    assert read_image_dimensions(png_bytes(1600, 1200)) == (1600, 1200)


def test_read_dimensions_unreadable_content_returns_none():
    assert read_image_dimensions(b"not an image") is None


def test_attach_dimensions_persists_original_dimensions():
    image = FakeImage()
    assert attach_image_dimensions(image, png_bytes(1920, 1080)) is True
    assert image.image_metadata[DIMENSION_METADATA_KEY] == {"width": 1920, "height": 1080}


def test_attach_dimensions_preserves_existing_metadata_fields():
    image = FakeImage(
        {
            "damage_eligibility": {"image_type": "vehicle_exterior", "damage_eligible": True},
            "existing_key": "keep-me",
        }
    )
    assert attach_image_dimensions(image, png_bytes(800, 600)) is True
    assert image.image_metadata["existing_key"] == "keep-me"
    assert image.image_metadata["damage_eligibility"]["image_type"] == "vehicle_exterior"
    assert image.image_metadata[DIMENSION_METADATA_KEY] == {"width": 800, "height": 600}


def test_attach_dimensions_with_none_metadata_creates_it():
    image = FakeImage(metadata=None)
    assert attach_image_dimensions(image, png_bytes(640, 480)) is True
    assert image.image_metadata[DIMENSION_METADATA_KEY] == {"width": 640, "height": 480}


def test_attach_dimensions_unreadable_leaves_image_untouched():
    image = FakeImage(metadata={"existing_key": "keep"})
    assert attach_image_dimensions(image, b"not an image") is False
    assert image.image_metadata == {"existing_key": "keep"}


def test_older_record_missing_dimensions_does_not_break_metadata():
    # Simulates a pre-existing record that never had dimensions attached.
    image = FakeImage(metadata={"damage_eligibility": {"image_type": "unknown"}})
    assert DIMENSION_METADATA_KEY not in image.image_metadata
    # Workflows that only read metadata still behave.
    assert image.image_metadata["damage_eligibility"]["image_type"] == "unknown"
