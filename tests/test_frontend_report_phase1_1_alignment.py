"""Regression tests for Phase 1.1: damage annotation coordinate alignment.

The gallery previously used `aspect-ratio: 16/10` plus `object-fit: cover` on
`img`, while the SVG annotation overlay maps original-image pixel coordinates
onto the whole frame. Whenever the photo's natural aspect ratio differs from
16/10, the image is cropped (cover) and the overlay misaligns.

The fix:
- The gallery image is displayed uncropped: width 100%, height auto, block, no
  forced 16:10 crop, original aspect ratio preserved.
- The annotation frame is `position: relative` so the SVG layer (inset 0,
  width/height 100%) is anchored precisely to the rendered image box.
- The JS overlay already converts normalized (0..1) or pixel coordinates using
  the image's natural dimensions as the viewBox, skips invalid boxes, handles
  multiple findings per photo, and defers drawing until the image is loaded.

These are static-analysis checks over the frontend source/stylesheet, matching
the convention of the other frontend tests.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
STYLES = (FRONTEND / "styles.css").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


GALLERY = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")


# ---- CSS: no cropping, uncropped image, anchored frame ----

def test_gallery_image_is_not_cropped_by_object_fit_cover():
    # The annotated gallery must not use object-fit: cover (which crops).
    assert "object-fit: cover" not in STYLES.split(".gallery-grid")[1].split(".compare-rows")[0]


def test_gallery_image_preserves_original_aspect_ratio():
    # width 100% + height auto + block preserves the natural aspect ratio.
    gallery_css = STYLES.split(".gallery-grid")[1].split(".compare-rows")[0]
    assert "width: 100%; height: auto; display: block;" in gallery_css
    assert "aspect-ratio" not in gallery_css


def test_gallery_annotation_frame_is_position_relative():
    # The frame must be the containing block for the absolutely-positioned SVG.
    assert ".gallery-image-frame { position: relative; }" in STYLES


def test_svg_overlay_is_anchored_to_frame():
    # The shared annotation layer is positioned over the full frame so it matches
    # the rendered image box exactly.
    assert ".damage-annotation-layer { position: absolute; inset: 0;" in STYLES


# ---- JS: coordinate mapping, multiple boxes, loading, invalid-box handling ----

def test_annotation_uses_natural_dimensions_for_viewbox_and_scaling():
    assert "img.naturalWidth" in GALLERY
    assert "img.naturalHeight" in GALLERY
    assert "annotation.setAttribute('viewBox', '0 0 ' + img.naturalWidth + ' ' + img.naturalHeight);" in GALLERY


def test_annotation_normalizes_zero_to_one_coordinates_by_natural_dimensions():
    # 1536x1024 / 16:9 / portrait all flow through the same normalized scaling,
    # which maps onto the natural (un-cropped) dimensions.
    assert "x1 *= img.naturalWidth; x2 *= img.naturalWidth;" in GALLERY
    assert "y1 *= img.naturalHeight; y2 *= img.naturalHeight;" in GALLERY


def test_annotation_handles_multiple_detections_on_one_photo():
    # The box-drawing loop runs per finding for the image.
    assert "findingsForImage.forEach(finding => {" in GALLERY


def test_annotation_skips_boxes_without_valid_coordinates():
    assert "!['x1', 'y1', 'x2', 'y2'].every(key => Number.isFinite(Number(box[key])))" in GALLERY
    assert "if (x2 <= x1 || y2 <= y1) return;" in GALLERY


def test_annotation_defers_until_image_load_completes():
    # Handles images that are already loaded (complete) and those that load after
    # the overlay is set up.
    assert "if (img.complete) addAnnotation();" in GALLERY
    assert "else img.addEventListener('load', addAnnotation, { once: true });" in GALLERY


def test_annotation_leaves_photos_without_boxes_unannotated():
    # A photo with no findings simply keeps its image and status caption.
    assert "const findingsForImage = findings.filter(f => f.image_id === image.id);" in GALLERY
