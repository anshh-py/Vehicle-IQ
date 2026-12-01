"""Regression tests for Phase 1 real-assessment report fixes.

Covers the four confirmed report fixes in frontend/app.js:

1. Base ML valuation is always displayed (even when condition-adjusted valuation is
   withheld), never as ₹0, and the withholding reason is surfaced.
2. Every uploaded photo is displayed (not only damage-associated ones) and the
   gallery counts all uploads.
3. Damage bounding boxes are drawn only for findings with valid coordinates, on
   the correct image, scaled to the rendered image's natural dimensions.
4. The displayed model year is not overwritten by a registration-year alias
   (e.g. regyear -> manufacturing_year); registration year is preserved separately.

These are static-analysis checks over the frontend source, matching the
convention of the other frontend tests.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


# ---- 1. Base ML valuation always displayed ----

def test_valuation_comparison_always_shows_base_ml_estimate():
    valuation = _slice("function renderRealValuationComparison(", "function renderRealRiskIndicators")
    # The base ML estimate row must be emitted before/independent of the
    # condition-adjusted branch.
    assert "row('Base ML estimate (not condition-adjusted)', money(baseN), '');" in valuation
    assert "if (baseN !== null) row('Base ML estimate" in valuation


def test_valuation_comparison_never_renders_null_as_zero():
    valuation = _slice("function renderRealValuationComparison(", "function renderRealRiskIndicators")
    # The helper rejects non-finite / non-positive values; null is never shown
    # as ₹0.
    assert "Number(v) > 0 ? Number(v) : null" in valuation
    assert "if (baseN !== null)" in valuation


def test_valuation_comparison_withheld_adjusted_shown_separately():
    valuation = _slice("function renderRealValuationComparison(", "function renderRealRiskIndicators")
    # When condition adjustment is withheld, an explicit Unavailable row and the
    # real withholding reason are rendered instead of a silent early return.
    assert "row('Condition-adjusted resale estimate', 'Unavailable', 'warn');" in valuation
    assert "decision.withholding_message" in valuation


def test_valuation_comparison_keeps_eligible_branch():
    valuation = _slice("function renderRealValuationComparison(", "function renderRealRiskIndicators")
    assert "if (eligible) {" in valuation
    assert "row('Condition-adjusted resale estimate', money(adjustedN), 'accent');" in valuation


# ---- 2. All uploaded photos ----

def test_gallery_renders_all_uploaded_photos():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    # No filtering to damage-image ids; every uploaded photo is rendered.
    assert "imageRecords.forEach(image => {" in gallery
    assert "findingImageIds" not in gallery
    # The count is the uploaded image count.
    assert "imageRecords.length + ' photo'" in gallery


def test_gallery_distinguishes_detection_status():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "'Damage detected'" in gallery
    assert "'No damage detected'" in gallery
    assert "'Detection unavailable'" in gallery


def test_gallery_keeps_original_photo_visible():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "previewUrls[photoIndex]" in gallery
    assert "metaSrc" in gallery


# ---- 3. Bounding boxes ----

def test_gallery_draws_boxes_only_for_valid_coordinates():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "findingsForImage.forEach(finding => {" in gallery
    assert "['x1', 'y1', 'x2', 'y2'].every(key => Number.isFinite(Number(box[key])))" in gallery


def test_gallery_scales_boxes_using_natural_dimensions():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "img.naturalWidth" in gallery
    assert "img.naturalHeight" in gallery
    assert "x1 *= img.naturalWidth; x2 *= img.naturalWidth;" in gallery
    assert "viewBox" in gallery


def test_gallery_associates_findings_with_the_correct_image():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "findings.filter(f => f.image_id === image.id)" in gallery


def test_gallery_annotates_damage_type_and_confidence():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "damage-box" in gallery
    assert "conf * 100" in gallery


def test_gallery_leaves_photos_without_boxes_unannotated():
    # The box-drawing code is conditional on a valid bounding box; a photo with
    # no findings or no box simply keeps its image and status label.
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "if (x2 <= x1 || y2 <= y1) return;" in gallery


# ---- 4. Model year not overwritten by registration-year alias ----

def test_identity_card_prefers_trusted_model_year():
    card = _slice("function renderRealIdentityCard(", "function renderRealPhotoGallery")
    assert "const modelYear = em(submitted.model_year)" in card
    assert "em(details.manufacturing_year)" in card


def test_identity_card_never_uses_registration_year_alias_as_model_year():
    card = _slice("function renderRealIdentityCard(", "function renderRealPhotoGallery")
    # Provider-reported manufacturing_year is used only when it differs from the
    # registration year; a registration-year alias is never treated as proof of
    # the model year.
    assert "String(em(details.manufacturing_year)) !== registrationYear" in card
    assert "registrationYear" in card


def test_identity_card_preserves_registration_year_separately():
    card = _slice("function renderRealIdentityCard(", "function renderRealPhotoGallery")
    assert "const registrationYear = em(submitted.registration_year)" in card
    assert "addFact('Registration year', registrationYear, provenance.registration_year);" in card


def test_identity_card_labels_model_year_explicitly():
    card = _slice("function renderRealIdentityCard(", "function renderRealPhotoGallery")
    assert "addFact('Model year', modelYear" in card
