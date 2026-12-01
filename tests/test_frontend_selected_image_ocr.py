"""Frontend tests for selected-image OCR (M-B.OCR).

The inspection enables multiple photo uploads, but OCR must run only on the
image the user explicitly selects. This pins the frontend rules:

- a per-image selection state exists and is visually marked on the gallery;
- an explicit OCR action targets the single selected image only;
- changing selection switches the image used for the next OCR request;
- no selection disables OCR and shows a selection-required message;
- OCR results are stored keyed by the source image id, so switching images
  never surfaces another image's extracted text;
- the existing upload flow and damage-detection wiring remain intact.

These are static-analysis checks over the frontend source, matching the
convention of the other frontend tests (e.g. test_frontend_report_phase1_fixes).
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
STYLES = (FRONTEND / "styles.css").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


OCR_SECTION = _slice("function renderRealPhotoGallery(workflow) {", "function renderRealValuationComparison")


# ---- A: selection state ----

def test_selected_image_state_exists():
    assert "let selectedImageId = null;" in SCRIPT
    assert "const ocrResultsByImage = {};" in SCRIPT


def test_report_load_resets_selection():
    # Switching reports must not carry a stale selection or stale OCR results.
    assert "selectedImageId = null;" in SCRIPT
    assert "Object.keys(ocrResultsByImage).forEach(key => delete ocrResultsByImage[key]);" in SCRIPT


# ---- B: explicit per-image OCR action ----

def test_gallery_item_selects_image_and_marks_it():
    assert "cell.classList.toggle('selected', image.id === selectedImageId);" in OCR_SECTION
    assert "cell.dataset.imageId = image.id;" in OCR_SECTION
    assert "selectedImageId = image.id;" in OCR_SECTION


def test_explicit_ocr_action_targets_single_image():
    # The action must call the single-image OCR endpoint, never a bulk endpoint.
    assert "const data = await post(`/${encodeURIComponent(assessmentIdValue)}/images/${encodeURIComponent(imageId)}/ocr`" in OCR_SECTION


def test_changing_selection_switches_ocr_input():
    assert "const selectThisImage = () => {" in OCR_SECTION
    assert "updateOcrPanel(assessmentId, image.id, findings);" in OCR_SECTION


def test_no_selection_requires_selection():
    assert "Select a photo above to extract text from it." in OCR_SECTION


# ---- C: results stay bound to the source image ----

def test_ocr_result_stored_keyed_by_image_id():
    assert "ocrResultsByImage[imageId] = { status: 'completed', text: data.text, confidence: data.confidence };" in OCR_SECTION


def test_stale_result_not_shown_for_other_selection():
    # The panel reads only the entry for the active image id; nothing is
    # rendered from a global "latest" buffer.
    assert "const state = ocrResultsByImage[imageId];" in OCR_SECTION


def test_selected_image_visual_state_present_in_css():
    assert ".gallery-item.selected" in STYLES
    assert ".selected-image-ocr" in STYLES


# ---- D: existing upload + damage-detection wiring preserved ----

def test_upload_flow_unchanged():
    # The multi-upload entrypoints must still exist untouched.
    assert "function addPhotos(fileList) {" in SCRIPT
    assert "function updatePhotoPreview() {" in SCRIPT
    assert "accept=\"image/jpeg,image/png,image/webp\" multiple" in (FRONTEND / "index.html").read_text(encoding="utf-8")


def test_damage_gallery_wiring_intact():
    assert "function inspect_assessment_damage" not in SCRIPT  # backend-only
    # The real report keeps rendering the photo gallery alongside the other cards.
    real_premium = _slice("function renderRealPremium(", "function loadSampleReport")
    assert "renderRealPhotoGallery" in real_premium
    for existing in ("renderRealIndicativeEstimate", "renderPricePerspective",
                     "renderRealValuationComparison", "renderRealRiskIndicators",
                     "renderRealBuySummary"):
        assert existing in real_premium
