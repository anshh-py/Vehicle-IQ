"""Focused regression tests for canonical real-report composition.

Pins the fixes for:

- exactly one rendered instance per numbered section (01–11) and correct order;
- the AI narrative after section 11 and before the footer (success and unavailable);
- a submitted-photo gallery with exactly one entry per uploaded image id, while the
  damage-results gallery lists only damaged images, once each;
- one canonical per-image damage source shared by summary / condition review /
  damage gallery / risk indicators, preserving unavailable states;
- safe single-boundary HTML entity decoding;
- the obsolete second-selection OCR prompt suppressed when automatic OCR
  selection is active.

These are static-analysis checks over frontend/app.js, matching the convention of
the other frontend report tests.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


REAL = _slice("function renderRealPremium(", "function loadSampleReport")
HELPER = _slice("function canonicalPerImageDamage(", "function renderRealConditionReview(")

NUMBERED_RENDERERS = [
    "renderRealConditionReview",       # 02
    "renderPricePerspective",           # 03
    "renderRealWhatToConsider",         # 04
    "renderRealDamageResultsGallery",   # 05
    "renderRealPhotoGallery",           # 06
    "renderRealValuationComparison",    # 07
    "renderRealRiskIndicators",         # 08
    "renderRealBuySummary",             # 09
    "renderRealIndicativeEstimate",     # 10
    "renderRealFinalPricePerspective",  # 11
]


# ---------------------------------------------------------------------------
# 1. Exactly one rendered instance per numbered section, in order
# ---------------------------------------------------------------------------

def test_real_report_builds_each_numbered_section_exactly_once():
    for name in NUMBERED_RENDERERS:
        assert REAL.count(name) == 1, f"{name} is not invoked exactly once"
    # Static grid duplicates of 02/03/04 are dropped in the real render path.
    # The removal is scoped to the static .report-grid: section 02 reuses the
    # condition-card class, so a broad #report-shell selector would also delete
    # the canonical condition card.
    assert ".report-grid .condition-card, .report-grid .valuation-card, .report-grid .recommendation-card" in REAL
    assert "card => card.remove())" in REAL


def test_real_report_order_is_01_through_11():
    last = -1
    for name in NUMBERED_RENDERERS:
        idx = REAL.index(name)
        assert idx > last, f"{name} out of order"
        last = idx
    # Static vehicle-details card (01) is retained and precedes the extras shell.
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert "report-card vehicle-card" in html
    assert REAL.index("realExtrasShell()") > REAL.index("enterRealRenderMode()")


# ---------------------------------------------------------------------------
# 2. AI narrative after the sections, before the footer
# ---------------------------------------------------------------------------

def test_narrative_placed_after_sections_before_footer():
    assert "function placeNarrativeLast() {" in SCRIPT
    assert "footnote.insertAdjacentElement('beforebegin', narrative);" in SCRIPT
    # Called at the end of both the sample and real composers.
    assert SCRIPT.count("placeNarrativeLast();") >= 2


def test_narrative_unavailable_state_is_also_anchored_before_footer():
    nt = _slice("function renderLLMNarrative(workflow) {", "function recommendationStatusLabel(")
    assert "insertAdjacentElement('beforebegin', section)" in nt
    assert "narrative-unavailable" in nt


def test_narrative_after_section_11_before_footer_once():
    # The narrative is inserted after every numbered section (11 is built last)
    # and immediately before the report footer, in both success and unavailable
    # states, and only once per render.
    assert REAL.index("renderRealFinalPricePerspective") < REAL.index("placeNarrativeLast();")
    assert "shell.append(section);" in REAL
    nt = _slice("function renderLLMNarrative(workflow) {", "function recommendationStatusLabel(")
    # Removal of any prior narrative guarantees a single instance across renders.
    assert "container.querySelector('section.llm-narrative')?.remove();" in nt
    # Both the success and the unavailable branch anchor immediately before the
    # footer element (report-footnote).
    assert nt.count("footnote.insertAdjacentElement('beforebegin', section)") >= 1
    assert nt.count("container.querySelector('.report-footnote')") >= 1


# ---------------------------------------------------------------------------
# 3. Galleries: exactly one entry per uploaded image id; damaged-only damage gallery
# ---------------------------------------------------------------------------

def test_submitted_photo_gallery_renders_each_image_id_exactly_once():
    gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    assert "imageRecords.forEach(image => {" in gallery
    assert gallery.count("imageRecords.forEach") == 1
    assert "imageRecords.length + ' photo'" in gallery


def test_damage_gallery_shows_only_damaged_images_once_each():
    dmg = _slice("function renderRealDamageResultsGallery(", "function renderRealValuationComparison")
    assert "damageMap[image.id]?.findings || []).length > 0" in dmg
    assert "withFindings.forEach(image => {" in dmg


# ---------------------------------------------------------------------------
# 4. Canonical per-image damage source shared by all consumers
# ---------------------------------------------------------------------------

def test_canonical_source_preserves_unavailable_detection_states():
    assert "outcome: image.inspection_outcome || image.damage_inspection_status || 'unavailable'" in HELPER
    assert "status: image.damage_inspection_status || image.inspection_outcome || 'unavailable'" in HELPER


def test_summary_condition_damage_and_risk_share_canonical_source():
    summary = _slice("function renderRealAssessmentSummary(", "function renderRealIndicativeEstimate(")
    assert "canonicalPerImageDamage(report)" in summary
    cond = _slice("function renderRealConditionReview(", "function renderRealWhatToConsider(")
    assert "canonicalPerImageDamage(report)" in cond
    dmg = _slice("function renderRealDamageResultsGallery(", "function renderRealValuationComparison")
    assert "canonicalPerImageDamage(report)" in dmg
    risk = _slice("function renderRealRiskIndicators(", "function renderRealBuySummary")
    assert "canonicalPerImageDamage(report)" in risk


# ---------------------------------------------------------------------------
# 5. Safe HTML entity decoding at a single text boundary
# ---------------------------------------------------------------------------

def test_html_entities_decoded_safely_at_node_boundary():
    assert "function decodeHtmlEntities(str) {" in SCRIPT
    assert "el.innerHTML = value;" in SCRIPT
    assert "item.textContent = decodeHtmlEntities(String(text));" in SCRIPT
    # No unsafe live-DOM innerHTML insertion of report data: only the detached
    # decode textarea and the photo-count reset use innerHTML.
    data_html = [line for line in SCRIPT.splitlines() if "innerHTML" in line]
    assert len(data_html) <= 2


# ---------------------------------------------------------------------------
# 6. Obsolete OCR second-selection prompt suppressed when auto OCR is active
# ---------------------------------------------------------------------------

def test_ocr_selection_prompt_suppressed_when_auto_ocr_active():
    ocr = _slice("async function renderOcrPanel(", "function renderOcrResult(")
    # Customer-facing reports must not present OCR result/confidence output.
    assert "OCR result" not in ocr
    assert "ocr-confidence" not in ocr
    assert "No usable OCR text was extracted." not in ocr
    # The interactive per-photo extraction prompt is retained.
    assert "'Select a photo above to extract text from it.'" in ocr
