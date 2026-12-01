"""Focused regression tests for report-integrity fixes.

Each test pins one of the nine required corrections (valuation consistency,
repair-allowance validity, market comparison, HTML entities, duplicate photos,
registration provenance, insurance expiry, AI narrative failure).

Backend logic is tested directly against the pure functions; frontend rules are
checked via static analysis over the rendered report, matching the convention of
the other frontend report tests.
"""

from decimal import Decimal
from pathlib import Path

from app.pricing.demo_repair import compute_demo_repair_allowance
from app.pricing.price_perspective import build_price_perspective

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
STYLES = (FRONTEND / "styles.css").read_text(encoding="utf-8")


def _finding(damage_type, image_id=1, severity=None, confidence=0.9):
    data = {"damage_type": damage_type, "image_id": image_id, "confidence": confidence}
    if severity is not None:
        data["severity"] = severity
    return data


_DEMO_15000 = {
    "status": "available",
    "representative_inr": "15000",
    "allowance_range_inr": ["15000", "15000"],
}


# ---- 1. Raw model estimate visible while condition-adjusted valuation withheld ----

def test_raw_model_estimate_kept_when_valuation_withheld():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=_DEMO_15000,
        valuation_withheld=True,
    )
    # The raw research-model estimate and the repair allowance remain visible.
    assert pp["model_estimated_price_inr"] == "92879"
    assert pp["demo_repair_allowance"]["status"] == "available"
    # A calculated indicative estimate is still presented, but is explicitly
    # labelled indicative/preliminary and is never an established valuation.
    assert pp["reference_price_inr"] is not None
    assert pp["buyer_facing_estimate_inr"] is not None
    assert pp["valuation_status"] == "indicative"
    assert "indicative only" in pp["final_indicative_range_label"]


# ---- 2. Missing valuation never renders as ₹0 ----

def test_missing_valuation_never_renders_as_zero():
    # When pricing is withheld the frontend must not draw a condition-adjusted
    # bar; the bar helper rejects null / non-positive values.
    assert "value == null || !Number.isFinite(Number(value)) || Number(value) <= 0" in SCRIPT
    assert "bar('Condition-adjusted estimate', estimate, 'accent');" in SCRIPT


# ---- 3. No final indicative range when required inputs/evidence unavailable ----

def test_no_final_range_when_model_missing():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=None,
        demo_repair_allowance=_DEMO_15000,
    )
    assert pp["final_indicative_range_inr"] is None
    assert "missing" in pp["final_indicative_range_label"]


def test_no_final_range_when_repair_allowance_unavailable():
    pp = build_price_perspective(
        seller_asking_price_inr=Decimal("100000"),
        model_estimated_price_inr=Decimal("92879"),
        demo_repair_allowance=compute_demo_repair_allowance(
            [_finding("shattered_glass")]
        ),
    )
    assert pp["demo_repair_allowance"]["status"] == "unavailable"
    assert pp["repair_adjusted_asking_price_inr"] is None
    assert pp["final_indicative_range_inr"] is None


# ---- 4. Repair-allowance rule not applied to unsupported categories/counts ----

def test_single_cosmetic_finding_does_not_get_2_3_band():
    # A single dent is not a "2–3 minor scratches/cosmetic findings" rule.
    result = compute_demo_repair_allowance([_finding("dent")])
    assert result["status"] == "unavailable"
    assert result["allowance_range_inr"] is None


def test_two_or_three_cosmetic_findings_still_get_10k_band():
    result = compute_demo_repair_allowance(
        [_finding("scratch", image_id=1), _finding("dent", image_id=2)]
    )
    assert result["status"] == "available"
    assert result["allowance_range_inr"] == ["10000", "10000"]
    assert result["band"] == "minor_cosmetic"


def test_severe_finding_still_unavailable():
    result = compute_demo_repair_allowance(
        [_finding("dent", severity="severe")]
    )
    assert result["status"] == "unavailable"


# ---- 5. HTML entities render as intended visible text without weakening escaping ----

def test_html_entities_are_decoded_safely_in_node_helper():
    # The node() helper must decode entities via a textarea (no script execution)
    # before assigning textContent, never via innerHTML on the live DOM.
    assert "function decodeHtmlEntities(str) {" in SCRIPT
    assert "el.innerHTML = value;" in SCRIPT
    assert "item.textContent = decodeHtmlEntities(String(text));" in SCRIPT


# ---- 6. Four uploaded photos render exactly four times ----

def test_photo_gallery_renders_each_submitted_photo_once():
    gallery = SCRIPT[SCRIPT.index("function renderRealPhotoGallery("):SCRIPT.index("function renderRealValuationComparison")]
    assert "imageRecords.forEach(image => {" in gallery
    assert "imageRecords.length + ' photo'" in gallery
    # No duplicate loop / second emit of the same record within the gallery.
    assert gallery.count("imageRecords.forEach") == 1


def test_backend_dedupes_identical_image_content():
    # De-duplication happens at the upload layer (idempotent upload): uploading
    # identical image content for the same assessment returns the existing
    # record instead of creating a duplicate row, which previously inflated
    # report photo counts. The report builder must NOT collapse distinct images
    # that merely share content, because that would break independent per-image
    # damage accounting.
    images_py = (Path(__file__).resolve().parents[1] / "app/api/v1/images.py").read_text(encoding="utf-8")
    assert "sha256 == digest" in images_py
    assert "existing_image" in images_py
    assert "return _image_response(existing_image)" in images_py
    reports_py = (Path(__file__).resolve().parents[1] / "app/api/v1/reports.py").read_text(encoding="utf-8")
    # The report-level content dedup was removed so distinct images sharing
    # content are preserved for per-image damage processing.
    assert "_seen_sha" not in reports_py


# ---- 7. Manual registration provenance distinct from OCR provenance ----

def test_manual_registration_provenance_is_explicit():
    # The identity card must distinguish a manually-supplied registration from an
    # OCR-verified one and never claim manual input is OCR-verified.
    card = SCRIPT[SCRIPT.index("function renderRealIdentityCard("):SCRIPT.index("function renderRealPhotoGallery(")]
    assert "Registration supplied manually; vehicle details returned by the vehicle API" in card
    assert "OCR found no readable registration number; the registration was entered manually. It is not OCR-verified." in card


# ---- 8. Past insurance expiry produces an expired status ----

def test_past_insurance_expiry_marks_expired():
    risks = SCRIPT[SCRIPT.index("function renderRealRiskIndicators("):SCRIPT.index("function renderRealBuySummary")]
    assert "expired ? what + ' expired' : what + ' expiry recorded'" in risks
    assert "is in the past" in risks
    assert "level: expired ? 'high' : 'medium'" in risks


# ---- 9. Narrative-generation failure is not represented as success ----

def test_narrative_failure_is_explicit_and_distinct():
    section = SCRIPT[SCRIPT.index("function renderLLMNarrative("):SCRIPT.index("function recommendationStatusLabel(")]
    # Failure path must render an explicit section (not silence) with a distinct
    # tone and never claim a successful generation.
    assert "narrative-unavailable" in section
    assert "section.dataset.tone = 'warn';" in section
    assert "no validated output" in section.lower() or "was unavailable" in section.lower()
