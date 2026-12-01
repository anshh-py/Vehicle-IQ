"""Frontend static-analysis checks for the new price perspective and the
consolidated demo repair allowance section.
"""

from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
STYLES = (FRONTEND / "styles.css").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


def test_price_perspective_renderer_exists():
    assert "function renderPricePerspective(workflow) {" in SCRIPT


def test_price_perspective_is_wired_into_real_report_cards():
    real_premium = _slice("function renderRealPremium(", "function loadSampleReport")
    assert "renderPricePerspective" in real_premium
    for existing in ("renderRealIndicativeEstimate", "renderRealPhotoGallery",
                     "renderRealValuationComparison", "renderRealRiskIndicators",
                     "renderRealBuySummary"):
        assert existing in real_premium


def test_price_perspective_shows_model_asking_allowance_adjusted_range():
    block = _slice("function renderPricePerspective(workflow) {", "function renderRealPremium(")
    assert "Seller's asking price" in block
    assert "Model-estimated vehicle price" in block
    assert "Indicative repair allowance" in block
    assert "Repair-adjusted asking price" in block
    assert "FINAL INDICATIVE RANGE" in block


def test_price_perspective_renders_final_range_label_as_disclaimer():
    # The backend supplies the buyer-facing disclaimer text; the frontend must
    # render final_indicative_range_label inside the price-disclaimer element.
    block = _slice("function renderPricePerspective(workflow) {", "function renderRealPremium(")
    assert "pp.final_indicative_range_label" in block
    assert "node('p', 'price-disclaimer', pp.final_indicative_range_label)" in block


def test_demo_repair_allowance_renderer_exists():
    assert "function renderDemoRepairAllowance(workflow) {" in SCRIPT


def test_demo_section_consolidates_unavailable_cards():
    # The indicative estimator renderer branches to a single demo card when all
    # evidence-backed estimates are unavailable.
    branch = _slice(
        "function renderRealIndicativeEstimate(workflow) {",
        "function renderDemoRepairAllowance",
    )
    assert "estimates.every(e => e?.estimate_status === 'unavailable')" in branch
    assert "renderDemoRepairAllowance(workflow)" in branch


def test_demo_section_shows_band_and_warning():
    block = _slice("function renderDemoRepairAllowance(workflow) {", "function renderPricePerspective(")
    assert "Indicative demo repair allowance" in block
    assert "Rule-based demo estimate" in block
    assert "not a workshop quote" in block
    assert "professional inspection required" in block.lower()


def test_demo_section_never_labelled_verified_quote():
    block = _slice("function renderDemoRepairAllowance(workflow) {", "function renderPricePerspective(")
    assert "verified repair quote" in block.lower() or "not a ₹0 result" in block


def test_css_has_new_card_layout():
    assert ".price-perspective-card" in STYLES
    assert ".demo-estimate-card" in STYLES
