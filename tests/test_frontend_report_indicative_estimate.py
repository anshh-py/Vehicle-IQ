"""Frontend tests for the Indicative Repair Estimate report card (M-B.18).

The report API exposes the additive ``report_data.indicative_repair_estimate``
field (a list of serialized ``IndicativeRepairEstimate`` dicts). This suite pins
the frontend presentation rules:

- a dedicated report card separate from resale valuation / damage severity;
- the three estimator states (available / partial / unavailable);
- accurate INR low/high range display;
- evidence-backed vs provisional-labour/tax distinction;
- unavailable is never rendered as ₹0; missing categories are never zero;
- inspection (professional-review) warnings are surfaced;
- the estimate is never labelled a quotation / confirmed workshop price, and
  confidence is never presented as validated market accuracy.

These are static-analysis checks over the frontend source, matching the
convention of the other frontend tests (e.g. test_frontend_report_contamination).
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
STYLES = (FRONTEND / "styles.css").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


ESTIMATE_SECTION = _slice("const ESTIMATE_REASON_CODES", "function renderRealConditionReview(")


# ---- A: section presence and separation ----

def test_indicative_estimate_renderer_exists_in_real_report_path():
    assert "function renderRealIndicativeEstimate(workflow) {" in SCRIPT


def test_indicative_estimate_is_wired_into_real_report_cards():
    # The real report extras shell must render the estimate card alongside the
    # existing premium cards; it must be added, not replace any of them.
    real_premium = _slice("function renderRealPremium(", "function loadSampleReport")
    assert "renderRealIndicativeEstimate" in real_premium
    for existing in ("renderRealPhotoGallery", "renderRealValuationComparison",
                     "renderRealRiskIndicators", "renderRealBuySummary"):
        assert existing in real_premium


def test_estimator_section_is_separate_from_valuation_and_damage():
    # The estimate card must live in its own <section class="estimate-card"> and
    # must never be merged into the resale valuation (compare-card), damage
    # severity, or condition sections.
    assert "node('section', 'report-card estimate-card')" in ESTIMATE_SECTION
    assert "report-price-hero" not in ESTIMATE_SECTION
    assert "compare-card" not in ESTIMATE_SECTION
    assert "condition-image-card" not in ESTIMATE_SECTION


# ---- B: three-state handling ----

def test_unavailable_state_explains_why_and_never_zero():
    assert "if (status === 'unavailable') {" in ESTIMATE_SECTION
    # Explicit guard: unavailable is not rendered as ₹0.
    assert "No cost figure is estimated for this finding. This is not a ₹0 result." in ESTIMATE_SECTION
    # No money()/range rendering path runs for the unavailable branch.
    unavailable_branch = _slice("if (status === 'unavailable') {", "const totalRange =")
    assert "estimateRangeLabel" not in unavailable_branch
    assert "money(" not in unavailable_branch


def test_partial_and_complete_states_are_distinguished():
    block = _slice("const [statusLabel, statusTone] = estimateStatusLabel(status);", "function renderRealIndicativeEstimate(")
    # Complete vs partial are distinguished via the total-complete flag.
    assert "estimate-total' + (estimate?.total_complete ? ' complete' : ' partial')" in block


def test_status_badge_maps_available_partial_unavailable():
    status_fn = _slice("function estimateStatusLabel(status) {", "function renderIndicativeEstimateItem(")
    assert "if (status === 'available') return ['Complete range', ''];" in status_fn
    assert "if (status === 'partial') return ['Partial range', 'warn'];" in status_fn
    assert "return ['Unavailable', 'muted'];" in status_fn


# ---- C: accurate INR range display ----

def test_new_display_preserves_low_high():
    assert "function estimateRange(raw) {" in SCRIPT
    assert "return [low, high];" in SCRIPT


# ---- D: evidence-backed vs provisional ----

def test_provisional_assumptions_are_visibly_distinguished():
    # Assumptions are rendered as a list; provisional ones get a dedicated class.
    assert "list.append(node('li', /Provisional/.test(text) ? 'estimate-provisional' : '', text))" in ESTIMATE_SECTION
    assert ".estimate-provisional" in STYLES


def test_evidence_backed_parts_row_is_distinguished():
    # Parts sourced from eligible evidence get an 'evidence' tone class.
    assert "['Parts', estimate?.parts_cost_range, 'evidence']" in ESTIMATE_SECTION
    assert ".estimate-row-value.evidence" in STYLES


# ---- E: missing categories never shown as zero ----

def test_missing_cost_categories_are_not_zero():
    # A category with no range renders 'Not estimated', never ₹0.
    assert "node('span', 'estimate-row-missing', 'Not estimated')" in ESTIMATE_SECTION
    assert "estimateRowLabel" not in _slice("['Parts', estimate?.parts_cost_range, 'evidence']", "breakdown.append(row);")


# ---- F: inspection warnings ----

def test_professional_inspection_warnings_are_surfaced():
    assert "requires_professional_inspection" in ESTIMATE_SECTION
    assert "Professional inspection is required for this severe or structural damage." in ESTIMATE_SECTION
    assert ".inspection-warn" in STYLES


# ---- G: never quoted as workshop price / validated accuracy ----

def test_estimate_is_never_labeled_quotation_or_verified_accuracy():
    assert "not a workshop quote" in SCRIPT
    assert "not a quotation, a confirmed workshop price" in SCRIPT
    assert "not validated market accuracy" in SCRIPT


# ---- H: graceful / of missing or malformed response ----

def test_missing_or_non_array_field_returns_null():
    # If the additive field is absent or not an array, the renderer returns null
    # (the card is simply not drawn) rather than crashing the report.
    assert "if (!Array.isArray(estimates) || !estimates.length) return null;" in ESTIMATE_SECTION


def test_malformed_estimate_entries_are_skipped():
    assert "if (!estimate || typeof estimate !== 'object') return;" in ESTIMATE_SECTION


# ---- I: existing report rendering regression ----

def test_existing_report_render_calls_are_preserved():
    # renderMarket still composes all original sections (vehicle, specs,
    # condition, price, recommendation, narrative) — unchanged.
    market = _slice("function renderMarket(workflow) {", "function workflowFromReport(")
    for call in ("renderVehicle(workflow, submittedRegistration)",
                 "renderVehicleSpecs(workflow)",
                 "renderCondition(workflow)",
                 "renderPrice(workflow)",
                 "renderRecommendation(workflow)",
                 "renderLLMNarrative(workflow)"):
        assert call in market


def test_css_has_estimate_card_layout():
    assert ".estimate-card" in STYLES
    assert ".estimate-breakdown" in STYLES
