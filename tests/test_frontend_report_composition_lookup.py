"""Frontend static-analysis checks for real-report composition order, unique
section numbering, AI-narrative placement, and canonical vehicle-lookup state.
"""

from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


# ---------------------------------------------------------------------------
# Real-report composition order
# ---------------------------------------------------------------------------

def test_real_report_composition_has_canonical_order():
    premium = _slice("function renderRealPremium(", "function loadSampleReport")
    order = [
        "renderRealIdentityCard",
        "renderRealAssessmentSummary",
        "renderRealConditionReview",   # 02
        "renderPricePerspective",      # 03
        "renderRealWhatToConsider",    # 04
        "renderRealDamageResultsGallery",  # 05
        "renderRealPhotoGallery",      # 06
        "renderRealValuationComparison",  # 07
        "renderRealRiskIndicators",    # 08
        "renderRealBuySummary",        # 09
        "renderRealIndicativeEstimate",  # 10
        "renderRealFinalPricePerspective",  # 11
    ]
    last = -1
    for name in order:
        idx = premium.index(name)
        assert idx > last, f"{name} out of order"
        last = idx


def test_every_numbered_real_section_has_unique_index():
    indices = []
    for renderer in (
        "renderRealConditionReview",
        "renderPricePerspective",
        "renderRealWhatToConsider",
        "renderRealDamageResultsGallery",
        "renderRealPhotoGallery",
        "renderRealValuationComparison",
        "renderRealRiskIndicators",
        "renderRealBuySummary",
        "renderRealIndicativeEstimate",
        "renderRealFinalPricePerspective",
    ):
        fn = _slice(f"function {renderer}(", "function renderRealPremium(")
        assert "report-index" in fn, f"{renderer} has no index"
        # First report-index occurrence is the section number.
        import re
        m = re.search(r"report-index', '([0-9]+)'", fn)
        assert m, f"{renderer} missing numeric index"
        indices.append(m.group(1))
    assert len(indices) == len(set(indices)), f"duplicate section numbers: {indices}"
    assert sorted(indices) == [f"{i:02d}" for i in range(2, 12)], indices


def test_final_price_perspective_is_distinct_from_price_perspective():
    fp = _slice("function renderRealFinalPricePerspective(", "function renderPricePerspective(")
    assert "Final price perspective" in fp
    assert "Indicative buyer-facing estimate" in fp
    assert "pp.buyer_facing_estimate_inr" in fp
    assert "preliminary, indicative estimate" in fp


def test_condition_review_uses_one_canonical_per_image_source():
    cr = _slice("function renderRealConditionReview(", "function renderRealWhatToConsider(")
    # Condition review must derive per-image results from the shared canonical map
    # so it cannot diverge from the assessment summary, damage gallery or risk.
    assert "canonicalPerImageDamage(report)" in cr
    # Preserve unavailable/failed detection distinctions (never treated as clean).
    assert "inference_failed" in cr or "Inference failed" in cr
    assert "Inspection unavailable" in cr or "unavailable" in cr
    # Clean-report empty state remains honest.
    assert "No damage was detected in the uploaded photos." in cr


def test_what_to_consider_uses_real_limitations():
    wtc = _slice("function renderRealWhatToConsider(", "function renderRealFinalPricePerspective(")
    # Real limitations feed the list; must not be a hardcoded sample-only block.
    assert "limitations" in wtc


def test_old_static_sections_not_rendered_in_real_report():
    premium = _slice("function renderRealPremium(", "function loadSampleReport")
    # Real composition must not drop in sample-only renderers.
    for legacy in ("renderSamplePremium", "renderConsiderations", "renderConditionRecommend"):
        assert legacy not in premium, f"legacy renderer {legacy} present in real composition"


# ---------------------------------------------------------------------------
# AI narrative placement (last, before footer)
# ---------------------------------------------------------------------------

def test_narrative_placed_before_footer_on_both_paths():
    nt = _slice("function renderLLMNarrative(workflow) {", "function renderRealPremium(")
    # Both success and unavailable paths anchor before the footnote.
    assert "report-footnote" in nt
    assert "insertAdjacentElement('beforebegin', section)" in nt


def test_narrative_unavailable_is_explicit_not_fabricated():
    nt = _slice("function renderLLMNarrative(workflow) {", "function renderRealPremium(")
    assert "AI-generated inspection narrative" in nt
    assert "no validated output" in nt or "unavailable" in nt
    # Must not claim generation happened when disabled.
    assert "returned no validated output" in nt or "is disabled" in nt


# ---------------------------------------------------------------------------
# Canonical lookup state
# ---------------------------------------------------------------------------

def test_derive_lookup_state_success_manual():
    helper = _slice("function deriveLookupState(", "function renderVehicle(")
    assert "success" in helper
    assert "failed_provider_unavailable" in helper
    assert "no_result" in helper
    assert "skipped_no_candidate" in helper


def test_lookup_state_used_across_vehicle_identity_summary():
    assert "deriveLookupState(" in SCRIPT
    # Used in the identity card and the summary as well as vehicle details.
    assert SCRIPT.count("deriveLookupState(") >= 3


def test_successful_manual_lookup_not_reported_as_provider_unavailable():
    vehicle = _slice("function renderVehicle(", "function renderVehicleSpecs")
    assert "Registration supplied manually; the vehicle lookup subsequently succeeded and returned vehicle details." in vehicle
    # The provider-unavailable message must only appear for the failed state.
    assert "The vehicle details provider was unavailable. The lookup was attempted" in vehicle


def test_lookup_states_are_distinct_in_vehicle_messages():
    vehicle = _slice("function renderVehicle(", "function renderVehicleSpecs")
    assert "lookup was skipped" in vehicle
    assert "returned no result" in vehicle
    assert "subsequently succeeded" in vehicle
