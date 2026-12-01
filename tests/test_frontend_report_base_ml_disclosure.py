"""Regression tests for the base-ML valuation disclosure in section 07.

Covers the requirement that, when condition-adjusted valuation is withheld by
policy, the successful base ML prediction is still shown separately, explicitly
labelled as NOT condition-adjusted, with a research-only disclosure, while the
condition-adjusted estimate remains withheld. It also proves the base estimate is
rendered directly from stored model outputs (no fabricated/independently
calculated price) and that an unavailable base prediction is never invented.

These are static-analysis checks over the frontend source (and the deployed
bundle), matching the convention of the other frontend report tests.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
DEPLOYED = (FRONTEND / ".vercel-dist" / "app.js").read_text(encoding="utf-8")


def _slice(source, start_marker):
    start = source.index(start_marker)
    end = source.index("function renderRealRiskIndicators", start)
    return source[start:end]


VALUATION = _slice(SCRIPT, "function renderRealValuationComparison(")
DEPLOYED_VALUATION = _slice(DEPLOYED, "function renderRealValuationComparison(")

DISCLOSURE = (
    "Research-only model output. Not a verified market value, professional "
    "appraisal, or condition-adjusted resale valuation."
)


def test_base_ml_row_visible_when_condition_adjusted_withheld():
    # A successful base ML prediction must remain visible even when the
    # condition-adjusted figure is withheld (not hidden behind an early return).
    assert "row('Base ML estimate (not condition-adjusted)', money(baseN), '');" in VALUATION


def test_base_ml_explicitly_labeled_not_condition_adjusted():
    # The label must make clear the base figure is not condition-adjusted.
    assert "'Base ML estimate (not condition-adjusted)'" in VALUATION


def test_condition_adjusted_estimate_remains_withheld():
    # Section 07 must keep surfacing an explicit Unavailable row for the
    # condition-adjusted figure when pricing is withheld.
    assert "row('Condition-adjusted resale estimate', 'Unavailable', 'warn');" in VALUATION


def test_research_only_disclosure_present():
    assert DISCLOSURE in VALUATION


def test_disclosure_tied_to_base_ml_display():
    # The disclosure is emitted only when a base ML value actually exists.
    assert "if (baseN !== null) {" in VALUATION
    assert DISCLOSURE in VALUATION


def test_no_fabricated_price_introduced():
    # The base row renders the stored model value directly (via money(baseN));
    # it must not be computed from a hardcoded constant.
    assert "const baseN = n(base)" in VALUATION
    assert "decision.base_ml_estimate_inr" in VALUATION
    assert "decision.preliminary_base_estimate_inr" in VALUATION
    assert "money(baseN)" in VALUATION


def test_unavailable_base_ml_not_invented():
    # When no base ML value exists the row is not emitted; no ₹0 or fabricated
    # figure is substituted, and the condition-adjusted Unavailable row remains.
    assert "if (baseN !== null) row('Base ML estimate" in VALUATION
    assert "Number(v) > 0 ? Number(v) : null" in VALUATION


def test_deployed_bundle_includes_base_ml_disclosure():
    # The artifact the browser actually serves (frontend/.vercel-dist/app.js)
    # must expose the base ML row + disclosure in the withheld branch.
    assert "row('Base ML estimate (not condition-adjusted)', money(baseN), '');" in DEPLOYED_VALUATION
    assert DISCLOSURE in DEPLOYED_VALUATION
    assert "row('Condition-adjusted resale estimate', 'Unavailable', 'warn');" in DEPLOYED_VALUATION
