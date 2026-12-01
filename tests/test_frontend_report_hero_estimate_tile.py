"""Frontend static-analysis guard for the report price-hero.

Regression: the report-rendering hero used `estimateTile` (a `node('section',
'report-price-hero')`) that was accidentally removed, causing a live
`ReferenceError: estimateTile is not defined` when rendering the report. A
`node --check` / browser run surfaces it only at runtime; these assertions pin
the declaration to the rendering path so the mistake is caught statically.
"""

from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


def test_estimate_tile_is_declared_before_first_use():
    # The hero is built in renderMarket (after the canonical estimate section).
    hero = _slice("function renderMarket(workflow) {", "function renderRealPremium")
    assert "const estimateTile = node('section', 'report-price-hero')" in hero


def test_estimate_tile_has_aria_label():
    hero = _slice("function renderMarket(workflow) {", "function renderRealPremium")
    assert "estimateTile.setAttribute('aria-label', 'Estimated resale price')" in hero


def test_estimate_tile_is_appended_to_overview():
    hero = _slice("function renderMarket(workflow) {", "function renderRealPremium")
    # The declaration must come before it is appended to the overview.
    decl = hero.index("const estimateTile = node('section', 'report-price-hero')")
    append = hero.index("overview.append(estimateTile)")
    assert decl < append


def test_estimate_tile_canonical_estimate_variable_exists():
    # The hero must derive the same canonical buyer-facing estimate used by the
    # other buyer-facing sections (Price Perspective / Valuation Comparison).
    hero = _slice("function renderMarket(workflow) {", "function renderRealPremium")
    assert "buyer_facing_estimate_inr" in hero
    assert "heroEstimate" in hero


def test_no_render_price_reference_to_undefined_estimate_tile_outside_market():
    # estimateTile must only be referenced inside renderMarket (its declaring
    # function), never in sibling renderers.
    other = SCRIPT.replace(_slice("function renderMarket(workflow) {", "function renderRealPremium"), "")
    assert "estimateTile" not in other
