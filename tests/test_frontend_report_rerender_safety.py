"""Focused regression tests for re-render safety of the real report composer.

These pin the fixes for two re-render defects:

- The pricing editor and the market region are placed in *persistent* containers
  (`#report-pricing-editor`, `#report-market-region`) that live outside both the
  static grid cards that the real composer removes and the `#real-extras` shell
  that `renderRealPremium` wipes with `shell.replaceChildren()`. This guarantees
  the editor/market survive a second render instead of being lost.
- `renderMarket` no longer relies on a `.valuation-card` (which the real path
  removes) so it works identically on the first and subsequent renders, and the
  legacy static section fillers (`renderCondition`, `renderPrice`,
  `renderRecommendation`) guard against their targets being absent.

The repo's pytest suite is static-analysis over `frontend/app.js` (matching the
other frontend report tests), so these assertions encode the invariants that make
double-rendering safe rather than executing a live DOM.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


REAL = _slice("function renderRealPremium(", "function loadSampleReport")
MARKET = _slice("function renderMarket(workflow) {", "function workflowFromReport(")
COND = _slice("function renderCondition(workflow) {", "function renderPrice(")
PRICE = _slice("function renderPrice(workflow) {", "function renderLLMNarrative(")
REC = _slice("function renderRecommendation(workflow) {", "function renderMarket(")
NT = _slice("function renderLLMNarrative(workflow) {", "function recommendationStatusLabel(")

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


def test_pricing_editor_lives_in_persistent_container_not_wiped_shell():
    # The pricing editor must be relocated to a persistent container, never
    # appended to the extras shell that replaceChildren() wipes on re-render.
    assert "persistentChild('report-pricing-editor').append(pricingPrompt)" in REAL
    assert "shell.append(pricingPrompt)" not in REAL


def test_market_region_lives_in_persistent_container():
    # renderMarket writes the market comparison into a persistent container, not
    # into .valuation-card (which the real composer removes).
    assert "persistentChild('report-market-region')" in MARKET
    assert "document.querySelector('.valuation-card')" not in MARKET
    # renderRealPremium must not try to scavenge the market block from a
    # .valuation-card inside the extras shell (it never exists there).
    assert ".valuation-card .market-unavailable" not in REAL


def test_persistent_child_is_idempotent():
    # The helper must reuse an existing element (by id) so repeated renders do
    # not create duplicate pricing/market containers.
    helper = _slice("function persistentChild(id) {", "function renderRealPremium(")
    assert "document.getElementById(id)" in helper
    assert "if (el) return el;" in helper


def test_static_fillers_guard_against_removed_targets():
    # After the first real render the static 02/03/04 cards are gone; the legacy
    # fillers must no-op instead of crashing on a null container.
    assert "if (!content) return;" in COND
    assert "if (!content || !prompt) return;" in PRICE
    assert "if (!content) return;" in REC


def test_second_render_cannot_duplicate_numbered_sections():
    # Each canonical section renderer is invoked exactly once per render, and the
    # extras shell is fully cleared (replaceChildren) before being rebuilt, so a
    # second render cannot accumulate duplicates.
    for name in NUMBERED_RENDERERS:
        assert REAL.count(name) == 1, f"{name} invoked a than once"
    assert "shell.replaceChildren();" in REAL


def test_second_render_cannot_duplicate_narrative():
    # renderLLMNarrative removes any existing narrative before inserting, and the
    # real composer re-anchors the narrative after the sections on every render.
    assert "container.querySelector('section.llm-narrative')?.remove();" in NT
    assert "placeNarrativeLast();" in REAL


def test_second_render_removes_static_duplicates_idempotently():
    # Removing the static 02/03/04 cards is a query+remove over the grid; running
    # it again is a no-op (nothing left to remove), so it is safe to repeat.
    assert "document.querySelectorAll('.report-grid .condition-card, .report-grid .valuation-card, .report-grid .recommendation-card').forEach(card => card.remove());" in REAL
