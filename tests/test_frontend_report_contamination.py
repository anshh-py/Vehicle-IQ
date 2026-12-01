"""Regression tests for the sample/real report DOM-contamination fix.

Commit 9db08bb introduced two persistent report containers in the shared
#report-shell:

- #sample-extras (synthetic Swift demo data)
- #real-extras  (actual assessment data)

Neither renderer removed the other container, so viewing the sample report and
then a real assessment left synthetic Swift content visible alongside the real
report (duplicate sections, demo photos, synthetic figures).

These tests are static-analysis checks over the frontend source (matching the
convention of the other frontend tests) that pin the mutual-exclusion mechanism,
the route-sequencing guard, and the photo-source isolation.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


# ---- A / B: mutual exclusion between sample and real rendering ----

def test_real_render_removes_sample_extras_before_rendering():
    real_render = _slice("function renderRealPremium(", "function loadSampleReport")
    # The very first statement of the real renderer must drop the sample shell.
    assert "function renderRealPremium(workflow) {\n    enterRealRenderMode();" in real_render
    assert "function enterRealRenderMode() {\n    removeReportShell('sample-extras');\n  }" in SCRIPT
    # The cleanup runs before any content is appended.
    assert real_render.index("enterRealRenderMode()") < real_render.index("realExtrasShell()")


def test_sample_render_removes_real_extras_and_real_summary_before_rendering():
    sample_render = _slice("function renderSamplePremium(", "function realExtrasShell")
    assert "function renderSamplePremium(workflow) {\n    enterSampleRenderMode();" in sample_render

    helper = _slice("function enterSampleRenderMode()", "function enterRealRenderMode()")
    assert "removeReportShell('real-extras')" in helper
    assert "document.querySelector('.summary-card.real-summary')?.remove()" in helper
    # Cleanup comes first, before the sample shell is created or appended to.
    assert sample_render.index("enterSampleRenderMode()") < sample_render.index("sampleExtrasShell()")


def test_remove_report_shell_helper_drops_the_sibling_container():
    helper = _slice("function removeReportShell(", "function enterSampleRenderMode()")
    assert "function removeReportShell(id) {" in helper
    assert "document.querySelector('#' + id)?.remove()" in helper


# ---- C: repeated rendering must not accumulate duplicate sections ----

def test_each_renderer_clears_its_own_shell_before_repainting():
    # Both renderers replace the children of their own persistent shell, so
    # rendering the same report repeatedly never accumulates sections.
    sample_render = _slice("function renderSamplePremium(", "function realExtrasShell")
    real_render = _slice("function renderRealPremium(", "function loadSampleReport")
    assert "shell.replaceChildren();" in sample_render
    assert "shell.replaceChildren();" in real_render

    # Singleton identity/summary cards are removed before re-insertion too.
    assert "document.querySelector('.identity-card')?.remove();" in sample_render
    assert "document.querySelector('.identity-card')?.remove();" in real_render
    assert "document.querySelector('#report-shell .summary-card.real-summary')?.remove();" in real_render


# ---- D: delayed navigation guard ----

def test_sample_load_is_guarded_by_route_sequence():
    assert "function loadSampleReport(sequence) {" in SCRIPT
    assert "if (sequence !== routeLoadSequence) return;" in SCRIPT
    # The route loader passes the current sequence so a stale sample load cannot
    # paint over a newer navigation.
    assert "loadSampleReport(sequence);" in SCRIPT


def test_real_load_is_already_guarded_by_route_sequence():
    # The async real-report loader re-checks the sequence after each await so a
    # delayed response from an older navigation is discarded.
    persisted = _slice("async function loadPersistedReport(", "async function loadPersistedEvidence")
    assert "if (sequence !== routeLoadSequence) return;" in persisted


# ---- E: photo isolation ----

def test_real_photo_gallery_is_assessment_driven_and_never_uses_demo_assets():
    real_gallery = _slice("function renderRealPhotoGallery(", "function renderRealValuationComparison")
    # Real gallery renders every uploaded photo (it must NOT filter to only
    # damage-associated images), counts all uploads, and resolves image source
    # from the uploaded previews / meta src or the lazy condition-photo loader.
    assert "if (!imageRecords.length) return null;" in real_gallery
    assert "imageRecords.length + ' photo'" in real_gallery
    assert "imageRecords.forEach(image => {" in real_gallery
    assert "previewUrls[photoIndex]" in real_gallery
    assert "img.classList.add('condition-photo')" in real_gallery
    assert "assets/demo" not in real_gallery


def test_demo_photos_are_confined_to_the_sample_report_source():
    # The only assets/demo references in the codebase live in the synthetic
    # sample report data (illustrativeSampleReport) and the sample captions map,
    # both of which are reachable only through the dedicated sample path.
    sample_data = _slice("function illustrativeSampleReport()", "function sampleExtrasShell")
    sample_captions = _slice("const captions = {", "const gallery = node('section', 'report-card gallery-card')")
    assert "assets/demo" in sample_data
    assert "demo-front" in sample_captions

    real_region = _slice("function renderRealPremium(", "function loadSampleReport")
    # The real render path contains the removal call (which is correct) but no
    # illustrative demo image data of its own.
    assert "assets/demo" not in real_region


def test_real_report_path_contains_no_synthetic_swift_figures():
    # The synthetic Swift valuation/negotiation figures live only in the sample
    # data, never in the real render path.
    sample_data = _slice("function illustrativeSampleReport()", "function sampleExtrasShell")
    assert "5.20" in sample_data
    real_region = _slice("function renderRealPremium(", "function loadSampleReport")
    assert "5.20" not in real_region
    assert "34,700" not in real_region
    assert "4.90" not in real_region
