"""Frontend regression tests for the manual-registration fallback.

The fallback must prompt the user for a manual registration number whenever OCR
does not yield a usable, confirmed candidate (empty, invalid, or inconclusive
text), and must still allow the user to skip and continue through the
documented unverified path. These are static-analysis checks over the frontend
source, matching the convention of the other frontend tests.
"""

from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
SCRIPT = (FRONTEND / "app.js").read_text(encoding="utf-8")
PAGE = (FRONTEND / "index.html").read_text(encoding="utf-8")


def _slice(start_marker, end_marker):
    start = SCRIPT.index(start_marker)
    end = SCRIPT.index(end_marker, start)
    return SCRIPT[start:end]


RESUME = _slice("async function resumeInspection", "async function loadRoute")


def test_modal_appears_when_ocr_has_no_usable_candidate():
    # The resume path must prompt for manual entry whenever OCR produced no
    # usable registration candidate (empty/invalid/inconclusive), not only when
    # a candidate exists.
    assert "function workflowLacksUsableRegistration(workflow)" in SCRIPT
    assert "workflowLacksUsableRegistration(workflow)" in RESUME
    assert "showRegistrationDialog(registrationPrefill);" in RESUME


def test_modal_still_appears_for_candidate_confirmation():
    # Candidate / needs_review hypotheses still require explicit confirmation
    # before any lookup, so the existing trigger must remain intact.
    assert "workflowHasOcrCandidate(workflow)" in RESUME
    assert "registration.status === 'candidate' || registration.status === 'needs_review'" in SCRIPT


def test_manual_and_ocr_triggers_are_gated_on_not_already_saved():
    # Neither prompt should appear once a registration has already been saved.
    assert "!manualRegistrationAlreadySaved && workflowHasOcrCandidate(workflow)" in RESUME
    assert "!manualRegistrationAlreadySaved && workflowLacksUsableRegistration(workflow)" in RESUME


def test_skip_path_continues_to_report():
    # The modal offers a documented unverified path: skip closes the dialog and
    # proceeds to the report instead of forcing a registration.
    assert 'id="registration-skip"' in PAGE
    assert "registrationDialog.close();" in SCRIPT
    assert "navigate(`/report/${encodeURIComponent(id)}`);" in SCRIPT
