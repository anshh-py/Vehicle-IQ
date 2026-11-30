"""Focused tests for the standalone Vehicle Lookup frontend page.

These verify the new ``#/lookup`` hash route, its direct-navigation server
route, the search form, and the normalized result rendering (vehicle details,
important dates, FASTag, challan) including loading, validation, empty, error,
and partial-result states. They follow the same static-file assertions used by
``test_frontend_dashboard.py``.
"""

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import settings
from app.main import app


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def _script():
    return (FRONTEND / "app.js").read_text(encoding="utf-8")


def _page():
    return (FRONTEND / "index.html").read_text(encoding="utf-8")


def _styles():
    return (FRONTEND / "styles.css").read_text(encoding="utf-8")


def test_lookup_page_is_served_and_supports_direct_navigation_and_refresh():
    with TestClient(app) as client:
        first = client.get("/lookup")
        refreshed = client.get("/lookup")

    assert first.status_code == refreshed.status_code == 200
    assert first.headers["content-type"].startswith("text/html")
    assert 'data-route-page="lookup"' in refreshed.text


def test_frontend_route_resolves_lookup_hash_route():
    script = _script()
    assert "if (path === '/lookup' || path === '/lookup/') return { page: 'lookup' };" in script
    assert "lookup: 'Vehicle Lookup — Vehicle IQ'," in script


def test_lookup_api_base_defaults_to_page_origin_for_local_development():
    script = _script()
    # Local development: no override is set, so the base falls back to the page
    # origin (same behaviour as before, and identical when served by FastAPI).
    assert "const API_BASE = (window.__VEHICLE_IQ_API_BASE__ || window.location.origin).replace(/\\/+$/, '');" in script
    assert "const API = `${API_BASE}/api/v1/assessments`;" in script
    assert "const LOOKUP_API = `${API_BASE}/api/v1/vehicle`;" in script
    assert "LOOKUP_API" in script
    # No specific backend host is hardcoded anywhere.
    assert "onrender.com" not in script
    assert "vehicle-iq-backend" not in script


def test_lookup_api_base_prefers_configured_backend_for_production():
    script = _script()
    # The override variable referenced by the resolver.
    assert "window.__VEHICLE_IQ_API_BASE__" in script
    # Trailing slashes on the configured base are stripped before path joining.
    assert ".replace(/\\/+$/, '')" in script
    # Both API families are built from the single configured base.
    assert "`${API_BASE}/api/v1/assessments`" in script
    assert "`${API_BASE}/api/v1/vehicle`" in script
    # Never fabricate a backend host in code.
    assert "onrender.com" not in script


def test_lookup_error_classification_maps_provider_codes():
    script = _script()
    assert "function lookupProviderError(errorCode, fallback)" in script
    for code, phrase in (
        ("provider_quota_exceeded", "Provider quota exceeded."),
        ("provider_rejected", "Provider rejected the request."),
        ("provider_unavailable", "Provider is currently unavailable."),
        ("not_configured", "Not configured."),
        ("invalid_response", "Provider returned an invalid response."),
        ("provider_error", "Provider error."),
    ):
        assert code in script
        assert phrase in script


def test_lookup_fetch_parses_json_on_ok_and_never_leaks_raw_detail():
    script = _script()
    # The 2xx business-level payload (including failed/partial/unavailable
    # statuses) is parsed as JSON and rendered.
    assert "data = await response.json()" in script
    assert "renderLookupResults(data)" in script
    # Raw backend detail is never surfaced (matches the global sanitization
    # policy enforced by test_frontend_dashboard.py).
    assert "data.detail" not in script
    # Provider-specific results are only shown when the backend confirms them.
    assert "status === 'available'" in script
    assert "'No challans found'" in script
    assert "'Unable to verify'" in script


def test_lookup_form_has_registration_input_search_button_and_message_area():
    page = _page()
    form = page.split('<form id="lookup-form"', maxsplit=1)[1].split("</form>", maxsplit=1)[0]
    assert 'id="lookup-registration"' in form
    assert 'name="registration_number"' in form
    assert 'id="lookup-button" type="submit"' in form
    assert "Search vehicle" in form
    assert 'id="lookup-message"' in page
    assert 'id="lookup-results"' in page
    assert "Vehicle details by registration" in page
    assert 'id="lookup-demo"' in page
    assert "Try demo" in page


def test_lookup_render_helpers_cover_all_three_sections():
    script = _script()
    for fn in (
        "function renderLookupVehicle",
        "function renderLookupFastag",
        "function renderLookupChallan",
        "function renderLookupResults",
        "function renderDemoBanner",
    ):
        assert fn in script
    assert "renderLookupResults(data)" in script
    assert "'Vehicle Details'" in script
    assert "'FASTag Details'" in script
    assert "'Challan Details'" in script
    assert "renderDemoBanner()" in script


def test_lookup_request_covers_loading_validation_error_and_empty_states():
    script = _script()
    submit = script.split("lookupForm.addEventListener('submit'", maxsplit=1)[1]
    assert "if (lookupInProgress) return" in submit
    assert "normalizeRegistration(lookupInput.value)" in submit
    assert "if (!isSupportedRegistration(registrationNumber))" in submit
    assert "Enter a valid Indian registration number, such as RJ14AB1234." in submit
    assert "Looking up vehicle details…" in submit
    assert "await fetchVehicleLookup(registrationNumber)" in submit
    assert "renderLookupResults(data)" in submit
    assert "We could not complete the lookup." in submit
    # Loading state is always cleared in finally, even on error.
    assert "finally {" in submit
    assert "lookupInProgress = false" in submit
    assert "lookupButton.disabled = false" in submit
    assert "No vehicle information was returned." in script


def test_lookup_states_are_distinct_and_never_fabricated():
    script = _script()
    # Unavailable/unconfigured providers show "Unable to verify", never
    # fabricated live data.
    assert "'Unable to verify'" in script
    assert "function lookupSectionStatus(status)" in script
    assert "function lookupStatusMeta(status)" in script
    assert "return ['Verified', '']" in script
    assert "return ['Unavailable', 'muted']" in script
    # Never invent amounts: null/empty is rendered as "Not returned".
    assert "function lookupAmount(raw)" in script
    assert "if (raw === null || raw === undefined || raw === '') return 'Not returned';" in script
    # Demo mode renders a clearly labelled banner and demo-marked values.
    assert "DEMO DATA — NOT LIVE VERIFIED" in script
    assert "'Available (Demo)'" in script
    assert "'No challans found (Demo)'" in script
    assert "LOOKUP_DEMO" in script
    assert "lookupDemoButton" in script


def test_lookup_styles_follow_premium_dark_design():
    styles = _styles()
    for selector in (".lookup-hero", ".lookup-shell", ".lookup-search", ".lookup-grid", ".lookup-statusline", ".lookup-button", ".lookup-demo-button", ".lookup-demo-banner"):
        assert selector in styles
    assert ".lookup-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }" in styles
    assert "@media (max-width: 650px)" in styles


def test_public_lookup_page_stays_open_while_api_authentication_remains(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "api_access_token", SecretStr("portfolio-test-token"))

    with TestClient(app) as client:
        lookup = client.get("/lookup")
        protected_api = client.get("/api/v1/vehicle/RJ45CA1879")

    assert lookup.status_code == 200
    assert 'data-route-page="lookup"' in lookup.text
    # The API endpoint itself is still protected by the API security middleware.
    assert protected_api.status_code == 401
    assert "portfolio-test-token" not in protected_api.text
