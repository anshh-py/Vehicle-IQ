from datetime import date

import httpx
import pytest

from app.vehicle_lookup.provider import (
    FallbackRegistrationProvider,
    GBSystemsHTTPProvider,
    VehicleDetailsHTTPProvider,
    VehicleLookupAuthenticationError,
    VehicleLookupInvalidResponse,
    VehicleLookupRejected,
    VehicleLookupUnavailable,
    get_vehicle_registration_provider,
)
from app.core.config import settings


def provider_for(handler):
    return GBSystemsHTTPProvider(
        "https://admin.gbssystems.com/api/vehicle.php",
        timeout_seconds=2,
        transport=httpx.MockTransport(handler),
    )


GB_SUCCESS = {
    "status": "success",
    "data": {
        "reg_no": "RJ29CA2093",
        "maker": "Maruti Suzuki",
        "maker_modal": "Swift VXi",
        "fuel_type": "Petrol",
        "regn_dt": "12-04-2021",
        "vh_class": "LMV",
        "body_type": "Hatchback",
        "rto": "Jaipur",
        "rto_code": "RJ",
        "cubic_cap": "1197",
        "number_of_seat": 5,
        "no_of_cyl": 4,
        "unld_wt": "900",
        "vehicle_age": "4",
        "insurance_company": "ICICI Lombard",
        "insurance_upto": "2026-06-30",
        "insurance_expiry_in": "active",
        "fitness_upto": "2030-05-11",
        "tax_upto": "2025-04-01",
        "puc_upto": "2025-10-15",
        "puc_expiry_in": "valid",
    },
}


def test_provider_maps_full_gb_systems_response_and_uses_rc_param():
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/vehicle.php"
        assert request.url.params["rc"] == "RJ29CA2093"
        return httpx.Response(200, json=GB_SUCCESS)

    details = provider_for(handler).lookup("RJ29CA2093")

    assert details.registration_number == "RJ29CA2093"
    assert details.make == "Maruti Suzuki"
    assert details.model == "Swift VXi"
    assert details.fuel_type == "Petrol"
    assert details.registration_date == date(2021, 4, 12)
    assert details.vehicle_class == "LMV"
    assert details.body_type == "Hatchback"
    assert details.rto == "Jaipur"
    assert details.registration_state_code == "RJ"
    assert details.engine_cc == 1197
    assert details.seats == 5
    assert details.cylinder_count == 4
    assert details.unladen_weight == 900
    assert details.provider_reported_age == 4
    assert details.insurance_provider == "ICICI Lombard"
    assert details.insurance_expiry == date(2026, 6, 30)
    assert details.insurance_expiry_status == "active"
    assert details.fitness_expiry == date(2030, 5, 11)
    assert details.tax_expiry == date(2025, 4, 1)
    assert details.puc_expiry == date(2025, 10, 15)
    assert details.puc_expiry_status == "valid"


def test_provider_accepts_flat_top_level_gb_response():
    flat = {k: v for k, v in GB_SUCCESS["data"].items()}
    flat["status"] = "success"
    details = provider_for(lambda _r: httpx.Response(200, json=flat)).lookup("MH12AB3456")
    assert details.make == "Maruti Suzuki"
    assert details.engine_cc == 1197
    assert details.seats == 5


def test_provider_registration_not_found_is_rejected():
    payloads = [
        {"status": "not_found", "data": None},
        {"status": "failed", "data": {"maker": "Some Make"}},
        {"success": False},
    ]
    for payload in payloads:
        with pytest.raises(VehicleLookupRejected):
            provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("TN10AB1234")


def test_provider_api_returns_status_false_is_rejected():
    payload = {"status": False, "data": {"maker": "Maruti"}}
    with pytest.raises(VehicleLookupRejected):
        provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("TN10AB1234")


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(200, json=[]), VehicleLookupInvalidResponse),
        (httpx.Response(200, content=b"not-json"), VehicleLookupInvalidResponse),
        (httpx.Response(401), VehicleLookupAuthenticationError),
        (httpx.Response(403), VehicleLookupAuthenticationError),
        (httpx.Response(429), VehicleLookupUnavailable),
        (httpx.Response(503), VehicleLookupUnavailable),
        (httpx.Response(404), VehicleLookupRejected),
    ],
)
def test_provider_handles_http_errors(response, error):
    with pytest.raises(error):
        provider_for(lambda _r: response).lookup("RJ29CA2093")


def test_provider_timeout_is_unavailable_without_leaking_details():
    def timeout(_request):
        raise httpx.ReadTimeout("private request data")

    with pytest.raises(VehicleLookupUnavailable) as error:
        provider_for(timeout).lookup("RJ29CA2093")
    assert "private" not in str(error.value)


def test_provider_body_level_status_500_is_unavailable():
    payload = {"status": 500, "data": {"maker": "Maruti"}}
    with pytest.raises(VehicleLookupUnavailable):
        provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("TN10AB1234")


def test_provider_na_empty_and_null_are_treated_as_missing():
    payload = {
        "status": "success",
        "data": {
            "reg_no": "KA01AB1234",
            "maker": "NA",
            "maker_modal": "",
            "fuel_type": None,
            "cubic_cap": "NA",
            "number_of_seat": "N/A",
            "regn_dt": "NA",
        },
    }
    details = provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("KA01AB1234")
    assert details.make is None
    assert details.model is None
    assert details.fuel_type is None
    assert details.engine_cc is None
    assert details.seats is None
    assert details.registration_date is None


def test_provider_date_parsing():
    cases = [
        ("12/05/2021", date(2021, 5, 12)),
        ("12-05-2021", date(2021, 5, 12)),
        ("5/6/2020", date(2020, 6, 5)),
        ("not-a-date", None),
        ("", None),
        (None, None),
    ]
    for raw, expected in cases:
        payload = {"status": "success", "data": {"regn_dt": raw, "maker": "Make"}}
        details = provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("TN10AB1234")
        assert details.registration_date == expected, f"failed for raw={raw!r}"


def test_provider_missing_optional_fields_remain_null():
    payload = {"status": "success", "data": {"reg_no": "DL01AB1234", "maker": "Tata"}}
    details = provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("DL01AB1234")
    assert details.make == "Tata"
    assert details.model is None
    assert details.engine_cc is None
    assert details.seats is None
    assert details.tax_expiry is None
    assert details.insurance_provider is None


def test_provider_rejects_invalid_registration_without_http_request():
    called = []
    provider = provider_for(lambda _r: called.append(True) or httpx.Response(200, json={"maker": "Tata"}))
    with pytest.raises(VehicleLookupRejected):
        provider.lookup("not-a-registration")
    assert called == []


def test_provider_never_leaks_sensitive_fields():
    payload = {
        "status": "success",
        "data": {
            **GB_SUCCESS["data"],
            "owner_name": "Private Person",
            "father_name": "Private Father",
            "address": "Private Address",
            "chassis_no": "PRIVATE-CHASSIS",
            "engine_no": "PRIVATE-ENGINE",
        },
    }
    details = provider_for(lambda _r: httpx.Response(200, json=payload)).lookup("RJ29CA2093")
    serialized = details.model_dump(mode="json")
    for sensitive in ("owner_name", "father_name", "address", "chassis_no", "engine_no", "policy_number"):
        assert sensitive not in serialized, f"{sensitive} leaked into normalized details"


def test_provider_does_not_invent_ml_inputs():
    # The provider must never fabricate user-supplied or non-provider ML inputs.
    details = provider_for(lambda _r: httpx.Response(200, json=GB_SUCCESS)).lookup("RJ29CA2093")
    assert details.transmission is None
    assert details.owner_count is None
    assert details.mileage_kmpl is None
    assert details.max_power_bhp is None
    # ML-required fields that ARE provider-supplied are present.
    assert details.make is not None
    assert details.model is not None
    assert details.fuel_type is not None
    assert details.engine_cc is not None
    assert details.seats is not None


def test_provider_factory_is_disabled_by_default_and_configurable(monkeypatch):
    monkeypatch.setattr(settings, "vehicle_lookup_enabled", False)
    assert get_vehicle_registration_provider() is None

    monkeypatch.setattr(settings, "vehicle_lookup_enabled", True)
    monkeypatch.setattr(settings, "vehicle_lookup_base_url", "https://vehiclex.profilework239.workers.dev/")
    monkeypatch.setattr(settings, "vehicle_lookup_timeout_seconds", 3.0)
    monkeypatch.setattr(settings, "vehicle_lookup_fallback_base_url", "https://admin.gbssystems.com/api/vehicle.php")
    monkeypatch.setattr(settings, "vehicle_lookup_fallback_timeout_seconds", 4.0)
    monkeypatch.setattr(settings, "vehicle_lookup_fallback_enabled", True)
    provider = get_vehicle_registration_provider()
    assert isinstance(provider, FallbackRegistrationProvider)
    assert isinstance(provider.primary, VehicleDetailsHTTPProvider)
    assert isinstance(provider.fallback, GBSystemsHTTPProvider)
    assert provider.primary.base_url == "https://vehiclex.profilework239.workers.dev/"
    assert provider.primary.timeout_seconds == 3.0
    assert provider.fallback.base_url == "https://admin.gbssystems.com/api/vehicle.php"
    assert provider.fallback.timeout_seconds == 4.0

    # When the fallback is disabled, the factory returns bare VehicleX.
    monkeypatch.setattr(settings, "vehicle_lookup_fallback_enabled", False)
    provider = get_vehicle_registration_provider()
    assert isinstance(provider, VehicleDetailsHTTPProvider)
    assert not isinstance(provider, FallbackRegistrationProvider)
