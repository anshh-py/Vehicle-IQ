"""Fallback orchestration tests for the VehicleX (primary) + GB Systems (fallback)
registration lookup providers.

These verify the provider/service-layer contract:

- a valid primary (VehicleX) result is used directly and GB Systems is never called,
- every listed primary failure path (HTTP 404, quota exhaustion, ``Data.status: false``,
  timeout, malformed/empty response) triggers exactly one fallback attempt,
- a successful fallback normalizes into the shared ``VehicleRegistrationDetails`` schema
  and carries GB Systems provenance,
- when both providers fail an honest unavailable result is produced with per-provider
  reasons (no sensitive payload data),
- the ML-facing feature schema is unchanged and sensitive owner/chassis/engine fields never
  leak into logs.
"""

from datetime import date

import httpx
import pytest

from app.vehicle_lookup.provider import (
    FallbackRegistrationProvider,
    GBSystemsHTTPProvider,
    VehicleDetailsHTTPProvider,
    VehicleLookupUnavailable,
    VehicleRegistrationDetails,
)


def vehiclex(handler):
    return VehicleDetailsHTTPProvider(
        "https://vehiclex.profilework239.workers.dev/",
        timeout_seconds=2,
        transport=httpx.MockTransport(handler),
    )


def gbsystems(handler):
    return GBSystemsHTTPProvider(
        "https://admin.gbssystems.com/api/vehicle.php",
        timeout_seconds=2,
        transport=httpx.MockTransport(handler),
    )


def counting(handler, calls):
    def wrapped(request):
        calls.append(request)
        return handler(request)

    return wrapped


VEHICLEX_SUCCESS = {
    "status": 100,
    "data": {
        "serviceResponse": {
            "results": [
                {
                    "vehicle": {
                        "make": "Maruti Suzuki",
                        "model": "Swift",
                        "fuel": "Petrol",
                        "registrationDate": "12-05-2021",
                        "manufacturingYear": "2021",
                    }
                }
            ]
        }
    },
}

GB_MIN_SUCCESS = {
    "status": "success",
    "data": {
        "reg_no": "RJ45CA1879",
        "maker": "Maruti Suzuki",
        "maker_modal": "Swift",
        "fuel_type": "Petrol",
    },
}

QUOTA_EXHAUSTED = {
    "status": 200,
    "msg": "Found",
    "Data": {"status": False, "message": "Record not found", "dec": "Daily Overall Limit Reached"},
}

DATA_STATUS_FALSE = {"status": 200, "data": {"status": False, "make": "Maruti"}}


class TestFallbackOrchestration:
    def test_primary_success_skips_fallback(self):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(200, json=VEHICLEX_SUCCESS)),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert isinstance(details, VehicleRegistrationDetails)
        assert details.make == "Maruti Suzuki"
        assert details.model == "Swift"
        assert details.registration_date == date(2021, 5, 12)
        assert orch.provider_name == "vehiclex_candidate"
        assert gb_calls == []

    def test_primary_http_404_falls_back_to_gb(self):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert details.make == "Maruti Suzuki"
        assert orch.provider_name == "gb_systems"
        assert len(gb_calls) == 1
        assert gb_calls[0].url.params["rc"] == "RJ45CA1879"

    def test_primary_quota_exhaustion_falls_back_to_gb(self):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(200, json=QUOTA_EXHAUSTED)),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert orch.provider_name == "gb_systems"
        assert len(gb_calls) == 1
        assert details.make == "Maruti Suzuki"

    def test_primary_data_status_false_falls_back_to_gb(self):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(200, json=DATA_STATUS_FALSE)),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert orch.provider_name == "gb_systems"
        assert len(gb_calls) == 1
        assert details.make == "Maruti Suzuki"

    def test_primary_timeout_falls_back_to_gb(self):
        def timeout(request):
            raise httpx.ReadTimeout("private request data")

        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(timeout),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert orch.provider_name == "gb_systems"
        assert len(gb_calls) == 1
        assert details.make == "Maruti Suzuki"

    @pytest.mark.parametrize(
        "primary_response",
        [
            httpx.Response(200, content=b"not-json"),
            httpx.Response(200, json=[]),
            httpx.Response(200, json={}),
        ],
    )
    def test_primary_malformed_or_empty_falls_back_to_gb(self, primary_response):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: primary_response),
            gbsystems(counting(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS), gb_calls)),
        )

        details = orch.lookup("RJ45CA1879")

        assert orch.provider_name == "gb_systems"
        assert len(gb_calls) == 1
        assert details.make == "Maruti Suzuki"

    def test_fallback_success_normalizes_with_gb_provenance(self):
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS)),
        )

        details = orch.lookup("RJ45CA1879")

        assert orch.provider_name == "gb_systems"
        assert details.registration_number == "RJ45CA1879"
        assert details.make == "Maruti Suzuki"
        assert details.model == "Swift"
        assert details.fuel_type == "Petrol"

    def test_both_providers_fail_is_honest_unavailable(self):
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(lambda _r: httpx.Response(503)),
        )

        # The primary 404 is a rejection; the fallback 503 is an unavailability.
        assert orch.primary.provider_name == "vehiclex_candidate"
        assert orch.fallback.provider_name == "gb_systems"
        with pytest.raises(VehicleLookupUnavailable) as excinfo:
            orch.lookup("RJ45CA1879")

        message = str(excinfo.value)
        assert "vehiclex_candidate" in message
        assert "gb_systems" in message
        # No raw payload or sensitive data is embedded.
        assert "Private" not in message
        assert len(orch.failures) == 2
        providers = {f["provider"] for f in orch.failures}
        assert providers == {"vehiclex_candidate", "gb_systems"}
        reasons = {f["reason"] for f in orch.failures}
        assert reasons == {"rejected", "unavailable"}

    def test_fallback_is_called_exactly_once_no_bounded_retries(self):
        gb_calls: list = []
        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(counting(lambda _r: httpx.Response(404), gb_calls)),
        )
        with pytest.raises(VehicleLookupUnavailable):
            orch.lookup("RJ45CA1879")
        assert len(gb_calls) == 1
        assert len(orch.failures) == 2


class TestMLSchemaCompatibility:
    def test_no_ml_features_are_fabricated_from_either_provider(self):
        # VehicleX result must not invent fields the provider did not supply.
        vx = vehiclex(lambda _r: httpx.Response(200, json=VEHICLEX_SUCCESS))
        vx_details = vx.lookup("RJ45CA1879")
        assert vx_details.transmission is None
        assert vx_details.owner_count is None
        assert vx_details.mileage_kmpl is None
        assert vx_details.max_power_bhp is None
        # Supplier-provided pricing fields are still surfaced.
        assert vx_details.make is not None
        assert vx_details.model is not None
        assert vx_details.fuel_type is not None
        assert vx_details.manufacturing_year == 2021

        gb = gbsystems(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS))
        gb_details = gb.lookup("RJ45CA1879")
        assert gb_details.transmission is None
        assert gb_details.owner_count is None
        assert gb_details.mileage_kmpl is None
        assert gb_details.max_power_bhp is None

    def test_ml_feature_schema_unchanged(self):
        details = VehicleRegistrationDetails(registration_number="RJ45CA1879")
        dump = details.model_dump()
        assert "transmission" in dump
        assert "owner_count" in dump
        assert "mileage_kmpl" in dump
        assert "odometer" not in dump
        assert "seller_type" not in dump


class TestNoSensitiveLeak:
    def test_gb_provider_never_logs_sensitive_fields(self, caplog):
        payload = {
            "status": "success",
            "data": {
                **GB_MIN_SUCCESS["data"],
                "owner_name": "Private Person",
                "father_name": "Private Father",
                "address": "Private Address",
                "chassis_no": "PRIVATE-CHASSIS",
                "engine_no": "PRIVATE-ENGINE",
            },
        }
        provider = gbsystems(lambda _r: httpx.Response(200, json=payload))
        with caplog.at_level("DEBUG", logger="app.vehicle_lookup.provider"):
            details = provider.lookup("RJ45CA1879")
        serialized = details.model_dump(mode="json")
        for sensitive in ("owner_name", "father_name", "address", "chassis_no", "engine_no", "policy_number"):
            assert sensitive not in serialized
            assert sensitive not in caplog.text
        assert "Private Person" not in caplog.text
        assert "PRIVATE-CHASSIS" not in caplog.text
class TestStandaloneEndpointFallback:
    def test_endpoint_reports_gb_fallback_provenance(self):
        from fastapi.testclient import TestClient

        from app.main import app
        from app.vehicle_lookup.provider import get_vehicle_registration_provider
        from app.vehicle_lookup.vehicle_services import get_challan_provider, get_fastag_provider

        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(lambda _r: httpx.Response(200, json=GB_MIN_SUCCESS)),
        )
        app.dependency_overrides[get_vehicle_registration_provider] = lambda: orch
        app.dependency_overrides[get_challan_provider] = lambda: None
        app.dependency_overrides[get_fastag_provider] = lambda: None
        try:
            with TestClient(app) as client:
                response = client.get("/api/v1/vehicle/RJ45CA1879")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        body = response.json()
        assert body["sources"]["registration"]["provider"] == "gb_systems"
        assert body["vehicle_specs"]["make"] == "Maruti Suzuki"

    def test_endpoint_both_providers_fail_returns_honest_unavailable_with_reasons(self):
        from fastapi.testclient import TestClient

        from app.main import app
        from app.vehicle_lookup.provider import get_vehicle_registration_provider
        from app.vehicle_lookup.vehicle_services import get_challan_provider, get_fastag_provider

        orch = FallbackRegistrationProvider(
            vehiclex(lambda _r: httpx.Response(404)),
            gbsystems(lambda _r: httpx.Response(503)),
        )
        app.dependency_overrides[get_vehicle_registration_provider] = lambda: orch
        app.dependency_overrides[get_challan_provider] = lambda: None
        app.dependency_overrides[get_fastag_provider] = lambda: None
        try:
            with TestClient(app) as client:
                response = client.get("/api/v1/vehicle/RJ45CA1879")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "unavailable"
        assert body["sources"]["registration"]["status"] == "unavailable"
        reasons = {(e.get("provider"), e.get("code")) for e in body["errors"] if e["source"] == "registration"}
        assert ("vehiclex_candidate", "rejected") in reasons
        assert ("gb_systems", "unavailable") in reasons
        # No raw payload or sensitive text leaks into the response.
        assert "Private" not in response.text
        assert "chassis" not in response.text.lower()
