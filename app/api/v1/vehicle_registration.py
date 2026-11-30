"""Standalone Vehicle Lookup endpoint (``GET /api/v1/vehicle/{registration}``).

This is an independent surface that reuses the existing registration, challan,
and FASTag providers plus the shared normalization/aggregation logic. It never
returns raw provider payloads: only the stable, allowlisted
:class:`StandaloneVehicleLookupResponse` is exposed.

Each provider is resolved and called independently so that a failure or an
unavailable provider never hides successful results from another source.
"""

from __future__ import annotations

from datetime import date as Date, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends

from app.api.v1.vehicle_lookup import (
    _challan_state,
    _fastag_state,
    normalize_manual_registration,
)
from app.schemas.vehicle_aggregate import NormalizedVehicleRecord
from app.schemas.vehicle_registration import (
    LookupChallan,
    LookupDates,
    StandaloneVehicleLookupResponse,
)
from app.vehicle_lookup.aggregate import build_normalized_vehicle_record
from app.vehicle_lookup.provider import (
    VehicleLookupAuthenticationError,
    VehicleLookupInvalidResponse,
    VehicleLookupRejected,
    VehicleLookupUnavailable,
    get_vehicle_registration_provider,
)
from app.vehicle_lookup.vehicle_services import (
    get_challan_provider,
    get_fastag_provider,
)


router = APIRouter(prefix="/api/v1/vehicle", tags=["vehicle registration lookup"])

_PENDING_STATUSES = {"unpaid", "pending", "due", "not paid"}


def _as_date(value: Any) -> Date | None:
    if isinstance(value, Date):
        return value
    if isinstance(value, str):
        for pattern in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(value, pattern).date()
            except ValueError:
                continue
    return None


def _registration_block(provider: Any, registration_number: str) -> dict[str, Any]:
    """Fetch registration details into an aggregate-friendly report block."""
    if provider is None:
        return {"status": "unavailable", "error_code": "not_configured"}
    try:
        details = provider.lookup(registration_number)
        return {
            "status": "available",
            "provider": provider.provider_name,
            "details": details.model_dump(),
        }
    except VehicleLookupAuthenticationError:
        return {"status": "unavailable", "provider": provider.provider_name, "error_code": "provider_unavailable"}
    except VehicleLookupUnavailable:
        block = {"status": "unavailable", "error_code": "provider_unavailable"}
        failures = getattr(provider, "failures", None)
        if isinstance(failures, list) and failures:
            block["reasons"] = failures
            block["provider"] = None
        else:
            block["provider"] = provider.provider_name
        return block
    except VehicleLookupRejected:
        return {"status": "failed", "provider": provider.provider_name, "error_code": "provider_rejected"}
    except VehicleLookupInvalidResponse:
        return {"status": "failed", "provider": provider.provider_name, "error_code": "invalid_response"}
    except Exception:
        return {"status": "failed", "provider": provider.provider_name, "error_code": "provider_error"}


def _service_block(result: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "status": result.status,
        "provider": result.provider,
        "error_code": result.error_code,
    }
    if result.details is not None:
        block["details"] = result.details.model_dump()
    return block


def _pending_amount(result: Any) -> Decimal | None:
    """Sum amounts of unpaid challan records, if the provider supplied any."""
    if result is None or result.details is None:
        return None
    total = Decimal("0")
    found = False
    for record in result.details.records:
        payment = record.payment_status
        if isinstance(payment, str) and payment.strip().casefold() in _PENDING_STATUSES and record.amount is not None:
            total += record.amount
            found = True
    return total if found else None


def _response_from_record(record: NormalizedVehicleRecord, challan_result: Any) -> StandaloneVehicleLookupResponse:
    specs = record.vehicle_specs
    dates = LookupDates(
        registration_date=_as_date(specs.get("registration_date")),
        fitness_date=_as_date(specs.get("fitness_expiry")),
        puc_date=_as_date(specs.get("puc_expiry")),
        insurance_expiry=record.insurance.expiry if record.insurance else None,
    )
    challan = LookupChallan(
        status=record.challan.status,
        provider=record.challan.provider,
        error_code=record.challan.error_code,
        records=record.challan.records,
        total_amount_inr=record.challan.total_amount_inr,
        pending_amount_inr=_pending_amount(challan_result),
        unpaid_count=record.challan.unpaid_count,
    )
    return StandaloneVehicleLookupResponse(
        registration_number=record.registration_number,
        status=record.status,
        vehicle_specs=specs,
        dates=dates,
        challan=challan,
        fastag=record.fastag,
        sources=record.sources,
        errors=record.errors,
    )


@router.get("/{registration}", response_model=StandaloneVehicleLookupResponse)
def lookup_vehicle_registration(
    registration: str,
    registration_provider: Any = Depends(get_vehicle_registration_provider),
    challan_provider: Any = Depends(get_challan_provider),
    fastag_provider: Any = Depends(get_fastag_provider),
) -> StandaloneVehicleLookupResponse:
    """Look up a vehicle by an Indian registration number.

    Registration numbers are validated and sanitized. If the format is
    unsupported, FastAPI returns ``422``. The providers are called
    independently; partial failures yield a ``partial``/``failed`` status with
    per-source detail rather than hiding successful results.
    """
    normalized = normalize_manual_registration(registration)

    registration_block = _registration_block(registration_provider, normalized)

    # Isolated calls: one provider's failure cannot suppress another's result.
    challan_result = _challan_state(challan_provider, normalized)
    fastag_result = _fastag_state(fastag_provider, normalized)

    record = build_normalized_vehicle_record(
        vehicle_lookup=registration_block,
        challan_lookup=_service_block(challan_result),
        fastag_lookup=_service_block(fastag_result),
    )
    return _response_from_record(record, challan_result)
