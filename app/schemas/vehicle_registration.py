"""Stable normalized contract for the standalone Vehicle Lookup endpoint.

This schema is the only thing the normal frontend sees from
``GET /api/v1/vehicle/{registration}``. It carries allowlisted, already
normalized fields only — never a raw provider payload.
"""

from __future__ import annotations

from datetime import date as Date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.vehicle_aggregate import (
    AggregateStatus,
    VehicleAggregateFastag,
    VehicleAggregateSource,
)


class LookupDates(BaseModel):
    """Important dates for a vehicle, each only when a provider supplied it."""

    model_config = ConfigDict(extra="forbid")

    registration_date: Date | None = None
    fitness_date: Date | None = None
    puc_date: Date | None = None
    insurance_expiry: Date | None = None


class LookupChallan(BaseModel):
    """Normalized challan summary (never the raw provider rows)."""

    model_config = ConfigDict(extra="forbid")

    status: str = "unavailable"
    provider: str | None = None
    error_code: str | None = None
    records: int = 0
    total_amount_inr: Decimal | None = Field(default=None, ge=0)
    pending_amount_inr: Decimal | None = Field(default=None, ge=0)
    unpaid_count: int = 0


class StandaloneVehicleLookupResponse(BaseModel):
    """Stable aggregated vehicle-lookup response for the standalone tool."""

    model_config = ConfigDict(extra="forbid")

    registration_number: str | None = None
    status: AggregateStatus = "unavailable"
    vehicle_specs: dict[str, object] = Field(default_factory=dict)
    dates: LookupDates = Field(default_factory=LookupDates)
    challan: LookupChallan = Field(default_factory=LookupChallan)
    fastag: VehicleAggregateFastag = Field(default_factory=VehicleAggregateFastag)
    sources: dict[str, VehicleAggregateSource] = Field(default_factory=dict)
    errors: list[dict[str, str]] = Field(default_factory=list)
