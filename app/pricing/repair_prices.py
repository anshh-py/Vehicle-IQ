"""Minimal, deterministic evidence foundation for Indian vehicle repair-cost estimation.

This module defines *only* the evidence contract and eligibility rules. It performs
no repair-cost calculation, aggregates nothing, and touches no database or external
integration. It deliberately never invents a price: a record with a missing or
invalid price is treated as *unavailable*, never as zero.

All price values in tests pass through this module as opaque data; nothing here is
market evidence or a verified quotation.
"""

from __future__ import annotations

import re

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# --------------------------------------------------------------------------- #
# Shared field constraints
# --------------------------------------------------------------------------- #
NonEmptyMake = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
NonEmptyModel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
NonEmptyLabel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]

REPAIR_PRICE_CURRENCY: Literal["INR"] = "INR"
DEFAULT_REPAIR_PRICE_MAX_AGE = timedelta(days=365)
DEFAULT_MIN_EVIDENCE_QUALITY = "catalogue"

# Markers treated as nationwide scope for geography matching.
NATIONWIDE_REGION_MARKERS = frozenset(
    {"india", "any", "nationwide", "pan india", "indian national", "all india"}
)

# Reject raw PII as a consent reference. An opaque consent_reference must not be
# a phone number, an Indian registration plate, or an email address.
_PII_PATTERNS = (
    re.compile(r"^\+?\d{10,15}$"),
    re.compile(r"^[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,2}[ -]?\d{1,4}$", re.IGNORECASE),
    re.compile(r"^[\w\.\+\-]+@[\w\-]+(\.[\w\-]+)+$"),
)


class RepairCostType(str, Enum):
    """Whether a price observation covers a part, labour, or both."""

    PART = "part"
    LABOUR = "labour"
    PART_AND_LABOUR = "part_and_labour"


class RepairEvidenceClass(str, Enum):
    """How an observation was published. Distinct from the source type.

    This classifies the *evidence* itself (a published catalogue MRP, a
    workshop quotation, or a final paid invoice) and is independent of the
    ``source_type`` recorded on the source definition.
    """

    CATALOGUE_MRP = "catalogue_mrp"
    WORKSHOP_QUOTE = "workshop_quote"
    FINAL_INVOICE = "final_invoice"


class ConsentStatus(str, Enum):
    """Consent handling for personally-sourced evidence (e.g. invoices)."""

    NOT_REQUIRED = "not_required"
    GRANTED = "granted"
    PENDING = "pending"
    DENIED = "denied"


class RepairEvidenceQuality(str, Enum):
    """Quality of the observation itself, independent of damage severity.

    This is an evidence-quality axis, deliberately separate from the damage
    severity heuristic used elsewhere in the pipeline.
    """

    VERIFIED_INVOICE = "verified_invoice"
    OFFICIAL_PRICE_LIST = "official_price_list"
    CATALOGUE = "catalogue"
    SOURCE_REPORTED = "source_reported"
    UNVERIFIED = "unverified"


# Ordering used by eligibility: higher rank = stronger evidence.
_EVIDENCE_QUALITY_RANK = {
    RepairEvidenceQuality.UNVERIFIED: 0,
    RepairEvidenceQuality.SOURCE_REPORTED: 1,
    RepairEvidenceQuality.CATALOGUE: 2,
    RepairEvidenceQuality.OFFICIAL_PRICE_LIST: 3,
    RepairEvidenceQuality.VERIFIED_INVOICE: 4,
}


class RepairLineItem(BaseModel):
    """One structured line of a repair-price observation.

    Line-total (extended-amount) contract
    -------------------------------------
    ``amount_inr`` is the **per-unit price** (INR) for ONE unit of this line,
    and ``quantity`` is the number of units. The extended amount contributed by
    the line is ``amount_inr * quantity``. This mirrors how an invoice/quote
    records per-unit prices with quantities, and it is exactly the arithmetic
    used by both the eligibility gate's reconciliation caveat and the
    estimator's combined-record allocation (see ``repair_line_item_total``).

    Historical note: every record currently in this repository either has no
    line items (the four Swift catalogue observations) or uses ``quantity == 1``
    (the test fixtures), so this contract reinterpret no existing record.
    No historical record is silently migrated or reinterpreted; the contract
    governs evidence captured from this point forward.

    Amounts are recorded exactly as sourced; no missing value is silently
    calculated or filled in.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["part", "labour", "tax", "other"]
    description: NonEmptyLabel
    amount_inr: Decimal = Field(
        gt=0,
        max_digits=14,
        decimal_places=2,
        description="Per-unit price in INR for one unit of this line "
        "(extended line amount = amount_inr * quantity).",
    )
    part_number: str | None = Field(default=None, max_length=100)
    quantity: Decimal = Field(
        default=Decimal("1"),
        gt=0,
        max_digits=10,
        decimal_places=3,
        description="Number of units (supports fractional units; must be > 0).",
    )
    component: str | None = Field(default=None, max_length=150)
    parts_origin: Literal["oem", "aftermarket", "unspecified"] = "unspecified"


def repair_line_item_total(line_item: RepairLineItem | Mapping[str, object]) -> Decimal:
    """Extended amount of a line item: ``amount_inr * quantity`` (unit price × qty).

    This single function encodes the line-total contract so the eligibility gate
    and the estimator cannot diverge. Accepts a ``RepairLineItem`` or a mapping
    that validates against it.
    """
    if not isinstance(line_item, RepairLineItem):
        line_item = RepairLineItem.model_validate(dict(line_item))
    return line_item.amount_inr * line_item.quantity


class RepairProvenance(BaseModel):
    """Structured provenance references for an observation.

    Source URLs and references live here in dedicated fields rather than being
    embedded in ``assumptions``. Source verification stays separate from record
    verification.
    """

    model_config = ConfigDict(extra="forbid")

    catalogue_url: str | None = Field(default=None, max_length=500)
    item_page_url: str | None = Field(default=None, max_length=500)
    faq_url: str | None = Field(default=None, max_length=500)
    reference: str | None = Field(default=None, max_length=500)


class RepairVehicleApplicability(BaseModel):
    """Which vehicles a price observation applies to.

    make/model are required. A variant or year range may be supplied; if a year
    range is given it must be coherent. Missing applicability dimensions are
    never silently treated as an exact match.
    """

    model_config = ConfigDict(extra="forbid")

    make: NonEmptyMake
    model: NonEmptyModel
    variant: str | None = Field(default=None, max_length=120)
    year_start: int | None = Field(default=None, ge=1900, le=2100)
    year_end: int | None = Field(default=None, ge=1900, le=2100)

    @model_validator(mode="after")
    def year_range_must_be_coherent(self) -> "RepairVehicleApplicability":
        if (self.year_start is None) != (self.year_end is None):
            raise ValueError("year_start and year_end must both be provided or both omitted")
        if self.year_start is not None and self.year_end < self.year_start:
            raise ValueError("year_end cannot precede year_start")
        return self


class RepairTargetVehicle(BaseModel):
    """A concrete vehicle that a price observation would be applied to."""

    model_config = ConfigDict(extra="forbid")

    make: NonEmptyMake
    model: NonEmptyModel
    variant: str | None = Field(default=None, max_length=120)
    year: int | None = Field(default=None, ge=1886, le=2100)


class RepairPriceObservation(BaseModel):
    """A single, validated repair-price observation.

    Validation guarantees:
      - currency is INR only (unsupported currencies are rejected),
      - low/high prices are strictly positive and low <= high (a missing price
        is a validation failure, never silently treated as zero),
      - a year range, if provided, is coherent.
    """

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, max_length=255)
    source_name: NonEmptyLabel
    source_reference: str | None = Field(default=None, max_length=500)
    observed_at: date
    publisher_price_date: date | None = None
    currency: Literal["INR"] = "INR"
    vehicle: RepairVehicleApplicability
    item_description: NonEmptyLabel
    cost_type: RepairCostType
    low_price_inr: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    high_price_inr: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    region: NonEmptyLabel
    parts_origin: Literal["oem", "aftermarket", "unspecified"] = "unspecified"
    assumptions: list[str] = Field(default_factory=list)
    evidence_quality: RepairEvidenceQuality = RepairEvidenceQuality.UNVERIFIED
    verified: bool = False
    # -- M-B.8 additions (all optional / defaulted for backward compatibility) -- #
    evidence_class: RepairEvidenceClass = RepairEvidenceClass.CATALOGUE_MRP
    line_items: list[RepairLineItem] = Field(default_factory=list)
    provenance: RepairProvenance | None = None
    city: str | None = Field(default=None, max_length=120)
    quote_issued_on: date | None = None
    valid_until: date | None = None
    invoice_date: date | None = None
    consent_reference: str | None = Field(default=None, max_length=255)
    consent_status: ConsentStatus = ConsentStatus.NOT_REQUIRED

    @model_validator(mode="after")
    def price_bounds_must_be_ordered(self) -> "RepairPriceObservation":
        if self.low_price_inr > self.high_price_inr:
            raise ValueError("low_price_inr cannot exceed high_price_inr")
        return self

    @model_validator(mode="after")
    def evidence_class_must_be_consistent(self) -> "RepairPriceObservation":
        """Enforce a coherent evidence class / date / consent combination.

        This prevents quote- and invoice-specific fields from silently defaulting
        to ``catalogue_mrp`` and rejects incoherent cross-class date fields.
        """
        ev = self.evidence_class
        has_quote_fields = self.quote_issued_on is not None or self.valid_until is not None
        has_invoice_fields = (
            self.invoice_date is not None
            or self.consent_status is not ConsentStatus.NOT_REQUIRED
            or self.consent_reference is not None
        )

        if ev is RepairEvidenceClass.CATALOGUE_MRP:
            if has_quote_fields or has_invoice_fields:
                raise ValueError(
                    "catalogue_mrp evidence cannot carry quote/invoice date or consent fields"
                )
            if any(li.kind in ("labour", "tax") for li in self.line_items):
                raise ValueError("catalogue_mrp evidence cannot contain labour/tax line items")

        elif ev is RepairEvidenceClass.WORKSHOP_QUOTE:
            if self.quote_issued_on is None:
                raise ValueError("workshop_quote requires quote_issued_on")
            if self.valid_until is None:
                raise ValueError("workshop_quote requires valid_until")
            if self.invoice_date is not None or has_invoice_fields:
                raise ValueError("workshop_quote cannot carry invoice/consent fields")

        elif ev is RepairEvidenceClass.FINAL_INVOICE:
            if self.invoice_date is None:
                raise ValueError("final_invoice requires invoice_date")
            if has_quote_fields:
                raise ValueError("final_invoice cannot carry quote validity fields")
            if self.consent_status is not ConsentStatus.GRANTED:
                raise ValueError("final_invoice requires consent_status='granted'")
            if not self.consent_reference or not self.consent_reference.strip():
                raise ValueError("final_invoice requires a non-empty consent_reference")
            if any(p.fullmatch(self.consent_reference.strip()) for p in _PII_PATTERNS):
                raise ValueError("consent_reference must be opaque and must not contain PII")

        # Incoherent date combinations are always rejected.
        if self.quote_issued_on is not None and self.valid_until is not None and self.valid_until < self.quote_issued_on:
            raise ValueError("valid_until cannot precede quote_issued_on")
        if self.quote_issued_on is not None and self.invoice_date is not None and self.invoice_date < self.quote_issued_on:
            raise ValueError("invoice_date cannot precede quote_issued_on")
        return self


@dataclass(frozen=True)
class RepairPriceSourceDefinition:
    """Attribution and access metadata for one repair-price source.

    A source is only *usable* evidence when ``verified`` is True. No source in
    this repository is marked verified without concrete approved evidence.
    """

    name: str
    source_type: str
    reference: str | None
    verified: bool
    licensing_status: str
    automated_access_permitted: bool
    provides: frozenset[RepairCostType]
    region: str
    notes: str


def _unverified(name: str, source_type: str, provides: list[RepairCostType], notes: str, *, reference: str | None = None) -> RepairPriceSourceDefinition:
    """Construct a source definition that is explicitly NOT verified yet."""
    return RepairPriceSourceDefinition(
        name=name,
        source_type=source_type,
        reference=reference,
        verified=False,
        licensing_status="unapproved",
        automated_access_permitted=False,
        provides=frozenset(provides),
        region="India",
        notes=notes,
    )


REPAIR_PRICE_SOURCE_REGISTRY: dict[str, RepairPriceSourceDefinition] = {
    "manufacturer_service_centre": _unverified(
        "manufacturer_service_centre",
        "price_list",
        [RepairCostType.PART, RepairCostType.LABOUR],
        "Manufacturer-authorized service-centre price lists. Not published as structured open data; requires manual curation and approval before it can count as verified evidence.",
    ),
    "oem_spare_parts_catalogue": _unverified(
        "oem_spare_parts_catalogue",
        "catalogue",
        [RepairCostType.PART],
        "OEM spare-parts catalogue with part-level MRP. Public access is partial; no free structured API. Unverified until curated evidence is approved.",
    ),
    "auto_parts_supplier": _unverified(
        "auto_parts_supplier",
        "supplier",
        [RepairCostType.PART],
        "Reputable automotive parts supplier price list. Regional coverage; terms generally restrict automated collection. Unverified until approved.",
    ),
    "workshop_labour_rate_sheet": _unverified(
        "workshop_labour_rate_sheet",
        "rate_sheet",
        [RepairCostType.LABOUR],
        "Published workshop labour-rate schedule. Rates vary substantially by city and workshop; not a consistent public dataset. Unverified until approved.",
    ),
    "documented_repair_cost_dataset": _unverified(
        "documented_repair_cost_dataset",
        "dataset",
        [RepairCostType.PART, RepairCostType.LABOUR],
        "A documented, provenance-backed repair-cost dataset (e.g. a permitted local CSV/JSON). None is currently present in the repository; any dataset must be approved before use.",
    ),
    "historical_repair_invoice": _unverified(
        "historical_repair_invoice",
        "invoice",
        [RepairCostType.PART, RepairCostType.LABOUR],
        "Verified historical repair invoice. Highest-value evidence when available, but subject to consent/privacy constraints. None currently present.",
    ),
}


def get_repair_price_source(name: str | None) -> RepairPriceSourceDefinition | None:
    if not name:
        return None
    return REPAIR_PRICE_SOURCE_REGISTRY.get(name.strip())


def is_verified_repair_price_source(name: str | None) -> bool:
    source = get_repair_price_source(name)
    return bool(source and source.verified)


def get_usable_repair_price_sources() -> list[RepairPriceSourceDefinition]:
    """Sources that may currently be used as pricing evidence (verified only)."""
    return [source for source in REPAIR_PRICE_SOURCE_REGISTRY.values() if source.verified]


def _region_covers(record_region: str, target_region: str) -> bool:
    recorded = record_region.casefold()
    target = target_region.casefold()
    if recorded in NATIONWIDE_REGION_MARKERS:
        return True
    if recorded == target:
        return True
    # City-level containment, e.g. record "Pune, Maharashtra" covers target "Pune".
    if target in recorded:
        return True
    return False


def _vehicle_applicability_reason(record: RepairPriceObservation, target: RepairTargetVehicle) -> str | None:
    if record.vehicle.make.casefold() != target.make.casefold():
        return "make_mismatch"
    if record.vehicle.model.casefold() != target.model.casefold():
        return "model_mismatch"
    if target.variant:
        if record.vehicle.variant is None:
            return "variant_not_specified"
        if record.vehicle.variant.casefold() != target.variant.casefold():
            return "variant_mismatch"
    if target.year is not None:
        if record.vehicle.year_start is None or record.vehicle.year_end is None:
            return "year_range_not_specified"
        if not (record.vehicle.year_start <= target.year <= record.vehicle.year_end):
            return "year_out_of_range"
    return None


def evaluate_repair_price_eligibility(
    record: RepairPriceObservation | dict,
    *,
    target_vehicle: RepairTargetVehicle | dict | None = None,
    target_region: str | None = None,
    now: datetime | None = None,
    max_observation_age: timedelta = DEFAULT_REPAIR_PRICE_MAX_AGE,
    minimum_evidence_quality: RepairEvidenceQuality | str = DEFAULT_MIN_EVIDENCE_QUALITY,
    require_cost_type_source_support: bool = True,
    source_registry: Mapping[str, RepairPriceSourceDefinition] | None = None,
) -> dict[str, object]:
    """Determine whether an observation is eligible for future estimation.

    This is a pure, deterministic gate. It never calculates a repair cost and
    never aggregates records. It returns an explicit list of rejection reasons
    (empty when eligible).

    Returns a dict with keys ``eligible`` (bool), ``reasons`` (list[str]), and
    ``caveats`` (list[str] of informational, non-rejecting notes).
    """
    if not isinstance(record, RepairPriceObservation):
        record = RepairPriceObservation.model_validate(record)

    now = now or datetime.now(timezone.utc)
    reasons: list[str] = []
    registry = source_registry if source_registry is not None else REPAIR_PRICE_SOURCE_REGISTRY

    # -- source verification -------------------------------------------------- #
    source = registry.get(record.source_name.strip())
    if source is None:
        reasons.append("unknown_source")
    elif not source.verified:
        reasons.append("source_unverified")
    elif require_cost_type_source_support and record.cost_type not in source.provides:
        reasons.append("cost_type_not_supported_by_source")

    # -- record-level verification -------------------------------------------- #
    if not record.verified:
        reasons.append("record_unverified")

    # -- price validity (belt-and-suspenders; model already enforces) ---------- #
    if record.low_price_inr <= 0 or record.high_price_inr <= 0:
        reasons.append("non_positive_price")
    elif record.low_price_inr > record.high_price_inr:
        reasons.append("low_price_exceeds_high")

    # -- currency -------------------------------------------------------------- #
    if record.currency != "INR":
        reasons.append("unsupported_currency")

    # -- observation date / staleness ------------------------------------------ #
    if record.observed_at > now.date():
        reasons.append("future_observation_date")
    elif now.date() - record.observed_at > max_observation_age:
        reasons.append("stale_observation")

    # -- vehicle applicability ------------------------------------------------- #
    if target_vehicle is not None:
        if not isinstance(target_vehicle, RepairTargetVehicle):
            target_vehicle = RepairTargetVehicle.model_validate(target_vehicle)
        vehicle_reason = _vehicle_applicability_reason(record, target_vehicle)
        if vehicle_reason is not None:
            reasons.append(vehicle_reason)

    # -- geographic applicability ---------------------------------------------- #
    if target_region is not None:
        if record.city and record.city.strip():
            # City-scoped evidence (e.g. workshop quote) applies only to that city.
            if not _region_covers(record.city, target_region):
                reasons.append("region_mismatch")
        else:
            if not record.region.strip():
                reasons.append("region_not_specified")
            elif not _region_covers(record.region, target_region):
                reasons.append("region_mismatch")

    # -- evidence-class specific rules ----------------------------------------- #
    if record.evidence_class is RepairEvidenceClass.WORKSHOP_QUOTE:
        if record.valid_until is not None and record.valid_until < now.date():
            reasons.append("quote_expired")
        # A workshop quotation is location-specific; a missing city is not a
        # nationwide catalogue and must not substitute for a workshop location.
        if not record.city or not record.city.strip():
            reasons.append("city_not_specified")

    if record.evidence_class is RepairEvidenceClass.FINAL_INVOICE:
        if record.consent_status is not ConsentStatus.GRANTED:
            reasons.append("consent_not_granted")
        if not record.consent_reference or not record.consent_reference.strip():
            reasons.append("consent_reference_missing")

    # -- evidence quality ------------------------------------------------------ #
    minimum = (
        minimum_evidence_quality
        if isinstance(minimum_evidence_quality, RepairEvidenceQuality)
        else RepairEvidenceQuality(minimum_evidence_quality)
    )
    if _EVIDENCE_QUALITY_RANK[record.evidence_quality] < _EVIDENCE_QUALITY_RANK[minimum]:
        reasons.append("insufficient_evidence_quality")

    # Informational caveats, never rejections. They prevent treating catalogue MRP
    # as an installed repair price and parts-only evidence as labour coverage.
    caveats: list[str] = []
    if record.evidence_class is RepairEvidenceClass.CATALOGUE_MRP:
        caveats.append("catalogue_mrp_is_not_installed_cost")
    if record.cost_type is RepairCostType.PART:
        caveats.append("parts_only_no_labour_coverage")
    if record.line_items:
        lines_total = sum((repair_line_item_total(li) for li in record.line_items), Decimal("0"))
        if lines_total < record.low_price_inr or lines_total > record.high_price_inr:
            caveats.append("line_items_not_reconciliated_with_envelope")

    return {"eligible": not reasons, "reasons": reasons, "caveats": caveats}
