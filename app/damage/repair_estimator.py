"""Deterministic indicative repair-cost estimator for Vehicle IQ.

This module implements the methodology defined in M-B.14 (see
``reports/repair-pricing/M-B.14-indicative-estimation-methodology.md``). It
turns damage evidence plus a *configured* assumptions framework into a
transparent, assumption-based ``indicative_estimate`` — never a verified market
price.

Core guarantees (all unit-tested):

* **Pure and deterministic.** ``derive_indicative_estimate`` is a pure
  function: identical inputs produce identical outputs. No ML, no randomness,
  no network, no database, no mutation of any input object.
* **No inference from damage alone.** The estimator never infers component
  identity or repair-vs-replacement from the damage category or severity. Both
  are explicit required inputs.
* **Ranges, never precise figures.** Every cost is a low/high INR range
  (inclusive). A missing component is ``None`` — it is never treated as zero.
* **Evidence-backed vs provisional is always distinguished.** Parts prices come
  only from records that pass ``evaluate_repair_price_eligibility`` for the
  target vehicle. Labour/tax come from explicitly configured provisional
  assumptions, clearly labelled, only when enabled.
* **No double counting.** A ``PART``/``LABOUR`` record contributes to exactly one
  component; a ``PART_AND_LABOUR`` record is allocated from its ``line_items``
  (never duplicating its combined envelope), or is excluded when no safe split
  exists; records aggregate as a range envelope (min-low / max-high), never
  summed; duplicate record ids are skipped.
* **Uncertainty is surfaced.** When a defensible complete range cannot be
  produced, the estimate is ``unavailable`` (or ``partial`` with explicit
  limitations) — never fabricated.

This result is intentionally separate from resale valuation (``PriceEstimate``)
and from repair-price evidence (``RepairPriceObservation``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Iterable, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.damage.canonical import CanonicalDamageType
from app.damage.severity import SeverityAssessment, SeverityLevel
from app.pricing.repair_prices import (
    RepairCostType,
    RepairEvidenceClass,
    RepairPriceObservation,
    RepairTargetVehicle,
    evaluate_repair_price_eligibility,
    repair_line_item_total,
)

# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #

#: A low/high INR range (inclusive). ``None`` means "not estimable".
AmountRange = tuple[Decimal, Decimal]

Currency = Literal["INR"]


# --------------------------------------------------------------------------- #
# Configured provisional assumption inputs
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LabourAssumptionConfig:
    """A *provisional* labour-rate assumption (see M-B.14 §6.1).

    Labour is only used when ``enabled=True``. The defaults mirror the
    documented engineering assumption in M-B.14: ₹800–₹1,200/hr, 2–4 hours.
    They are engineering assumptions, never workshop observations.
    """

    hourly_rate_inr_low: Decimal = Decimal("800")
    hourly_rate_inr_high: Decimal = Decimal("1200")
    hours_low: Decimal = Decimal("2")
    hours_high: Decimal = Decimal("4")
    enabled: bool = False

    def __post_init__(self) -> None:
        if self.enabled:
            if self.hourly_rate_inr_low <= 0 or self.hourly_rate_inr_high <= 0:
                raise ValueError("hourly rates must be positive")
            if self.hourly_rate_inr_low > self.hourly_rate_inr_high:
                raise ValueError("hourly rate low cannot exceed high")
            if self.hours_low <= 0 or self.hours_high <= 0:
                raise ValueError("hours must be positive")
            if self.hours_low > self.hours_high:
                raise ValueError("hours low cannot exceed high")


@dataclass(frozen=True)
class TaxConfig:
    """A *provisional* tax-rate configuration (see M-B.14 §6.1).

    Tax treatment is configurable and is **not** hardcoded as a universal rule.
    Defaults mirror the documented provisional GST assumption (28% parts / 18%
    labour). Setting ``enabled=False`` disables tax estimation entirely.
    """

    parts_tax_rate: Decimal = Decimal("0.28")
    labour_tax_rate: Decimal = Decimal("0.18")
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.parts_tax_rate < 0 or self.labour_tax_rate < 0:
            raise ValueError("tax rates cannot be negative")


# --------------------------------------------------------------------------- #
# Output model
# --------------------------------------------------------------------------- #

class IndicativeRepairEstimate(BaseModel):
    """Separate, transparent output of the indicative estimator.

    Intentionally distinct from:
      * ``PriceEstimate`` (resale valuation) — ``app/api/v1/pricing.py``;
      * ``RepairPriceObservation`` (evidence) — ``app/pricing/repair_prices.py``;
      * professional inspection findings.
    """

    model_config = ConfigDict(extra="forbid")

    estimate_status: Literal["available", "partial", "unavailable"]
    estimate_type: Literal["indicative_estimate"] = "indicative_estimate"
    currency: Currency = "INR"

    # Cost ranges (low/high, inclusive). None when not estimable — never zero.
    parts_cost_range: AmountRange | None = None
    labour_cost_range: AmountRange | None = None
    tax_range: AmountRange | None = None
    other_charges_range: AmountRange | None = None
    total_cost_range: AmountRange | None = None
    total_complete: bool = False

    vehicle_applicability: dict[str, object]
    damage_basis: dict[str, object]
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    confidence_label: Literal["high", "medium", "low", "unavailable"]
    evidence_references: list[str] = Field(default_factory=list)
    requires_professional_inspection: bool = False

    @model_validator(mode="after")
    def ranges_must_be_ordered(self) -> "IndicativeRepairEstimate":
        for field_name in ("parts_cost_range", "labour_cost_range", "tax_range",
                           "other_charges_range", "total_cost_range"):
            value = getattr(self, field_name)
            if value is not None and value[0] > value[1]:
                raise ValueError(f"{field_name} low cannot exceed high")
        return self


# --------------------------------------------------------------------------- #
# Range helpers
# --------------------------------------------------------------------------- #

def _range(low: Decimal, high: Decimal) -> AmountRange:
    return (low, high)


def _envelope(ranges: Iterable[AmountRange]) -> AmountRange | None:
    """Union of ranges: min(low) .. min(high). Used to aggregate records for a
    single component without summing (prevents double counting)."""
    low = high = None
    for lo, hi in ranges:
        if low is None or lo < low:
            low = lo
        if high is None or hi > high:
            high = hi
    if low is None or high is None:
        return None
    return (low, high)


def _sum_ranges(ranges: Iterable[AmountRange]) -> AmountRange | None:
    """Pointwise sum of component ranges for the total."""
    lows = [lo for lo, _ in ranges]
    highs = [hi for _, hi in ranges]
    if not lows:
        return None
    return (sum(lows), sum(highs))


def _label(r: AmountRange) -> str:
    return f"₹{r[0]:.2f}–₹{r[1]:.2f}"


# --------------------------------------------------------------------------- #
# Confidence policy (M-B.14 §8)
# --------------------------------------------------------------------------- #

def _confidence(
    *,
    status: Literal["available", "partial", "unavailable"],
    uses_provisional_assumption: bool,
    evidence_caveats: bool,
) -> Literal["high", "medium", "low", "unavailable"]:
    if status == "unavailable":
        return "unavailable"
    # Material reliance on provisional engineering assumptions.
    if uses_provisional_assumption:
        return "low"
    # Eligible evidence but with caveats (e.g. catalogue MRP parts, incomplete
    # year/variant applicability, parts-only coverage).
    if evidence_caveats:
        return "medium"
    return "high"


# --------------------------------------------------------------------------- #
# The estimator
# --------------------------------------------------------------------------- #

def derive_indicative_estimate(
    *,
    canonical_category: CanonicalDamageType,
    severity: SeverityAssessment,
    component: str | None,
    vehicle: RepairTargetVehicle | dict,
    repair_or_replacement: Literal["repair", "replacement"] | None,
    records: Iterable[RepairPriceObservation | dict] = (),
    labour_assumption: LabourAssumptionConfig | None = None,
    tax_assumption: TaxConfig | None = None,
    eligibility_kwargs: Mapping[str, object] | None = None,
    now: datetime | None = None,
) -> IndicativeRepairEstimate:
    """Derive a deterministic indicative repair-cost estimate.

    Parameters
    ----------
    canonical_category:
        Canonical damage category (``app/damage/canonical.py``). ``UNKNOWN``
        yields ``unavailable``.
    severity:
        Existing ``SeverityAssessment`` (``app/damage/severity.py``).
        ``INSUFFICIENT_EVIDENCE`` yields ``unavailable``; ``SEVERE`` (currently
        unreachable) yields ``unavailable`` and flags professional inspection.
    component:
        Explicit component identity (e.g. ``"front_bumper"``). Never inferred
        from the damage category. Required for any monetary output.
    vehicle:
        Target vehicle (``RepairTargetVehicle`` or dict). Make/model required.
    repair_or_replacement:
        Explicit repair-vs-replacement decision. Required; never inferred from
        the damage category. ``None`` yields ``unavailable``.
    records:
        Candidate ``RepairPriceObservation`` records (or dicts). Only records
        passing the eligibility gate for ``vehicle`` are used. Ineligible and
        duplicate records are reported in ``limitations``.
    labour_assumption:
        Provisional labour assumption; used only when ``enabled=True``.
        ``None`` or disabled means labour is unavailable unless an eligible
        labour record exists.
    tax_assumption:
        Provisional tax configuration; used only when ``enabled=True``.
        ``None`` means tax is unavailable (never assumed zero).
    eligibility_kwargs:
        Extra keyword arguments forwarded to
        ``evaluate_repair_price_eligibility`` (e.g. ``source_registry``,
        ``minimum_evidence_quality``, ``max_observation_age``).
    now:
        Reference time for the eligibility gate (defaults to UTC now).
    """
    now = now or datetime.now(timezone.utc)
    defaults_kwargs = dict(eligibility_kwargs or {})
    defaults_kwargs.setdefault("target_vehicle", vehicle)
    defaults_kwargs.setdefault("now", now)

    # Materialize once so it can be iterated safely multiple times.
    records = list(records)

    limitations: list[str] = []
    assumptions: list[str] = []

    damage_basis: dict[str, object] = {
        "canonical_category": canonical_category.value,
        "severity_level": severity.severity.value,
        "severity_basis": severity.basis.value,
        "rule_ids": list(severity.rule_ids),
    }

    # ---- Fatal / gate-keeping checks ------------------------------------- #
    if canonical_category is CanonicalDamageType.UNKNOWN:
        return _unavailable(
            "unknown_damage_category", damage_basis, vehicle, limitations,
            note="Damage category is unknown; no semantic basis for an estimate.",
        )
    if severity.severity is SeverityLevel.INSUFFICIENT_EVIDENCE:
        return _unavailable(
            "insufficient_severity_evidence", damage_basis, vehicle, limitations,
            note="Severity evidence is insufficient; refusing to invent an estimate.",
        )
    if severity.severity is SeverityLevel.SEVERE:
        return _unavailable(
            "severe_damage", damage_basis, vehicle, limitations,
            note="Severe/structural damage requires professional inspection.",
            requires_inspection=True,
        )
    if component is None or not str(component).strip():
        return _unavailable(
            "component_identity_missing", damage_basis, vehicle, limitations,
            note="Component identity is required and is never inferred from damage category.",
        )
    if repair_or_replacement not in ("repair", "replacement"):
        return _unavailable(
            "repair_vs_replacement_unset", damage_basis, vehicle, limitations,
            note="Repair-vs-replacement decision is required; never inferred from damage.",
        )

    target_vehicle = _coerce_vehicle(vehicle, limitations)
    if target_vehicle is None:
        return _unavailable("vehicle_unknown", damage_basis, vehicle, limitations,
                            note="Vehicle make/model could not be established.")
    damage_basis["repair_or_replacement"] = repair_or_replacement
    damage_basis["component"] = component

    # ---- Gather eligible records ------------------------------------------ #
    parts_ranges: list[AmountRange] = []
    labour_ranges: list[AmountRange] = []
    evidence_refs: list[str] = []
    seen_ids: set[str] = set()

    for raw in records:
        obs = _coerce_record(raw, limitations)
        if obs is None:
            continue
        rid = obs.id or repr(raw)
        if rid in seen_ids:
            limitations.append(f"Duplicate record skipped: {rid}")
            continue
        seen_ids.add(rid)

        result = evaluate_repair_price_eligibility(obs, **defaults_kwargs)
        if not result["eligible"]:
            reasons = ", ".join(result["reasons"])
            limitations.append(f"Record {rid} ineligible for this vehicle: {reasons}")
            continue
        if obs.provenance and obs.provenance.catalogue_url:
            evidence_refs.append(obs.provenance.catalogue_url)
        elif obs.provenance and obs.provenance.reference:
            evidence_refs.append(obs.provenance.reference)
        elif obs.source_reference:
            evidence_refs.append(obs.source_reference)

        # Optional component cross-check when the record declares one (component
        # lives on line items, not on the observation itself).
        declared_components = {li.component for li in obs.line_items if li.component}
        if declared_components and component.casefold() not in {
            c.casefold() for c in declared_components
        }:
            limitations.append(
                f"Record {rid} declares components {sorted(declared_components)}, "
                f"not '{component}'; skipped."
            )
            continue
        elif not declared_components:
            # D3: absent line-item component declarations are not proof of
            # component applicability. Surface the limitation rather than
            # treating a vacuous check as confirmation.
            limitations.append(
                f"Record {rid} provides no line-item component declaration; "
                f"component applicability '{component}' not confirmed from evidence."
            )

        # Cost-type allocation. A standalone PART or LABOUR record contributes its
        # full observation range to exactly one component. A PART_AND_LABOUR
        # record must never duplicate its combined envelope across both ranges:
        # it is allocated from line_items only when a safe, reconcilable split
        # exists; otherwise it is excluded from numeric aggregation (M-B.15.2).
        if obs.cost_type is RepairCostType.PART:
            parts_ranges.append((obs.low_price_inr, obs.high_price_inr))
        elif obs.cost_type is RepairCostType.LABOUR:
            labour_ranges.append((obs.low_price_inr, obs.high_price_inr))
        else:  # PART_AND_LABOUR
            _allocate_combined_record(obs, rid, parts_ranges, labour_ranges, limitations)
        for caveat in result["caveats"]:
            if caveat not in limitations:
                limitations.append(caveat)

    # ---- Cost components -------------------------------------------------- #
    parts_cost_range = _envelope(parts_ranges)
    if parts_cost_range is not None:
        limitations.append("parts_cost_from_eligible_evidence")

    labour_cost_range = _envelope(labour_ranges)
    labour_from_assumption = False
    if labour_cost_range is None and labour_assumption is not None and labour_assumption.enabled:
        lab = labour_assumption
        labour_cost_range = _range(
            lab.hourly_rate_inr_low * lab.hours_low,
            lab.hourly_rate_inr_high * lab.hours_high,
        )
        labour_from_assumption = True
        assumptions.append(
            f"Provisional labour assumption (enable): {_label(labour_cost_range)} "
            f"= {lab.hours_low}–{lab.hours_high}h @ "
            f"₹{lab.hourly_rate_inr_low:.2f}–₹{lab.hourly_rate_inr_high:.2f}/h."
        )
    elif labour_cost_range is None:
        limitations.append("labour_unavailable_no_evidence_no_assumption")

    tax_range: AmountRange | None = None
    tax_from_assumption = False
    if tax_assumption is not None and tax_assumption.enabled:
        base_parts = parts_cost_range
        base_labour = labour_cost_range
        if base_parts is not None or base_labour is not None:
            tax_low = Decimal("0")
            tax_high = Decimal("0")
            if base_parts is not None:
                tax_low += base_parts[0] * tax_assumption.parts_tax_rate
                tax_high += base_parts[1] * tax_assumption.parts_tax_rate
            if base_labour is not None:
                tax_low += base_labour[0] * tax_assumption.labour_tax_rate
                tax_high += base_labour[1] * tax_assumption.labour_tax_rate
            tax_range = _range(tax_low, tax_high)
            tax_from_assumption = True
            assumptions.append(
                f"Provisional tax assumption (enabled): "
                f"parts {tax_assumption.parts_tax_rate:.0%}, "
                f"labour {tax_assumption.labour_tax_rate:.0%} -> {_label(tax_range)}."
            )
    elif tax_assumption is None:
        limitations.append("tax_unavailable_no_tax_configuration")

    other_charges_range: AmountRange | None = None
    limitations.append("other_charges_not_estimated_no_evidence")

    monetary = [r for r in (parts_cost_range, labour_cost_range, tax_range)
                if r is not None]
    if not monetary:
        return _unavailable(
            "no_applicable_price_reference", damage_basis, target_vehicle, limitations,
            note="No defensible monetary component could be produced.",
        )

    total_cost_range = _sum_ranges(monetary)
    total_complete = (
        parts_cost_range is not None
        and labour_cost_range is not None
        and tax_range is not None
    )
    status: Literal["available", "partial"] = "available" if total_complete else "partial"

    uses_provisional_assumption = labour_from_assumption or tax_from_assumption
    evidence_caveats = _evidence_caveats(records, limitations)
    confidence = _confidence(
        status=status,
        uses_provisional_assumption=uses_provisional_assumption,
        evidence_caveats=evidence_caveats,
    )

    return IndicativeRepairEstimate(
        estimate_status=status,
        parts_cost_range=parts_cost_range,
        labour_cost_range=labour_cost_range,
        tax_range=tax_range,
        other_charges_range=other_charges_range,
        total_cost_range=total_cost_range,
        total_complete=total_complete,
        vehicle_applicability=target_vehicle.model_dump(),
        damage_basis=damage_basis,
        assumptions=assumptions,
        limitations=limitations,
        confidence_label=confidence,
        evidence_references=list(dict.fromkeys(evidence_refs)),
        requires_professional_inspection=False,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _coerce_vehicle(vehicle: RepairTargetVehicle | dict, limitations: list[str]) -> RepairTargetVehicle | None:
    try:
        return vehicle if isinstance(vehicle, RepairTargetVehicle) else RepairTargetVehicle.model_validate(vehicle)
    except Exception as exc:  # ValidationError
        limitations.append(f"Vehicle could not be validated: {exc}")
        return None


def _coerce_record(raw: RepairPriceObservation | dict, limitations: list[str]) -> RepairPriceObservation | None:
    if isinstance(raw, RepairPriceObservation):
        return raw
    try:
        return RepairPriceObservation.model_validate(raw)
    except Exception as exc:
        limitations.append(f"A record could not be validated and was skipped: {exc}")
        return None


def _allocate_combined_record(
    obs: RepairPriceObservation,
    rid: str,
    parts_ranges: list[AmountRange],
    labour_ranges: list[AmountRange],
    limitations: list[str],
) -> None:
    """Allocate a ``PART_AND_LABOUR`` record from its ``line_items``.

    The combined observation envelope is never duplicated across parts and
    labour. Allocation happens only when separate part and labour line items are
    present *and* their total reconciles with the observation envelope (the
    same reconciliation rule the eligibility gate uses). Otherwise the record is
    excluded from numeric aggregation with a machine-readable reason, so it can
    neither inflate the total nor silently make it appear complete.
    """
    if not obs.line_items:
        limitations.append(
            f"Combined record {rid} has no line items; cannot allocate a safe "
            f"parts/labour split (combined_record_no_line_item_split)."
        )
        return

    lines_total = sum(
        (repair_line_item_total(li) for li in obs.line_items), Decimal("0")
    )
    if lines_total < obs.low_price_inr or lines_total > obs.high_price_inr:
        limitations.append(
            f"Combined record {rid} line-item total {lines_total} does not reconcile "
            f"with envelope [{obs.low_price_inr}, {obs.high_price_inr}] "
            f"(combined_record_line_items_not_reconciliated)."
        )
        return

    part_lines = [li for li in obs.line_items if li.kind == "part"]
    labour_lines = [li for li in obs.line_items if li.kind == "labour"]
    if not part_lines or not labour_lines:
        limitations.append(
            f"Combined record {rid} line items do not represent both parts and "
            f"labour; cannot safely allocate a split "
            f"(combined_record_incomplete_category_coverage)."
        )
        return

    parts_contribution = sum(
        (repair_line_item_total(li) for li in part_lines), Decimal("0")
    )
    labour_contribution = sum(
        (repair_line_item_total(li) for li in labour_lines), Decimal("0")
    )
    parts_ranges.append((parts_contribution, parts_contribution))
    labour_ranges.append((labour_contribution, labour_contribution))
    if parts_contribution + labour_contribution < lines_total:
        limitations.append(
            f"Combined record {rid} has an unattributed remainder (tax/other "
            f"line items) not reflected in the allocated parts/labour split."
        )


def _evidence_caveats(records: Iterable[RepairPriceObservation | dict], limitations: list[str]) -> bool:
    """Heuristic for evidence caveats: any catalogue-MRP parts record means the
    parts price is a catalogue MRP (not installed cost)."""
    for raw in records:
        obs = raw if isinstance(raw, RepairPriceObservation) else RepairPriceObservation.model_validate(raw)
        if obs.evidence_class is RepairEvidenceClass.CATALOGUE_MRP:
            return True
    return False


def _unavailable(
    reason: str,
    damage_basis: dict[str, object],
    vehicle: RepairTargetVehicle | dict,
    limitations: list[str],
    *,
    note: str,
    requires_inspection: bool = False,
) -> IndicativeRepairEstimate:
    target_vehicle = vehicle if isinstance(vehicle, RepairTargetVehicle) else None
    if target_vehicle is None:
        try:
            target_vehicle = RepairTargetVehicle.model_validate(vehicle)
        except Exception:
            target_vehicle = None
    return IndicativeRepairEstimate(
        estimate_status="unavailable",
        vehicle_applicability=target_vehicle.model_dump() if target_vehicle is not None else {},
        damage_basis=damage_basis,
        limitations=[reason, note] + limitations,
        confidence_label="unavailable",
        requires_professional_inspection=requires_inspection,
    )
