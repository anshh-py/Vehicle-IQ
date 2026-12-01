"""Integration-layer orchestrator for the indicative repair estimator.

This module is the *narrow adapter* between the already-validated damage
-intelligence blocks (``app/damage/intelligence.py``) and the deterministic
estimator (``app/damage/repair_estimator.py``). It implements the additive
integration boundary defined in M-B.16 and M-B.17.

Guarantees (all unit-tested):

* **Additive only.** It produces a list of ``IndicativeRepairEstimate`` objects
  that callers may attach to a report under a *new* key (e.g.
  ``indicative_repair_estimate``). It never mutates existing report sections.
* **No invention.** Component identity and the repair-vs-replacement decision
  are **never** inferred from the damage category or severity. They must be
  supplied by the caller; when absent, the estimate is ``unavailable`` with a
  machine-readable reason code.
* **Per-finding processing with component dedup.** Each damage-intelligence
  block is processed independently. Findings are deduplicated **only** when the
  component identity is explicitly established; otherwise they yield separate
  estimates and the limitation is disclosed. The same confirmed component is
  never estimated twice.
* **Honest unavailable.** Missing required inputs (component, repair decision,
  vehicle) and unknown categories produce ``unavailable`` results with stable
  reason codes, never a fabricated number.
"""

from __future__ import annotations

import itertools
from datetime import datetime, timezone
from typing import Iterable, Sequence

from app.damage.canonical import CanonicalDamageType
from app.damage.repair_estimator import (
    LabourAssumptionConfig,
    TaxConfig,
    derive_indicative_estimate,
)
from app.damage.severity import (
    SeverityAssessment,
    SeverityBasis,
    SeverityLevel,
)
from app.pricing.repair_prices import (
    RepairPriceObservation,
    RepairTargetVehicle,
)

#: Severity rank for collapsing duplicate component findings (higher wins).
_SEVERITY_RANK = {
    SeverityLevel.INSUFFICIENT_EVIDENCE: 0,
    SeverityLevel.MINOR: 1,
    SeverityLevel.MODERATE: 2,
    SeverityLevel.SEVERE: 3,
}


def adapt_damage_block_to_estimator_inputs(
    block: dict,
) -> tuple[CanonicalDamageType, SeverityAssessment]:
    """Convert one damage-intelligence block to typed estimator inputs.

    ``block`` is the dict produced by ``build_damage_intelligence``. The
    canonical category and the ``severity`` sub-dict are mapped onto
    ``CanonicalDamageType`` and ``SeverityAssessment``. Fields the estimator does
    not consume (occupancy, explanation) are preserved as best-effort from the
    block where available.

    If the category is unknown/unparseable, ``CanonicalDamageType.UNKNOWN`` is
    returned (the estimator then yields ``unavailable``). If the severity
    sub-dict is missing/malformed, an ``INSUFFICIENT_EVIDENCE`` assessment is
    returned — never a fabricated level.
    """
    canonical = _parse_canonical(block.get("canonical_category"))
    if canonical is CanonicalDamageType.UNKNOWN:
        severity = _insufficient_severity(canonical, block)
    else:
        severity = _parse_severity(block, canonical)
    return canonical, severity


def _parse_canonical(value) -> CanonicalDamageType:
    if not isinstance(value, str):
        return CanonicalDamageType.UNKNOWN
    try:
        return CanonicalDamageType(value)
    except ValueError:
        return CanonicalDamageType.UNKNOWN


def _parse_severity(block: dict, canonical: CanonicalDamageType) -> SeverityAssessment:
    raw = block.get("severity")
    if not isinstance(raw, dict):
        return _insufficient_severity(canonical, block)
    level_value = raw.get("level")
    basis_value = raw.get("basis")
    rule_ids = raw.get("rule_ids")
    try:
        level = SeverityLevel(level_value) if isinstance(level_value, str) else (
            SeverityLevel.INSUFFICIENT_EVIDENCE
        )
    except ValueError:
        level = SeverityLevel.INSUFFICIENT_EVIDENCE
    try:
        basis = SeverityBasis(basis_value) if isinstance(basis_value, str) else (
            SeverityBasis.INSUFFICIENT_EVIDENCE
        )
    except ValueError:
        basis = SeverityBasis.INSUFFICIENT_EVIDENCE
    if not isinstance(rule_ids, (list, tuple)):
        rule_ids = ()
    return SeverityAssessment(
        severity=level,
        basis=basis,
        rule_ids=tuple(str(r) for r in rule_ids),
        canonical=canonical,
        raw_label=block.get("original_label") if isinstance(block.get("original_label"), str) else None,
        provider_name=block.get("provider_model") if isinstance(block.get("provider_model"), str) else "",
        occupancy=None,
        explanation=(
            "Reconstructed from the damage-intelligence block for the "
            "indicative estimator; occupancy is not re-evaluated here."
        ),
    )


def _insufficient_severity(canonical: CanonicalDamageType, block: dict) -> SeverityAssessment:
    return SeverityAssessment(
        severity=SeverityLevel.INSUFFICIENT_EVIDENCE,
        basis=SeverityBasis.INSUFFICIENT_EVIDENCE,
        rule_ids=("R-INTEGRATION-UNPARSEABLE-SEVERITY",),
        canonical=canonical,
        raw_label=block.get("original_label") if isinstance(block.get("original_label"), str) else None,
        provider_name=block.get("provider_model") if isinstance(block.get("provider_model"), str) else "",
        occupancy=None,
        explanation="Severity block was missing or malformed; returned insufficient_evidence.",
    )


def _coerce_vehicle(vehicle) -> RepairTargetVehicle | None:
    if vehicle is None:
        return None
    try:
        return vehicle if isinstance(vehicle, RepairTargetVehicle) else (
            RepairTargetVehicle.model_validate(vehicle)
        )
    except Exception:
        return None


def build_indicative_repair_estimates(
    *,
    damage_intelligence_blocks: Sequence[dict],
    vehicle: RepairTargetVehicle | dict | None,
    components: Sequence[str | None] | None = None,
    repair_or_replacement: str | None = None,
    records: Iterable[RepairPriceObservation | dict] = (),
    labour_assumption: LabourAssumptionConfig | None = None,
    tax_assumption: TaxConfig | None = None,
    eligibility_kwargs: dict | None = None,
    now: datetime | None = None,
):
    """Produce one indicative estimate per distinct component from damage blocks.

    Parameters mirror ``derive_indicative_estimate`` but are applied per finding
    (see module docstring). ``components`` is an optional sequence aligned with
    ``damage_intelligence_blocks`` (one entry per block). When a component is
    ``None`` the estimate is ``unavailable`` (component identity is never
    inferred). Findings with the **same explicitly established component** are
    collapsed into one estimate (highest severity wins) to prevent double
    counting; findings without an established component are kept separate and
    the limitation is disclosed.

    Returns a list of ``IndicativeRepairEstimate`` objects.
    """
    now = now or datetime.now(timezone.utc)
    tvehicle = _coerce_vehicle(vehicle)
    blocks = list(damage_intelligence_blocks)
    comps = list(components) if components is not None else [None] * len(blocks)

    if len(comps) != len(blocks):
        raise ValueError("components must be aligned with damage_intelligence_blocks")

    # Group findings by explicitly established component; preserve order.
    by_component: dict[str, list[tuple[int, dict]]] = {}
    ungrouped: list[tuple[int, dict]] = []
    for idx, (block, comp) in enumerate(zip(blocks, comps)):
        if comp is not None and str(comp).strip():
            by_component.setdefault(str(comp).strip(), []).append((idx, block))
        else:
            ungrouped.append((idx, block))

    estimates = []
    dedup_limitations = []

    # One estimate per distinct established component (no double counting).
    for comp in by_component:
        group = by_component[comp]
        if len(group) > 1:
            dedup_limitations.append(
                f"Multiple findings mapped to component '{comp}' were collapsed "
                f"into a single estimate to avoid double counting."
            )
        # Highest severity wins for the collapsed component.
        _, selected_block = max(group, key=lambda item: _severity_key(item[1]))
        estimates.append(
            _estimate_for_block(
                selected_block,
                component=comp,
                vehicle=tvehicle,
                repair_or_replacement=repair_or_replacement,
                records=records,
                labour_assumption=labour_assumption,
                tax_assumption=tax_assumption,
                eligibility_kwargs=eligibility_kwargs,
                now=now,
                extra_limitations=dedup_limitations if len(group) > 1 else [],
            )
        )

    # Findings without established component identity: separate estimates +
    # disclosed limitation.
    if ungrouped:
        agg_limitation = (
            "Cross-finding aggregation is not performed because component identity "
            "is not established for some findings; they are reported separately."
        )
    else:
        agg_limitation = None
    for _, block in ungrouped:
        estimates.append(
            _estimate_for_block(
                block,
                component=None,
                vehicle=tvehicle,
                repair_or_replacement=repair_or_replacement,
                records=records,
                labour_assumption=labour_assumption,
                tax_assumption=tax_assumption,
                eligibility_kwargs=eligibility_kwargs,
                now=now,
                extra_limitations=[agg_limitation] if agg_limitation is not None else [],
            )
        )

    return estimates


def _severity_key(block: dict) -> int:
    severity = block.get("severity") if isinstance(block.get("severity"), dict) else {}
    try:
        level = SeverityLevel(severity.get("level")) if isinstance(severity.get("level"), str) else (
            SeverityLevel.INSUFFICIENT_EVIDENCE
        )
    except ValueError:
        return _SEVERITY_RANK[SeverityLevel.INSUFFICIENT_EVIDENCE]
    return _SEVERITY_RANK.get(level, _SEVERITY_RANK[SeverityLevel.INSUFFICIENT_EVIDENCE])


def _estimate_for_block(
    block: dict,
    *,
    component: str | None,
    vehicle: RepairTargetVehicle | None,
    repair_or_replacement: str | None,
    records,
    labour_assumption,
    tax_assumption,
    eligibility_kwargs,
    now,
    extra_limitations: list[str],
):
    canonical, severity = adapt_damage_block_to_estimator_inputs(block)
    estimate = derive_indicative_estimate(
        canonical_category=canonical,
        severity=severity,
        component=component,
        vehicle=vehicle if vehicle is not None else {},
        repair_or_replacement=repair_or_replacement,
        records=records,
        labour_assumption=labour_assumption,
        tax_assumption=tax_assumption,
        eligibility_kwargs=eligibility_kwargs,
        now=now,
    )
    if extra_limitations:
        merged = list(estimate.limitations)
        for lim in extra_limitations:
            if lim not in merged:
                merged.append(lim)
        estimate.limitations = merged
    return estimate
