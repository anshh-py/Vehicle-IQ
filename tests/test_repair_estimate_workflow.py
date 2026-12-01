"""Tests for the M-B.17 API integration orchestration layer.

The workflow adapter converts damage-intelligence blocks into estimator inputs
and produces additive ``indicative_repair_estimate`` results. No source
verification or eligibility policy is changed here.
"""

from datetime import datetime, timezone

from app.damage.repair_estimate_workflow import (
    adapt_damage_block_to_estimator_inputs,
    build_indicative_repair_estimates,
)
from app.damage.canonical import CanonicalDamageType
from app.damage.severity import SeverityLevel

NOW = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)


def _block(canonical="dent", severity="minor", basis="category_floor", rule_ids=("R-CAT-FLOOR-LOW",)):
    return {
        "canonical_category": canonical,
        "known_category": True,
        "severity": {"level": severity, "basis": basis, "rule_ids": list(rule_ids)},
        "original_label": "dent",
        "provider_model": "test_provider",
    }


def _vehicle():
    return {"make": "Maruti Suzuki", "model": "Swift", "variant": "VXI", "year": 2022}


def test_adapter_maps_block_to_typed_inputs():
    canonical, severity = adapt_damage_block_to_estimator_inputs(_block())
    assert canonical is CanonicalDamageType.DENT
    assert severity.severity is SeverityLevel.MINOR


def test_adapter_unknown_category_maps_to_unknown():
    canonical, severity = adapt_damage_block_to_estimator_inputs(_block(canonical="not_a_category"))
    assert canonical is CanonicalDamageType.UNKNOWN
    assert severity.severity is SeverityLevel.INSUFFICIENT_EVIDENCE


def test_adapter_missing_severity_is_insufficient():
    block = _block()
    block.pop("severity")
    canonical, severity = adapt_damage_block_to_estimator_inputs(block)
    assert severity.severity is SeverityLevel.INSUFFICIENT_EVIDENCE


def test_missing_component_yields_unavailable_reason():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block()],
        vehicle=_vehicle(),
        components=[None],
        repair_or_replacement="repair",
        now=NOW,
    )
    assert len(estimates) == 1
    assert estimates[0].estimate_status == "unavailable"
    assert "component_identity_missing" in estimates[0].limitations


def test_missing_repair_decision_yields_unavailable_reason():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block()],
        vehicle=_vehicle(),
        components=["front_bumper"],
        repair_or_replacement=None,
        now=NOW,
    )
    assert len(estimates) == 1
    assert estimates[0].estimate_status == "unavailable"
    assert "repair_vs_replacement_unset" in estimates[0].limitations


def test_unknown_vehicle_yields_unavailable():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block()],
        vehicle=None,
        components=["front_bumper"],
        repair_or_replacement="repair",
        now=NOW,
    )
    assert len(estimates) == 1
    assert estimates[0].estimate_status == "unavailable"
    assert "vehicle_unknown" in estimates[0].limitations


def test_multiple_findings_distinct_components_separate_estimates():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block(), _block(canonical="scratch")],
        vehicle=_vehicle(),
        components=["front_bumper", "rear_bumper"],
        repair_or_replacement="repair",
        now=NOW,
    )
    assert len(estimates) == 2


def test_duplicate_confirmed_component_is_deduplicated():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block(), _block(severity="moderate", basis="occupancy_extension", rule_ids=("R-OCC-RAISE-MODERATE",))],
        vehicle=_vehicle(),
        components=["front_bumper", "front_bumper"],
        repair_or_replacement="repair",
        now=NOW,
    )
    # Same confirmed component: collapsed into one estimate.
    assert len(estimates) == 1


def test_same_category_different_components_not_merged():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block(), _block()],
        vehicle=_vehicle(),
        components=["front_bumper", "rear_bumper"],
        repair_or_replacement="repair",
        now=NOW,
    )
    # Same damage category but different components: separate estimates.
    assert len(estimates) == 2


def test_ungrouped_findings_reported_separately_with_limitation():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block(), _block()],
        vehicle=_vehicle(),
        components=[None, None],
        repair_or_replacement="repair",
        now=NOW,
    )
    # No established component: kept separate.
    assert len(estimates) == 2
    assert any(
        any("Cross-finding aggregation is not performed" in lim for lim in e.limitations)
        for e in estimates
    )


def test_component_alignment_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        build_indicative_repair_estimates(
            damage_intelligence_blocks=[_block(), _block()],
            vehicle=_vehicle(),
            components=["front_bumper"],
            repair_or_replacement="repair",
            now=NOW,
        )


def test_output_serializes_and_is_labelled_indicative():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block()],
        vehicle=_vehicle(),
        components=["front_bumper"],
        repair_or_replacement="repair",
        now=NOW,
    )
    dumped = estimates[0].model_dump(mode="json")
    assert dumped["estimate_type"] == "indicative_estimate"
    assert dumped["currency"] == "INR"


def test_estimates_never_represent_unavailable_as_zero():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[_block()],
        vehicle=_vehicle(),
        components=[None],
        repair_or_replacement="repair",
        now=NOW,
    )
    assert estimates[0].total_cost_range is None
    assert estimates[0].parts_cost_range is None


def test_empty_damage_findings_produce_no_estimates():
    estimates = build_indicative_repair_estimates(
        damage_intelligence_blocks=[],
        vehicle=_vehicle(),
        components=[],
        repair_or_replacement="repair",
        now=NOW,
    )
    assert estimates == []
