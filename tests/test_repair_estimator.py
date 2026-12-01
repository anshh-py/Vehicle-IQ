"""Tests for the deterministic indicative repair-cost estimator.

All price figures here are synthetic test placeholders. They are not market
evidence or verified quotations. The estimator output is an `indicative_estimate`
and must never be treated as a verified market price.
"""

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.damage.canonical import CanonicalDamageType
from app.damage.severity import SeverityBasis, SeverityLevel, SeverityAssessment, assess_severity
from app.damage.repair_estimator import (
    IndicativeRepairEstimate,
    LabourAssumptionConfig,
    TaxConfig,
    derive_indicative_estimate,
)
from app.pricing.repair_prices import (
    REPAIR_PRICE_SOURCE_REGISTRY,
    RepairCostType,
    RepairPriceObservation,
    RepairPriceSourceDefinition,
    RepairTargetVehicle,
)

NOW = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)

TEST_VERIFIED_SOURCE = RepairPriceSourceDefinition(
    name="test_estimator_source",
    source_type="dataset",
    reference=None,
    verified=True,
    licensing_status="approved_for_test",
    automated_access_permitted=True,
    provides=frozenset(
        {RepairCostType.PART, RepairCostType.LABOUR, RepairCostType.PART_AND_LABOUR}
    ),
    region="India",
    notes="Test-only verified source. Not production evidence.",
)
TEST_REGISTRY = {**REPAIR_PRICE_SOURCE_REGISTRY, TEST_VERIFIED_SOURCE.name: TEST_VERIFIED_SOURCE}
ELIGIBILITY_KWARGS = {"source_registry": TEST_REGISTRY, "now": NOW}


def _part_record(**overrides):
    values = {
        "id": "part-1",
        "source_name": TEST_VERIFIED_SOURCE.name,
        "source_reference": "oem-row-1",
        "observed_at": "2026-09-01",
        "currency": "INR",
        "vehicle": {"make": "Maruti Suzuki", "model": "Swift", "variant": "VXI", "year_start": 2020, "year_end": 2024},
        "item_description": "front bumper - OEM part",
        "cost_type": "part",
        "low_price_inr": "2150.00",
        "high_price_inr": "2185.00",
        "region": "India",
        "parts_origin": "oem",
        "evidence_quality": "official_price_list",
        "evidence_class": "catalogue_mrp",
        "verified": True,
        "provenance": {"catalogue_url": "https://example.com/catalogue/bumper"},
    }
    values.update(overrides)
    return values


def _labour_record(**overrides):
    values = {
        "id": "labour-1",
        "source_name": TEST_VERIFIED_SOURCE.name,
        "source_reference": "labour-row-1",
        "observed_at": "2026-09-01",
        "currency": "INR",
        "vehicle": {"make": "Maruti Suzuki", "model": "Swift", "variant": "VXI", "year_start": 2020, "year_end": 2024},
        "item_description": "bumper replacement labour",
        "cost_type": "labour",
        "low_price_inr": "1600.00",
        "high_price_inr": "4800.00",
        "region": "India",
        "evidence_quality": "verified_invoice",
        "evidence_class": "workshop_quote",
        "quote_issued_on": "2026-09-01",
        "valid_until": "2026-12-31",
        "city": "Jaipur, Rajasthan",
        "verified": True,
    }
    values.update(overrides)
    return values


def _combined_record(**overrides):
    values = {
        "id": "combined-1",
        "source_name": TEST_VERIFIED_SOURCE.name,
        "source_reference": "combined-row-1",
        "observed_at": "2026-09-01",
        "currency": "INR",
        "vehicle": {"make": "Maruti Suzuki", "model": "Swift", "variant": "VXI", "year_start": 2020, "year_end": 2024},
        "item_description": "front bumper replacement - parts + labour",
        "cost_type": "part_and_labour",
        "low_price_inr": "3500.00",
        "high_price_inr": "6500.00",
        "region": "India",
        "evidence_quality": "verified_invoice",
        "evidence_class": "workshop_quote",
        "quote_issued_on": "2026-09-01",
        "valid_until": "2026-12-31",
        "city": "Jaipur, Rajasthan",
        "verified": True,
        "line_items": [
            {"kind": "part", "description": "front bumper", "amount_inr": "2150.00", "quantity": "1", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "1600.00", "quantity": "1", "component": "front_bumper"},
        ],
    }
    values.update(overrides)
    return values


VEHICLE = RepairTargetVehicle(make="Maruti Suzuki", model="Swift", variant="VXI", year=2022)


def _severity(canonical=CanonicalDamageType.CRACK):
    return assess_severity(canonical, box=(10, 10, 200, 200), image_width=1000, image_height=800)


def _kwargs(**overrides):
    """Base kwargs merged with per-test overrides (avoids duplicate keys)."""
    kwargs = {
        "canonical_category": CanonicalDamageType.CRACK,
        "severity": _severity(),
        "component": "front_bumper",
        "vehicle": VEHICLE,
        "repair_or_replacement": "replacement",
        "labour_assumption": LabourAssumptionConfig(enabled=True),
        "tax_assumption": TaxConfig(),
        "eligibility_kwargs": ELIGIBILITY_KWARGS,
        "now": NOW,
    }
    kwargs.update(overrides)
    return kwargs


def test_valid_complete_indicative_estimate():
    est = derive_indicative_estimate(**_kwargs(records=[_part_record(), _labour_record()]))
    assert isinstance(est, IndicativeRepairEstimate)
    assert est.estimate_type == "indicative_estimate"
    assert est.currency == "INR"
    assert est.estimate_status == "available"
    assert est.total_complete is True
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2185.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("4800.00"))
    tax_low = Decimal("2150") * Decimal("0.28") + Decimal("1600") * Decimal("0.18")
    tax_high = Decimal("2185") * Decimal("0.28") + Decimal("4800") * Decimal("0.18")
    assert est.tax_range == (tax_low.quantize(Decimal("0.01")), tax_high.quantize(Decimal("0.01")))
    assert est.total_cost_range[0] == est.parts_cost_range[0] + est.labour_cost_range[0] + est.tax_range[0]
    assert est.total_cost_range[1] == est.parts_cost_range[1] + est.labour_cost_range[1] + est.tax_range[1]
    assert "https://example.com/catalogue/bumper" in est.evidence_references
    assert not est.requires_professional_inspection


def test_parts_only_evidence_no_labour_assumption():
    est = derive_indicative_estimate(**_kwargs(labour_assumption=None, records=[_part_record()]))
    assert est.parts_cost_range is not None
    assert est.labour_cost_range is None
    assert est.estimate_status == "partial"
    assert est.total_complete is False
    assert any("parts_cost_from" in lim for lim in est.limitations)
    assert any("labour_unavailable" in lim for lim in est.limitations)


def test_provisional_labour_assumption_used_when_no_evidence():
    est = derive_indicative_estimate(
        **_kwargs(
            records=[_part_record()],
            labour_assumption=LabourAssumptionConfig(
                hourly_rate_inr_low=Decimal("800"),
                hourly_rate_inr_high=Decimal("1200"),
                hours_low=Decimal("2"),
                hours_high=Decimal("4"),
                enabled=True,
            ),
        )
    )
    assert est.labour_cost_range == (Decimal("1600"), Decimal("4800"))
    assert any("Provisional labour assumption" in a for a in est.assumptions)
    assert est.confidence_label == "low"


def test_missing_tax_configuration_does_not_invent_zero():
    est = derive_indicative_estimate(
        **_kwargs(tax_assumption=None, records=[_part_record(), _labour_record()])
    )
    assert est.tax_range is None
    assert any("tax_unavailable" in lim for lim in est.limitations)
    assert est.total_complete is False
    assert est.total_cost_range is not None


def test_ineligible_oem_record_is_skipped_not_substituted():
    # Eligible registry not supplied -> records are source_unverified -> skipped.
    est = derive_indicative_estimate(**_kwargs(records=[_part_record()], eligibility_kwargs={"now": NOW}))
    assert est.parts_cost_range is None
    assert any("ineligible" in lim for lim in est.limitations)


def test_unknown_component_returns_unavailable():
    est = derive_indicative_estimate(**_kwargs(component=None))
    assert est.estimate_status == "unavailable"
    assert est.confidence_label == "unavailable"
    assert est.parts_cost_range is None
    assert est.total_cost_range is None
    assert any("component_identity_missing" in lim for lim in est.limitations)


def test_unknown_vehicle_returns_unavailable():
    est = derive_indicative_estimate(**_kwargs(vehicle={"make": "", "model": ""}))
    assert est.estimate_status == "unavailable"
    assert any("vehicle_unknown" in lim for lim in est.limitations)


def test_unknown_damage_category_returns_unavailable():
    est = derive_indicative_estimate(**_kwargs(canonical_category=CanonicalDamageType.UNKNOWN))
    assert est.estimate_status == "unavailable"
    assert any("unknown_damage_category" in lim for lim in est.limitations)


def test_insufficient_severity_evidence_returns_unavailable():
    sev = SeverityAssessment(
        severity=SeverityLevel.INSUFFICIENT_EVIDENCE,
        basis=SeverityBasis.INSUFFICIENT_EVIDENCE,
        rule_ids=("R-UNKNOWN",),
        canonical=CanonicalDamageType.UNKNOWN,
        raw_label="weird",
        provider_name="",
        occupancy=None,
        explanation="",
    )
    est = derive_indicative_estimate(**_kwargs(severity=sev))
    assert est.estimate_status == "unavailable"
    assert any("insufficient_severity_evidence" in lim for lim in est.limitations)


def test_missing_repair_vs_replacement_returns_unavailable():
    est = derive_indicative_estimate(**_kwargs(repair_or_replacement=None))
    assert est.estimate_status == "unavailable"
    assert any("repair_vs_replacement_unset" in lim for lim in est.limitations)


def test_duplicate_component_findings_not_double_counted():
    est = derive_indicative_estimate(**_kwargs(records=[_part_record(), _part_record()]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2185.00"))
    assert any("Duplicate" in lim for lim in est.limitations)


def test_severe_damage_requires_professional_inspection():
    sev = SeverityAssessment(
        severity=SeverityLevel.SEVERE,
        basis=SeverityBasis.CATEGORY_FLOOR,
        rule_ids=("R-SEVERE",),
        canonical=CanonicalDamageType.CRACK,
        raw_label="crack",
        provider_name="",
        occupancy=None,
        explanation="",
    )
    est = derive_indicative_estimate(**_kwargs(severity=sev))
    assert est.estimate_status == "unavailable"
    assert est.requires_professional_inspection is True


def test_invalid_and_missing_inputs():
    with pytest.raises(Exception):
        derive_indicative_estimate(
            canonical_category=CanonicalDamageType.CRACK,
            severity=None,
            component="front_bumper",
            vehicle=VEHICLE,
            repair_or_replacement="replacement",
        )


def test_deterministic_repeated_output():
    args = _kwargs(records=[_part_record(), _labour_record()])
    assert derive_indicative_estimate(**args).model_dump() == derive_indicative_estimate(**args).model_dump()


def test_correct_low_high_range_arithmetic():
    est = derive_indicative_estimate(**_kwargs(records=[_part_record(), _labour_record()]))
    total = est.parts_cost_range[0] + est.labour_cost_range[0] + est.tax_range[0]
    assert est.total_cost_range[0] == total
    assert est.total_cost_range[0] <= est.total_cost_range[1]


def test_no_mutation_of_input_objects():
    part = _part_record()
    labour = _labour_record()
    labour_cfg = LabourAssumptionConfig(enabled=True)
    before_part = dict(part)
    before_labour = dict(labour)
    derive_indicative_estimate(**_kwargs(records=[part, labour], labour_assumption=labour_cfg))
    assert part == before_part
    assert labour == before_labour


_COMBINED_EXCLUSION_REASONS = (
    "combined_record_no_line_item_split",
    "combined_record_incomplete_category_coverage",
    "combined_record_line_items_not_reconciliated",
)


def test_combined_record_with_valid_separate_line_items_is_allocated():
    # A PART_AND_LABOUR record with a reconcilable part+labour line-item split
    # is allocated from its line items, never from the full combined envelope.
    est = derive_indicative_estimate(**_kwargs(records=[_combined_record()]))
    assert est.estimate_status == "available"
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2150.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("1600.00"))
    assert not any(
        reason in lim for lim in est.limitations for reason in _COMBINED_EXCLUSION_REASONS
    )


def test_combined_record_with_no_line_items_excluded():
    # Labour assumption disabled so the excluded combined record's absence is not
    # masked by a provisional labour fill-in.
    est = derive_indicative_estimate(
        **_kwargs(records=[_combined_record(line_items=[])], labour_assumption=None)
    )
    # The combined record cannot be split and must not contribute to either range.
    assert est.parts_cost_range is None
    assert est.labour_cost_range is None
    assert any("combined_record_no_line_item_split" in lim for lim in est.limitations)


def test_combined_record_with_only_one_cost_category_excluded():
    # Part line reconciles with the envelope (5000 within [3500, 6500]) but no
    # labour line is present, so the split is unproven and must be excluded.
    rec = _combined_record(
        line_items=[
            {"kind": "part", "description": "front bumper", "amount_inr": "5000.00", "quantity": "1", "component": "front_bumper"},
        ]
    )
    est = derive_indicative_estimate(**_kwargs(records=[rec], labour_assumption=None))
    assert est.parts_cost_range is None
    assert est.labour_cost_range is None
    assert any("combined_record_incomplete_category_coverage" in lim for lim in est.limitations)


def test_combined_record_non_reconciled_line_items_excluded():
    rec = _combined_record(
        line_items=[
            {"kind": "part", "description": "front bumper", "amount_inr": "9999.00", "quantity": "1", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "9999.00", "quantity": "1", "component": "front_bumper"},
        ]
    )
    est = derive_indicative_estimate(
        **_kwargs(records=[rec], labour_assumption=None)
    )
    assert est.parts_cost_range is None
    assert est.labour_cost_range is None
    assert any(
        "combined_record_line_items_not_reconciliated" in lim for lim in est.limitations
    )


def test_duplicate_combined_records_skipped():
    rec = _combined_record()
    est = derive_indicative_estimate(**_kwargs(records=[rec, rec]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2150.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("1600.00"))
    assert any("Duplicate" in lim for lim in est.limitations)


def test_combined_record_does_not_inflate_both_parts_and_labour():
    # The combined record must contribute its part portion to parts and its
    # labour portion to labour — never the full combined envelope to both.
    est = derive_indicative_estimate(**_kwargs(records=[_combined_record()]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2150.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("1600.00"))
    # Total = parts + labour + tax on those allocated bases (not two copies of
    # the combined envelope).
    base = Decimal("2150.00") + Decimal("1600.00")
    assert est.total_cost_range[0] >= base
    assert est.total_cost_range[0] < Decimal("3500.00") * 2


def test_separate_part_and_labour_records_still_work():
    est = derive_indicative_estimate(**_kwargs(records=[_part_record(), _labour_record()]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2185.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("4800.00"))
    assert est.estimate_status == "available"


# --------------------------------------------------------------------------- #
# M-B.21 — line-item pricing contract: amount_inr is a per-unit price, so the
# extended line amount used in combined-record reconciliation/allocation is
# amount_inr * quantity.
# --------------------------------------------------------------------------- #

def test_combined_record_quantity_extended_amounts_allocated():
    # Parts line: ₹1075/unit × 2 = ₹2150; labour line: ₹1600 × 1 = ₹1600.
    # The envelope [3500, 6500] reconciles with the extended total 3750.
    rec = _combined_record(
        line_items=[
            {"kind": "part", "description": "front bumper", "amount_inr": "1075.00", "quantity": "2", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "1600.00", "quantity": "1", "component": "front_bumper"},
        ]
    )
    est = derive_indicative_estimate(**_kwargs(records=[rec]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2150.00"))
    assert est.labour_cost_range == (Decimal("1600.00"), Decimal("1600.00"))
    assert not any(
        reason in lim for lim in est.limitations for reason in _COMBINED_EXCLUSION_REASONS
    )


def test_combined_record_double_counting_prevented_with_quantity():
    # The parts line extended amount (2150) must appear exactly once (in parts),
    # never also re-multiplied or duplicated into labour.
    rec = _combined_record(
        line_items=[
            {"kind": "part", "description": "front bumper", "amount_inr": "1075.00", "quantity": "2", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "1600.00", "quantity": "1", "component": "front_bumper"},
        ]
    )
    est = derive_indicative_estimate(**_kwargs(records=[rec]))
    assert est.parts_cost_range[0] == Decimal("2150.00")
    assert est.parts_cost_range[0] != Decimal("2150.00") * Decimal("2")
    assert est.labour_cost_range[0] == Decimal("1600.00")
    base = est.parts_cost_range[0] + est.labour_cost_range[0]
    assert est.total_cost_range[0] >= base
    assert est.total_cost_range[0] < Decimal("3500.00") * 2


def test_combined_record_fractional_quantity_allocated():
    # Parts: ₹200/unit × 0.5 = ₹100; labour: ₹1500 × 1 = ₹1500. EXT 1600.
    rec = _combined_record(
        low_price_inr="1600.00", high_price_inr="1600.00",
        line_items=[
            {"kind": "part", "description": "paint", "amount_inr": "200.00", "quantity": "0.5", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "1500.00", "quantity": "1", "component": "front_bumper"},
        ],
    )
    est = derive_indicative_estimate(**_kwargs(records=[rec]))
    assert est.parts_cost_range == (Decimal("100.00"), Decimal("100.00"))
    assert est.labour_cost_range == (Decimal("1500.00"), Decimal("1500.00"))


def test_combined_record_reconciliation_uses_extended_amounts():
    # A per-unit price of 1075 × 2 = 2150 reconciles with a 2150 part envelope;
    # the per-unit price alone (1075) would not. This proves allocation uses the
    # extended (quantity-aware) amount.
    rec = _combined_record(
        low_price_inr="3750.00", high_price_inr="3750.00",
        line_items=[
            {"kind": "part", "description": "front bumper", "amount_inr": "1075.00", "quantity": "2", "component": "front_bumper"},
            {"kind": "labour", "description": "bumper fitting", "amount_inr": "1600.00", "quantity": "1", "component": "front_bumper"},
        ],
    )
    est = derive_indicative_estimate(**_kwargs(records=[rec]))
    assert est.parts_cost_range == (Decimal("2150.00"), Decimal("2150.00"))
    assert not any(
        "combined_record_line_items_not_reconciliated" in lim for lim in est.limitations
    )
