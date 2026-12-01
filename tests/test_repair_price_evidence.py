"""Tests for the minimal repair-price evidence foundation.

All price figures below are synthetic test placeholders only. They are not
market evidence, verified quotations, or repair-cost estimates. The evidence
contract treats them as opaque data and never calculates a repair cost.
"""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.pricing.repair_prices import (
    DEFAULT_REPAIR_PRICE_MAX_AGE,
    REPAIR_PRICE_SOURCE_REGISTRY,
    ConsentStatus,
    RepairCostType,
    RepairEvidenceClass,
    RepairEvidenceQuality,
    RepairLineItem,
    RepairPriceObservation,
    RepairPriceSourceDefinition,
    RepairTargetVehicle,
    evaluate_repair_price_eligibility,
    get_repair_price_source,
    get_usable_repair_price_sources,
    is_verified_repair_price_source,
    repair_line_item_total,
)

NOW = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)
TODAY = NOW.date()

# A verified source used only inside tests to exercise the positive eligibility
# path. It never enters the production registry and is not real evidence.
TEST_VERIFIED_SOURCE = RepairPriceSourceDefinition(
    name="test_verified_source",
    source_type="dataset",
    reference=None,
    verified=True,
    licensing_status="approved_for_test",
    automated_access_permitted=True,
    provides=frozenset({RepairCostType.PART, RepairCostType.LABOUR}),
    region="India",
    notes="Test-only verified source. Not production evidence.",
)
TEST_REGISTRY = {**REPAIR_PRICE_SOURCE_REGISTRY, TEST_VERIFIED_SOURCE.name: TEST_VERIFIED_SOURCE}


def record(**overrides):
    values = {
        "id": "rec-1",
        "source_name": TEST_VERIFIED_SOURCE.name,
        "source_reference": "test-row-1",
        "observed_at": "2026-09-01",
        "currency": "INR",
        "vehicle": {"make": "Hyundai", "model": "i10", "variant": "Sportz", "year_start": 2014, "year_end": 2018},
        "item_description": "front bumper replacement - part",
        "cost_type": "part",
        "low_price_inr": "5000.00",
        "high_price_inr": "8000.00",
        "region": "Pune, Maharashtra",
        "parts_origin": "oem",
        "assumptions": ["OEM part", "independent workshop labour excluded"],
        "evidence_quality": "verified_invoice",
        "verified": True,
    }
    values.update(overrides)
    return values


TARGET = RepairTargetVehicle(make="Hyundai", model="i10", variant="Sportz", year=2016)


def describe(_dict):
    return {k: v for k, v in _dict.items()}


def test_valid_record_accepts_validation():
    obs = RepairPriceObservation.model_validate(record())
    assert obs.currency == "INR"
    assert obs.cost_type == RepairCostType.PART
    assert obs.evidence_quality == RepairEvidenceQuality.VERIFIED_INVOICE
    assert obs.verified is True


def test_missing_price_is_rejected_never_zero():
    # Omitted prices -> validation error.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(low_price_inr=None))
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(high_price_inr=None))
    # Zero price is rejected, not treated as unavailable.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(low_price_inr="0.00"))
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(high_price_inr="0.00"))


def test_negative_price_is_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(low_price_inr="-1.00"))


def test_low_price_exceeding_high_is_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(low_price_inr="9000.00", high_price_inr="5000.00"))


def test_unsupported_currency_is_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(currency="USD"))


def test_incoherent_year_range_is_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(vehicle={"make": "H", "model": "M", "year_start": 2020, "year_end": 2015}))
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(vehicle={"make": "H", "model": "M", "year_start": 2020}))


def test_invalid_date_is_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(observed_at="not-a-date"))


def test_serialization_round_trip():
    obs = RepairPriceObservation.model_validate(record())
    dumped = obs.model_dump_json()
    restored = RepairPriceObservation.model_validate_json(dumped)
    assert restored == obs


def test_eligible_when_verified_recent_in_scope():
    result = evaluate_repair_price_eligibility(
        record(), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True
    assert result["reasons"] == []


def test_unverified_source_rejects():
    # Use a registered but unverified production source.
    result = evaluate_repair_price_eligibility(
        record(source_name="manufacturer_service_centre"),
        target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=REPAIR_PRICE_SOURCE_REGISTRY,
    )
    assert result["eligible"] is False
    assert "source_unverified" in result["reasons"]


def test_unknown_source_rejects():
    result = evaluate_repair_price_eligibility(
        record(source_name="no_such_source"), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "unknown_source" in result["reasons"]


def test_unverified_record_rejects():
    result = evaluate_repair_price_eligibility(
        record(verified=False), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "record_unverified" in result["reasons"]


def test_stale_observation_rejects():
    old_observed = (TODAY - timedelta(days=DEFAULT_REPAIR_PRICE_MAX_AGE.days + 1)).isoformat()
    result = evaluate_repair_price_eligibility(
        record(observed_at=old_observed), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "stale_observation" in result["reasons"]


def test_future_observation_rejects():
    future = (TODAY + timedelta(days=1)).isoformat()
    result = evaluate_repair_price_eligibility(
        record(observed_at=future), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "future_observation_date" in result["reasons"]


def test_insufficient_evidence_quality_rejects():
    result = evaluate_repair_price_eligibility(
        record(evidence_quality="source_reported"), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "insufficient_evidence_quality" in result["reasons"]


def test_make_mismatch_rejects():
    result = evaluate_repair_price_eligibility(
        record(vehicle={"make": "Toyota", "model": "i10", "variant": "Sportz", "year_start": 2014, "year_end": 2018}),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "make_mismatch" in result["reasons"]


def test_model_mismatch_rejects():
    result = evaluate_repair_price_eligibility(
        record(vehicle={"make": "Hyundai", "model": "Creta", "variant": "Sportz", "year_start": 2014, "year_end": 2018}),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "model_mismatch" in result["reasons"]


def test_variant_not_specified_is_not_silent_exact_match():
    # Omitted variant on the record must not be treated as an exact match.
    result = evaluate_repair_price_eligibility(
        record(vehicle={"make": "Hyundai", "model": "i10", "year_start": 2014, "year_end": 2018}),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "variant_not_specified" in result["reasons"]


def test_year_range_not_specified_is_not_silent_exact_match():
    result = evaluate_repair_price_eligibility(
        record(vehicle={"make": "Hyundai", "model": "i10", "variant": "Sportz"}),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "year_range_not_specified" in result["reasons"]


def test_year_out_of_range_rejects():
    result = evaluate_repair_price_eligibility(
        record(vehicle={"make": "Hyundai", "model": "i10", "variant": "Sportz", "year_start": 2018, "year_end": 2020}),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "year_out_of_range" in result["reasons"]


def test_region_mismatch_rejects():
    result = evaluate_repair_price_eligibility(
        record(region="Delhi, Delhi"), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "region_mismatch" in result["reasons"]


def test_nationwide_region_covers_target():
    result = evaluate_repair_price_eligibility(
        record(region="India"), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True


def test_cost_type_not_supported_by_source_rejects():
    labour_only_source = RepairPriceSourceDefinition(
        name="test_labour_only", source_type="rate_sheet", reference=None,
        verified=True, licensing_status="approved_for_test",
        automated_access_permitted=True, provides=frozenset({RepairCostType.LABOUR}),
        region="India", notes="Test-only.",
    )
    registry = {**TEST_REGISTRY, labour_only_source.name: labour_only_source}
    result = evaluate_repair_price_eligibility(
        record(source_name=labour_only_source.name), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=registry,
    )
    assert result["eligible"] is False
    assert "cost_type_not_supported_by_source" in result["reasons"]


def test_registry_starts_empty_of_usable_sources():
    # No source is verified yet, so the usable registry is empty.
    assert get_usable_repair_price_sources() == []
    assert is_verified_repair_price_source("manufacturer_service_centre") is False
    assert get_repair_price_source("manufacturer_service_centre") is not None
    assert get_repair_price_source("missing") is None


def test_deterministic_reasons_are_stable_and_listed():
    result1 = evaluate_repair_price_eligibility(
        record(verified=False), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    result2 = evaluate_repair_price_eligibility(
        record(verified=False), target_vehicle=TARGET, target_region="Pune", now=NOW,
        source_registry=TEST_REGISTRY,
    )
    assert result1 == result2
    assert result1["eligible"] is False
    assert isinstance(result1["reasons"], list)


# --------------------------------------------------------------------------- #
# M-B.8 contract revision tests
# --------------------------------------------------------------------------- #


def test_evidence_class_catalogue_mrp_default_and_explicit():
    # Default (backward compatible) is catalogue_mrp.
    obs = RepairPriceObservation.model_validate(record())
    assert obs.evidence_class == RepairEvidenceClass.CATALOGUE_MRP
    # Explicit classes validate with their required companion fields.
    obs = RepairPriceObservation.model_validate(record(evidence_class="catalogue_mrp"))
    assert obs.evidence_class.value == "catalogue_mrp"
    obs = RepairPriceObservation.model_validate(
        record(
            evidence_class="workshop_quote", city="Pune",
            quote_issued_on="2026-08-01", valid_until="2027-06-30",
        )
    )
    assert obs.evidence_class.value == "workshop_quote"
    obs = RepairPriceObservation.model_validate(
        record(
            evidence_class="final_invoice", invoice_date="2026-09-15",
            consent_status="granted", consent_reference="opaque-ref",
        )
    )
    assert obs.evidence_class.value == "final_invoice"


def test_evidence_class_invalid_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(evidence_class="paywall"))


def test_line_items_validate_and_serialize():
    values = record(
        evidence_class="final_invoice",
        invoice_date="2026-09-15",
        consent_status="granted",
        consent_reference="opaque-ref",
        line_items=[
            {
                "kind": "part",
                "description": "front bumper cap",
                "amount_inr": "1200.00",
                "part_number": "71712M52R00",
                "quantity": "1",
                "component": "front bumper",
                "parts_origin": "oem",
            },
            {"kind": "labour", "description": "fitter labour", "amount_inr": "800.00"},
            {"kind": "tax", "description": "GST", "amount_inr": "200.00"},
        ],
    )
    obs = RepairPriceObservation.model_validate(values)
    assert len(obs.line_items) == 3
    assert obs.line_items[0].kind == "part"
    assert obs.line_items[0].part_number == "71712M52R00"
    dumped = obs.model_dump_json()
    assert RepairPriceObservation.model_validate_json(dumped) == obs


def test_line_item_invalid_amount_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(line_items=[{"kind": "part", "description": "x", "amount_inr": "0.00"}])
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(line_items=[{"kind": "part", "description": "x", "amount_inr": "-5.00"}])
        )


def test_line_item_invalid_quantity_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(line_items=[{"kind": "part", "description": "x", "amount_inr": "10.00", "quantity": "0"}])
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(line_items=[{"kind": "part", "description": "x", "amount_inr": "10.00", "quantity": "-1"}])
        )


def test_line_item_unknown_kind_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(line_items=[{"kind": "discount", "description": "x", "amount_inr": "1.00"}])
        )


def test_quote_validity_incoherent_dates_rejected():
    # valid_until before quote_issued_on -> rejected.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="workshop_quote", quote_issued_on="2026-09-01", valid_until="2026-08-01")
        )
    # invoice_date before quote_issued_on -> rejected.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", quote_issued_on="2026-09-01", invoice_date="2026-08-20")
        )


def test_expired_quote_rejected():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", city="Pune",
            quote_issued_on="2026-01-01", valid_until="2026-09-01",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "quote_expired" in result["reasons"]


def test_current_quote_not_rejected_for_expiry():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", city="Pune",
            quote_issued_on="2026-08-01", valid_until="2026-12-31",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "quote_expired" not in result["reasons"]


def test_final_invoice_without_consent_rejected():
    # Non-granted consent on a final invoice is rejected at model validation.
    for status in ("pending", "denied", "not_required"):
        with pytest.raises(ValidationError):
            RepairPriceObservation.model_validate(
                record(
                    evidence_class="final_invoice", invoice_date="2026-09-15",
                    consent_status=status,
                )
            )
    # Granted consent but missing reference is also rejected.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(
                evidence_class="final_invoice", invoice_date="2026-09-15",
                consent_status="granted",
            )
        )


def test_final_invoice_with_consent_passes_consent_check():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="final_invoice", invoice_date="2026-09-15",
            consent_status="granted", consent_reference="opaque-consent-abc",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "consent_not_granted" not in result["reasons"]
    assert "consent_reference_missing" not in result["reasons"]


def test_city_scoped_evidence_mismatch_rejected():
    # City-specific workshop quote must not be applied to a different city.
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", city="Pune", region="Pune, Maharashtra",
            quote_issued_on="2026-08-01", valid_until="2027-06-30",
        ),
        target_vehicle=TARGET, target_region="Mumbai", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "region_mismatch" in result["reasons"]


def test_city_scoped_evidence_match_passes():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", city="Pune", region="Pune, Maharashtra",
            quote_issued_on="2026-08-01", valid_until="2027-06-30",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "region_mismatch" not in result["reasons"]


def test_nationwide_catalogue_region_ignores_city_requirement():
    # Catalogue with no city and nationwide region still covers any target region.
    result = evaluate_repair_price_eligibility(
        record(region="India"),
        target_vehicle=TARGET, target_region="Bangalore", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True


def test_catalogue_mrp_caveat_not_installed_cost():
    result = evaluate_repair_price_eligibility(
        record(), target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "catalogue_mrp_is_not_installed_cost" in result.get("caveats", [])
    assert "parts_only_no_labour_coverage" in result.get("caveats", [])


def test_workshop_quote_has_no_installed_cost_caveat():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="part_and_labour",
            city="Pune", quote_issued_on="2026-08-01", valid_until="2027-06-30",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "catalogue_mrp_is_not_installed_cost" not in result.get("caveats", [])
    assert "parts_only_no_labour_coverage" not in result.get("caveats", [])


def test_source_and_record_verification_remain_separate():
    # Verified source + unverified record still rejected.
    result = evaluate_repair_price_eligibility(
        record(
            verified=False, evidence_class="final_invoice", consent_status="granted",
            consent_reference="opaque-consent-ref", invoice_date="2026-09-15",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "record_unverified" in result["reasons"]
    assert "consent_not_granted" not in result["reasons"]


def test_legacy_four_swift_records_still_load_unverified_ineligible():
    """Backward compatibility: the four captured Swift observations must still
    load, validate, stay unverified, and remain ineligible."""
    from pathlib import Path as _Path

    capture_path = _Path(__file__).resolve().parents[1] / "data" / "repair-pricing" / "maruti-swift-genuine-oem-part-mrp-catalogue-2026-12-01.json"
    import json as _json

    payload = _json.loads(capture_path.read_text(encoding="utf-8"))
    records = payload["records"]
    assert len(records) == 4
    for raw in records:
        obs = RepairPriceObservation.model_validate(raw)
        # Defaults applied, no fabricated fields.
        assert obs.evidence_class == RepairEvidenceClass.CATALOGUE_MRP
        assert obs.line_items == []
        assert obs.city is None
        assert obs.provenance is None
        assert obs.verified is False
        # Ineligible: source unverified and record unverified.
        result = evaluate_repair_price_eligibility(
            obs, target_vehicle={"make": "Maruti Suzuki", "model": "Swift"},
            target_region="India", now=NOW,
            source_registry=REPAIR_PRICE_SOURCE_REGISTRY,
        )
        assert result["eligible"] is False
        assert "source_unverified" in result["reasons"]
        assert "record_unverified" in result["reasons"]


def test_deterministic_reasons_stable_with_evidence_class():
    r1 = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="labour", city="Pune",
            quote_issued_on="2026-01-01", valid_until="2026-09-01",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    r2 = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="labour", city="Pune",
            quote_issued_on="2026-01-01", valid_until="2026-09-01",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert r1 == r2
    assert r1["eligible"] is False
    assert "quote_expired" in r1["reasons"]


# --------------------------------------------------------------------------- #
# M-B.8.2 correctness-fix regression tests
# --------------------------------------------------------------------------- #

def test_missing_evidence_class_cannot_misclassify_quote():
    # A record with quote date fields but no evidence_class must not silently
    # become catalogue_mrp; it is rejected at validation.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(valid_until="2027-01-01"))
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(quote_issued_on="2026-08-01"))


def test_invoice_requires_granted_consent_and_reference():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", invoice_date="2026-09-15", consent_status="pending")
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", invoice_date="2026-09-15", consent_status="denied")
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", invoice_date="2026-09-15", consent_status="not_required")
        )
    # Granted consent but missing reference -> rejected.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", invoice_date="2026-09-15", consent_status="granted")
        )
    # Blank reference -> rejected.
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(
                evidence_class="final_invoice", invoice_date="2026-09-15",
                consent_status="granted", consent_reference="   ",
            )
        )


def test_consent_reference_rejects_pii():
    # Phone number, registration plate, and email are rejected as consent refs.
    for pii in ("9123456789", "KA01AB1234", "user@example.com"):
        with pytest.raises(ValidationError):
            RepairPriceObservation.model_validate(
                record(
                    evidence_class="final_invoice", invoice_date="2026-09-15",
                    consent_status="granted", consent_reference=pii,
                )
            )


def test_workshop_quote_requires_dates():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(record(evidence_class="workshop_quote", city="Pune"))
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="workshop_quote", city="Pune", quote_issued_on="2026-08-01")
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="workshop_quote", city="Pune", valid_until="2027-01-01")
        )


def test_quote_incoherent_dates_rejected():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(
                evidence_class="workshop_quote", city="Pune",
                quote_issued_on="2026-08-01", valid_until="2026-07-01",
            )
        )


def test_final_invoice_requires_invoice_date():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(evidence_class="final_invoice", consent_status="granted", consent_reference="ref-1")
        )


def test_final_invoice_rejects_quote_validity_fields():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(
                evidence_class="final_invoice", invoice_date="2026-09-15",
                consent_status="granted", consent_reference="ref-1",
                valid_until="2027-01-01",
            )
        )
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(
                evidence_class="final_invoice", invoice_date="2026-09-15",
                consent_status="granted", consent_reference="ref-1",
                quote_issued_on="2026-08-01",
            )
        )


def test_catalogue_mrp_rejects_labour_tax_line_items():
    for kind in ("labour", "tax"):
        with pytest.raises(ValidationError):
            RepairPriceObservation.model_validate(
                record(
                    line_items=[
                        {"kind": kind, "description": "line", "amount_inr": "100.00"}
                    ]
                )
            )


def test_catalogue_mrp_accepts_part_line_items():
    obs = RepairPriceObservation.model_validate(
        record(
            line_items=[
                {"kind": "part", "description": "bumper", "amount_inr": "6000.00", "part_number": "P1"}
            ]
        )
    )
    assert obs.evidence_class == RepairEvidenceClass.CATALOGUE_MRP


def test_catalogue_mrp_rejects_invoice_consent_fields():
    with pytest.raises(ValidationError):
        RepairPriceObservation.model_validate(
            record(consent_status="granted", consent_reference="ref-1")
        )


def test_missing_workshop_city_fails_eligibility():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="labour",
            quote_issued_on="2026-08-01", valid_until="2027-06-30",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "city_not_specified" in result["reasons"]


def test_expired_quote_rejected():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="labour", city="Pune",
            quote_issued_on="2026-01-01", valid_until="2026-09-01",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is False
    assert "quote_expired" in result["reasons"]


def test_current_quote_with_city_eligible_if_otherwise_ok():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="workshop_quote", cost_type="labour", city="Pune",
            quote_issued_on="2026-08-01", valid_until="2027-06-30",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True


def test_invoice_with_consent_eligible_when_otherwise_ok():
    result = evaluate_repair_price_eligibility(
        record(
            evidence_class="final_invoice", invoice_date="2026-09-15",
            consent_status="granted", consent_reference="opaque-ref",
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True
    assert "consent_reference_missing" not in result["reasons"]


def test_catalogue_mrp_not_treated_as_installed():
    result = evaluate_repair_price_eligibility(
        record(),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True
    assert "catalogue_mrp_is_not_installed_cost" in result.get("caveats", [])


def test_parts_only_no_labour_coverage_caveat():
    result = evaluate_repair_price_eligibility(
        record(cost_type="part"),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert "parts_only_no_labour_coverage" in result.get("caveats", [])


def test_line_items_not_reconciliated_caveat():
    result = evaluate_repair_price_eligibility(
        record(
            low_price_inr="1000.00", high_price_inr="2000.00",
            line_items=[
                {"kind": "part", "description": "part", "amount_inr": "5000.00"}
            ],
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert result["eligible"] is True
    assert "line_items_not_reconciliated_with_envelope" in result.get("caveats", [])


def test_publisher_price_date_optional_and_distinct():
    obs = RepairPriceObservation.model_validate(record(publisher_price_date="2026-08-15"))
    assert obs.publisher_price_date == date(2026, 8, 15)
    assert obs.observed_at == date(2026, 9, 1)
    # Legacy records without it keep observed_at only.
    legacy = RepairPriceObservation.model_validate(record())
    assert legacy.publisher_price_date is None
    assert legacy.observed_at == date(2026, 9, 1)


# --------------------------------------------------------------------------- #
# M-B.21 — line-item pricing contract (amount_inr is a per-unit price; the
# extended line amount is amount_inr * quantity)
# --------------------------------------------------------------------------- #

def test_line_item_total_quantity_one_equals_amount():
    # Quantity defaults to 1: the extended amount equals the per-unit price.
    li = RepairLineItem(kind="part", description="front bumper", amount_inr=Decimal("2150.00"))
    assert li.quantity == Decimal("1")
    assert repair_line_item_total(li) == Decimal("2150.00")


def test_line_item_total_quantity_multiple_scales_by_quantity():
    li = RepairLineItem(
        kind="part", description="front bumper", amount_inr=Decimal("1200.00"),
        quantity=Decimal("3"),
    )
    assert repair_line_item_total(li) == Decimal("3600.00")
    assert repair_line_item_total(li) == Decimal("1200.00") * Decimal("3")


def test_line_item_total_fractional_quantity_is_supported():
    # Fractional quantities are allowed by the model (3 decimal places).
    li = RepairLineItem(
        kind="part", description="paint litre", amount_inr=Decimal("100.00"),
        quantity=Decimal("0.500"),
    )
    assert repair_line_item_total(li) == Decimal("50.00")


def test_line_item_total_accepts_dict():
    assert repair_line_item_total(
        {"kind": "part", "description": "clips", "amount_inr": "10.00", "quantity": "4"}
    ) == Decimal("40.00")


def test_line_item_total_decimal_precision_preserved():
    li = RepairLineItem(
        kind="part", description="paint", amount_inr=Decimal("1234.56"),
        quantity=Decimal("2"),
    )
    assert repair_line_item_total(li) == Decimal("2469.12")


def test_line_item_total_used_for_envelope_reconciliation():
    # A record whose line-item extended amount reconciles with its envelope has
    # NO reconciliation caveat; a mis-reconciled one does. With per-unit
    # semantics, quantity must be respected when checking reconciliation.
    ok = evaluate_repair_price_eligibility(
        record(
            low_price_inr="3600.00", high_price_inr="3600.00",
            line_items=[
                {"kind": "part", "description": "bumper", "amount_inr": "1200.00", "quantity": "3"}
            ],
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert ok["eligible"] is True
    assert "line_items_not_reconciliated_with_envelope" not in ok.get("caveats", [])

    # Same per-unit price but quantity 1 does NOT reconcile with the 3600 envelope.
    bad = evaluate_repair_price_eligibility(
        record(
            low_price_inr="3600.00", high_price_inr="3600.00",
            line_items=[
                {"kind": "part", "description": "bumper", "amount_inr": "1200.00", "quantity": "1"}
            ],
        ),
        target_vehicle=TARGET, target_region="Pune", now=NOW, source_registry=TEST_REGISTRY,
    )
    assert bad["eligible"] is True
    assert "line_items_not_reconciliated_with_envelope" in bad.get("caveats", [])
