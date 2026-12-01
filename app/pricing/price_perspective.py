"""Additive, buyer-facing price perspective builder.

This module assembles the **price perspective** section: seller asking price,
model-estimated vehicle price, indicative repair allowance, repair-adjusted
asking price, and a final indicative range. It is a pure function of the stored
assessment inputs and model output.

Contract:

* The model-estimated price is the actual stored research-model output; it is
  never hardcoded and never replaced with an invented figure. If it is missing
  or invalid, it is reported unavailable with a reason.
* ``repair_adjusted_asking_price = seller_asking_price - indicative_repair_allowance``
  is computed only when both inputs are present and the allowance is available.
* ``reference_price = average(repair_adjusted_asking_price, model_estimated_price)``
  is computed only when both are present.
* The final indicative range communicates the spread between the repair-adjusted
  asking price and the (rounded) model price, using buyer-friendly INR amounts.
* Severe / structural / safety-critical damage yields no allowance and therefore
  no misleading adjusted-asking or final range.
"""

from __future__ import annotations

from decimal import Decimal

from app.pricing.demo_repair import compute_demo_repair_allowance

ROUNDING_UNIT = Decimal("10000")


def _to_decimal(value) -> Decimal | None:
    if value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except Exception:
        return None
    return parsed if parsed.is_finite() else None


def _fmt(value: Decimal | None) -> str | None:
    return format(value, "f") if value is not None else None


def round_to_nearest(value: Decimal, unit: Decimal) -> Decimal:
    """Round a positive decimal to the nearest multiple of ``unit``."""
    if value <= 0:
        return value
    return (value / unit).to_integral_value() * unit


def build_price_perspective(
    *,
    seller_asking_price_inr,
    model_estimated_price_inr,
    demo_repair_allowance: dict[str, object] | None = None,
    valuation_withheld: bool = False,
) -> dict[str, object]:
    """Compute the buyer-facing price perspective from actual assessment inputs.

    Parameters
    ----------
    seller_asking_price_inr:
        The stored seller asking price (Decimal/int/str or ``None``).
    model_estimated_price_inr:
        The stored research-model estimate (Decimal/int/str or ``None``).
    demo_repair_allowance:
        Output of ``compute_demo_repair_allowance`` (or ``None``).
    """
    allowance = demo_repair_allowance or compute_demo_repair_allowance([])
    asking = _to_decimal(seller_asking_price_inr)
    model = _to_decimal(model_estimated_price_inr)

    result: dict[str, object] = {
        "seller_asking_price_inr": _fmt(asking),
        "model_estimated_price_inr": _fmt(model),
        "model_estimated_unavailable_reason": (
            None if model is not None else "model_estimate_missing_or_inference_failed"
        ),
        "demo_repair_allowance": allowance,
        "repair_adjusted_asking_price_inr": None,
        "repair_adjusted_unavailable_reason": None,
        "reference_price_inr": None,
        "final_indicative_range_inr": None,
        "final_indicative_range_label": None,
        # Canonical buyer-facing estimate: the midpoint of the repair-adjusted
        # asking price and the research-model estimate. It is preliminary and
        # indicative, never a verified market value or professional appraisal.
        "buyer_facing_estimate_inr": None,
        "buyer_facing_estimate_label": None,
        "valuation_status": "available_as_indicative",
        "limitations": [],
    }

    # --- Repair-adjusted asking price ------------------------------------
    allowance_status = allowance.get("status")
    representative = _to_decimal(allowance.get("representative_inr"))

    if asking is None:
        result["repair_adjusted_unavailable_reason"] = (
            "seller_asking_price_missing"
        )
    elif allowance_status != "available" or representative is None:
        if allowance_status == "unavailable":
            result["repair_adjusted_unavailable_reason"] = (
                "demo_allowance_unavailable_severe_structural"
            )
            result["limitations"].append(  # type: ignore[attr-defined]
                "Repair allowance is unavailable because the damage is severe, "
                "structural, safety-critical or high-risk; a repair-adjusted "
                "asking price and final range are not computed to avoid "
                "misleading the buyer."
            )
        else:
            result["repair_adjusted_unavailable_reason"] = (
                "demo_allowance_unavailable"
            )
    else:
        adjusted = asking - representative
        result["repair_adjusted_asking_price_inr"] = _fmt(adjusted)

    # --- Canonical indicative estimate and final range ---------------------
    # The canonical buyer-facing estimate (midpoint) and its spread are computed
    # whenever both the repair-adjusted asking price and the research-model
    # estimate are available. They are labelled preliminary/indicative and are
    # never presented as an established, verified, or professional valuation.
    adjusted = _to_decimal(result["repair_adjusted_asking_price_inr"])
    if adjusted is not None and model is not None:
        reference = (adjusted + model) / Decimal("2")
        rounded_model = round_to_nearest(model, ROUNDING_UNIT)
        lower = min(adjusted, rounded_model)
        upper = max(adjusted, rounded_model)
        result["reference_price_inr"] = _fmt(reference)
        result["buyer_facing_estimate_inr"] = _fmt(reference)
        result["buyer_facing_estimate_label"] = (
            "Indicative buyer-facing estimate (average of the repair-adjusted asking "
            "price and the research-model estimate). Preliminary and indicative; "
            "not a verified market value or professional appraisal."
        )
        result["final_indicative_range_inr"] = [_fmt(lower), _fmt(upper)]
        result["final_indicative_range_label"] = (
            "Indicative buyer-facing estimate (spread between the repair-adjusted "
            "asking price and the model-estimated price). Not a guaranteed "
            "selling price or professional appraisal."
        )
        if valuation_withheld:
            result["valuation_status"] = "indicative"
            result["final_indicative_range_label"] = (
                result["final_indicative_range_label"]
                + " A condition-adjusted resale valuation is unavailable; this range "
                "is indicative only and is not an established valuation."
            )
            result["limitations"].append(
                "The condition-adjusted resale valuation is unavailable; the range "
                "shown is indicative only and is not an established valuation."
            )
        else:
            result["valuation_status"] = "available_as_indicative"
    elif model is None:
        result["valuation_status"] = "unavailable_model_estimate"
        result["final_indicative_range_label"] = (
            "Final range unavailable: the model-estimated price is missing or "
            "inference failed. No model price is invented."
        )
    else:
        result["valuation_status"] = "unavailable_repair_adjusted"
        result["final_indicative_range_label"] = (
            "Final range unavailable because a repair-adjusted asking price "
            "could not be computed (asking price or repair allowance missing)."
        )

    return result
