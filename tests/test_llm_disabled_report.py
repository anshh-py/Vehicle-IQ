"""Focused coverage for the AI report when the provider is disabled/unconfigured.

Mirrors the existing reliability suite with mocked clients; no paid calls.
"""

import json

from app.llm.report import generate_llm_narrative


class _DisabledClient:
    enabled = False

    def complete_json(self, *_args, **_kwargs):
        raise AssertionError("must not be called when disabled")


def test_disabled_client_returns_none_and_never_calls_provider():
    narrative = generate_llm_narrative({"assessment": {}}, client=_DisabledClient())
    assert narrative is None


def test_timeout_raises_llm_error_and_returns_none():
    from app.llm.client import LLMError

    class _TimeoutClient:
        enabled = True

        def complete_json(self, *_args, **_kwargs):
            raise LLMError("timeout after 20s")

    assert generate_llm_narrative({"assessment": {}}, client=_TimeoutClient()) is None


def test_malformed_response_returns_none():
    class _MalformedClient:
        enabled = True

        def complete_json(self, *_args, **_kwargs):
            return "{not valid json"

    assert generate_llm_narrative({"assessment": {}}, client=_MalformedClient()) is None


def test_success_generation_returns_structured_narrative():
    payload = {
        "vehicle_overview": "A",
        "overall_condition_summary": "B",
        "detected_damage_explanation": "C",
        "potential_inspection_risks": "D",
        "buyer_recommendations": "E",
        "price_estimate_explanation": "F",
        "missing_information_and_limitations": "G",
    }

    class _OkClient:
        enabled = True

        def complete_json(self, *_args, **_kwargs):
            return json.dumps(payload)

    narrative = generate_llm_narrative({"assessment": {}}, client=_OkClient())
    assert narrative is not None
    assert narrative.vehicle_overview == "A"
