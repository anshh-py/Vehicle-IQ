"""Focused tests for the provider-independent canonical damage vocabulary."""
from __future__ import annotations

import json
import pickle

import pytest

from app.damage.canonical import (
    CanonicalDamageType,
    NO_DAMAGE_SENTINELS,
    NormalizedDamageLabel,
    normalize_label,
)

LOCAL_YOLO_CLASSES = ["dent", "scratch", "crack", "shattered_glass", "broken_lamp", "flat_tire"]
GRADIO_CLASSES = [
    "dent",
    "paint scratch",
    "hole",
    "torn",
    "lost parts",
    "broken glass",
    "broken lamp",
]

EXPECTED_LOCAL = {
    "dent": CanonicalDamageType.DENT,
    "scratch": CanonicalDamageType.SCRATCH,
    "crack": CanonicalDamageType.CRACK,
    "shattered_glass": CanonicalDamageType.SHATTERED_GLASS,
    "broken_lamp": CanonicalDamageType.BROKEN_LAMP,
    "flat_tire": CanonicalDamageType.FLAT_TIRE,
}

EXPECTED_GRADIO = {
    "dent": CanonicalDamageType.DENT,
    "paint scratch": CanonicalDamageType.SCRATCH,
    "hole": CanonicalDamageType.HOLE,
    "torn": CanonicalDamageType.TORN,
    "lost parts": CanonicalDamageType.LOST_PARTS,
    "broken glass": CanonicalDamageType.SHATTERED_GLASS,
    "broken lamp": CanonicalDamageType.BROKEN_LAMP,
}


def test_every_documented_local_yolo_class_maps():
    assert set(LOCAL_YOLO_CLASSES) == set(EXPECTED_LOCAL)
    for label, expected in EXPECTED_LOCAL.items():
        result = normalize_label(label, provider_name="yolo11m_local")
        assert result.canonical is expected
        assert result.known is True
        assert result.is_no_damage is False


def test_every_documented_gradio_class_maps():
    assert set(GRADIO_CLASSES) == set(EXPECTED_GRADIO)
    for label, expected in EXPECTED_GRADIO.items():
        result = normalize_label(label, provider_name="huggingface_gradio_damage")
        assert result.canonical is expected
        assert result.known is True
        assert result.is_no_damage is False


def test_canonical_serialization_is_stable():
    # Every canonical value round-trips through str/json/pickle unchanged.
    for member in CanonicalDamageType:
        assert str(member) == member.value
        assert json.dumps(member.value) == json.dumps(member.value)
        assert pickle.loads(pickle.dumps(member)) is member
    # The canonical string of the scratch alias is "scratch".
    assert normalize_label("paint scratch").canonical.value == "scratch"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("DENT", CanonicalDamageType.DENT),
        ("  dent  ", CanonicalDamageType.DENT),
        ("d e n t", CanonicalDamageType.UNKNOWN),
        ("DENT", CanonicalDamageType.DENT),
        ("Shattered  Glass", CanonicalDamageType.SHATTERED_GLASS),
        ("shattered_glass", CanonicalDamageType.SHATTERED_GLASS),
        ("broken lamp", CanonicalDamageType.BROKEN_LAMP),
        ("BROKEN LAMP", CanonicalDamageType.BROKEN_LAMP),
        ("  lost   parts  ", CanonicalDamageType.LOST_PARTS),
        ("torn", CanonicalDamageType.TORN),
        ("hole", CanonicalDamageType.HOLE),
        ("paint  scratch", CanonicalDamageType.SCRATCH),
    ],
)
def test_case_and_whitespace_insensitive_matching(raw, expected):
    result = normalize_label(raw)
    assert result.canonical is expected


@pytest.mark.parametrize(
    "raw",
    [
        "ding",
        "scratched",
        "broken",
        "glass shattered",
        "headlight broken",
        "unknown label",
        "dent scratch",
        "paint",
        "lost",
        "No Damage",
        "no damage",
    ],
)
def test_unknown_and_no_damage_labels_map_to_unknown_raw(raw):
    result = normalize_label(raw)
    assert result.canonical is CanonicalDamageType.UNKNOWN
    assert result.known is False
    # Raw label is never discarded.
    assert result.raw_label == raw
    if result.is_no_damage:
        assert raw.casefold() in NO_DAMAGE_SENTINELS


def test_empty_and_malformed_inputs():
    assert normalize_label("").canonical is CanonicalDamageType.UNKNOWN
    assert normalize_label("   ").canonical is CanonicalDamageType.UNKNOWN
    assert normalize_label("\t\n").canonical is CanonicalDamageType.UNKNOWN
    # Non-string input is treated as unknown, never raises.
    result = normalize_label(None)
    assert result.canonical is CanonicalDamageType.UNKNOWN
    assert result.known is False
    result_int = normalize_label(12345)
    assert result_int.canonical is CanonicalDamageType.UNKNOWN


def test_original_label_and_provider_identity_preserved():
    result = normalize_label("  paint scratch  ", provider_name="huggingface_gradio_damage")
    assert result.raw_label == "  paint scratch  "
    assert result.provider_name == "huggingface_gradio_damage"
    assert result.canonical is CanonicalDamageType.SCRATCH

    unknown = normalize_label("dings", provider_name="special_third_party")
    assert unknown.provider_name == "special_third_party"
    assert unknown.raw_label == "dings"
    assert unknown.canonical is CanonicalDamageType.UNKNOWN


def test_never_invents_mappings_based_on_similarity():
    # Similar-but-not-identical labels must NOT be guessed.
    for raw in ["scratched", "broken", "dent-ish", "glass", "lamp broken", "holey"]:
        assert normalize_label(raw).canonical is CanonicalDamageType.UNKNOWN


def test_result_is_immutable_dataclass():
    result = normalize_label("dent")
    assert isinstance(result, NormalizedDamageLabel)
    with pytest.raises(Exception):
        result.canonical = CanonicalDamageType.HOLE  # frozen dataclass
