"""Unit tests for Malayalam Sandhi matching & lookup module."""
from __future__ import annotations


import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import definitions
from server import app
from test_definitions import response
from backend.malayalam_sandhi import (
    normalize_text,
    tokenize_words,
    string_similarity,
    align_reading_sandhi,
    split_known_suffixes,
)
from backend.reading_match import graphemes


def test_normalize_and_tokenize() -> None:
    raw = "മേശപ്പുറത്ത്\u200C ഉണ്ട്!"
    norm = normalize_text(raw)
    assert "\u200C" not in norm
    tokens = tokenize_words(raw)
    assert tokens == ["മേശപ്പുറത്ത്", "ഉണ്ട്"]


def test_tier1_sandhi_speech_alignment_combined_spoken() -> None:
    # Expected: 2 separate words ("മേശപ്പുറത്ത്", "ഉണ്ട്")
    # Spoken: 1 sandhi joined compound ("മേശപ്പുറത്തുണ്ട്")
    expected = "മേശപ്പുറത്ത് ഉണ്ട്"
    spoken = "മേശപ്പുറത്തുണ്ട്"

    res = align_reading_sandhi(expected, spoken, similarity_threshold=0.80)
    assert res["accuracy"] == 100
    assert res["expected_status"] == ["correct", "correct"]
    assert res["spoken_status"] == ["correct"]
    assert res["correct_count"] == 2
    assert res["missing_count"] == 0


def test_tier1_sandhi_speech_alignment_separated_spoken() -> None:
    # Expected: 1 compound word ("മേശപ്പുറത്തുണ്ട്")
    # Spoken: 2 separate words ("മേശപ്പുറത്ത്", "ഉണ്ട്")
    expected = "മേശപ്പുറത്തുണ്ട്"
    spoken = "മേശപ്പുറത്ത് ഉണ്ട്"

    res = align_reading_sandhi(expected, spoken, similarity_threshold=0.80)
    assert res["accuracy"] == 100
    assert res["expected_status"] == ["correct"]
    assert res["spoken_status"] == ["correct", "correct"]


def test_tier1_mispronunciation_flagged() -> None:
    # Expected: "മേശപ്പുറത്ത് ഉണ്ട്"
    # Spoken: "ആന" (completely different word)
    expected = "മേശപ്പുറത്ത് ഉണ്ട്"
    spoken = "ആന"

    res = align_reading_sandhi(expected, spoken, similarity_threshold=0.80)
    assert res["accuracy"] < 50
    assert res["expected_status"] == ["incorrect", "unread"]


def test_tier2_suffix_splitting() -> None:
    word = "മേശപ്പുറത്തുണ്ട്"
    candidates = split_known_suffixes(word)
    stems = [c[0] for c in candidates]
    suffixes = [c[1] for c in candidates]
    assert "മേശപ്പുറത്ത്" in stems
    assert "ഉണ്ട്" in suffixes


def test_sandhi_dictionary_lookup_integration(tmp_path, monkeypatch) -> None:
    from unittest.mock import Mock

    word = "മേശപ്പുറത്തുണ്ട്"
    context = "പുസ്തകം മേശപ്പുറത്തുണ്ട്."
    transport = Mock(side_effect=[
        response("ഉണ്ട്", "Is present"), response(word, entries=[]), response("മേശപ്പുറത്ത്", "On the table"),
    ])
    monkeypatch.setattr(definitions, "DB_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setattr(definitions, "urlopen", transport)
    # Without AI, both cached component senses must remain available and labelled.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    definitions.init_db()

    assert definitions.lookup_word("ഉണ്ട്")["found"]
    result = definitions.lookup_word(word, context)
    assert result["found"] and result["partial_match"] and result["is_compound"]
    assert result["definition"].startswith("Component meaning")
    assert result["root_word"] == "മേശപ്പുറത്ത്"
    assert [part["definition"] for part in result["components"]] == ["On the table", "Is present"]
    assert definitions.lookup_word(word)["definition"] == result["definition"]
    assert transport.call_count == 3


def test_tier1_alignment_recovery_after_mismatch() -> None:
    # Expected: "മേശപ്പുറത്ത് ഉണ്ട് ആന അവിടെ ഉണ്ട്"
    # Spoken: "മേശപ്പുറത്ത് ഉണ്ട് പൂച്ച അവിടെ ഉണ്ട്"
    expected = "മേശപ്പുറത്ത് ഉണ്ട് ആന അവിടെ ഉണ്ട്"
    spoken = "മേശപ്പുറത്ത് ഉണ്ട് പൂച്ച അവിടെ ഉണ്ട്"

    res = align_reading_sandhi(expected, spoken, similarity_threshold=0.80)
    assert res["expected_status"] == ["correct", "correct", "incorrect", "correct", "correct"]
    assert res["spoken_status"] == ["correct", "correct", "incorrect", "correct", "correct"]
    assert res["accuracy"] == 80  # 4 out of 5 correct


CASES = json.loads(Path(__file__).with_name("reading_cases.json").read_text(encoding="utf8"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_reading_alignment_contract(case):
    response = TestClient(app).post("/api/compare_reading", json={
        "expected": case["expected"], "spoken": case["spoken"],
    })
    assert response.status_code == 200
    result = response.json()
    assert result["expected_status"] == case["states"]
    assert result["spoken_status"] == case["spoken_states"]
    assert result["accuracy"] == case["accuracy"]
    assert result["total_words"] == len(case["states"])
    assert result["current_index"] == len(case["states"]) - case["states"].count("unread")
    for state in ("correct", "partial", "incorrect", "skipped", "unread"):
        assert result[state + "_count"] == case["states"].count(state)
    assert result["extra_count"] == case["spoken_states"].count("extra")
    assert result["missing_count"] == result["skipped_count"]
    assert result["wrong_count"] == result["incorrect_count"]


def test_partial_threshold_is_configurable():
    client = TestClient(app)
    assert 0.90 < string_similarity("പുസ്തകം", "പുസ്തക") < 0.95
    payload = {"expected": "പുസ്തകം", "spoken": "പുസ്തക", "similarity_threshold": 0.95}
    assert client.post("/api/compare_reading", json=payload).json()["expected_status"] == ["incorrect"]
    payload["similarity_threshold"] = 1.1
    assert client.post("/api/compare_reading", json=payload).status_code == 422


def test_malayalam_graphemes_retain_marks_and_conjuncts():
    assert graphemes("പുസ്തകം") == ("പു", "സ്ത", "കം")
    assert graphemes("വിദ്യാലയത്തിൽ") == ("വി", "ദ്യാ", "ല", "യ", "ത്തി", "ൽ")
    assert graphemes("കണ്ണ്") == ("ക", "ണ്ണ്")
    assert graphemes("എൻ്റെ") == ("എ", "ൻ്റെ")
    assert graphemes("പു") != graphemes("പൂ")


def test_alignment_diagnostics_require_explicit_debug(monkeypatch, caplog):
    body = {"expected": "അവന്‍ പുസ്തകം മേശപ്പുറത്തുണ്ട്", "spoken": "അവൻ പുസ്തക മേശപ്പുറത്ത് ഉണ്ട്"}
    client = TestClient(app)
    monkeypatch.delenv("READING_DEBUG", raising=False)
    assert "diagnostics" not in client.post("/api/compare_reading", json={**body, "diagnostics": True}).json()
    monkeypatch.setenv("READING_DEBUG", "true")
    assert "diagnostics" not in client.post("/api/compare_reading", json=body).json()
    result = client.post("/api/compare_reading", json={**body, "diagnostics": True}).json()
    normalized, approximate, split = result["diagnostics"]
    assert normalized["expected"] == "അവന്‍"
    assert normalized["normalized_expected"] == normalized["normalized_recognized"] == "അവൻ"
    assert normalized["reason"] == "normalized"
    assert approximate["fuzzy_similarity"] == pytest.approx(12 / 13)
    assert approximate["grapheme_similarity"] == pytest.approx(2 / 3)
    assert split["recognized"] == "മേശപ്പുറത്ത് ഉണ്ട്"
    assert split["status"] == "correct" and split["sandhi"] == "vowel-join"
    assert "പുസ്തകം" not in caplog.text


def test_comparison_limit_counts_punctuation_separated_words():
    payload = {"expected": "കാറ്റ്," * 601, "spoken": "കാറ്റ്"}
    assert TestClient(app).post("/api/compare_reading", json=payload).status_code == 422


@pytest.mark.parametrize("left,right", [
    ("കുട", "കൂട"), ("കെട്ട്", "കേട്ട്"), ("കളം", "കള്ളം"), ("വരി", "വഴി"),
    ("പഴം", "പളം"), ("കുട്ടി", "കുട്ടികൾ"), ("പുസ്തകം", "പുസ്തക"),
    ("കാട്", "കാട്ട്"), ("വായിച്ചു", "വായിച്ചില്ല"), ("അവൾ", "അവൻ"),
    ("പോവുകയാണ്", "പോകുകയായിരുന്നു"), ("വന്നിട്ടില്ല", "വന്നിട്ടുണ്ട്"),
    ("മേശപ്പുറത്തുണ്ട്", "മേശപ്പുറത്ത് ഇല്ല"), ("തുരങ്കപ്പാത", "തുരങ്ക പാലം"),
])
def test_nearby_forms_cannot_be_turned_green_by_tuning(left, right):
    for threshold in (0.01, 0.70, 1.0):
        result = align_reading_sandhi(left, right, threshold)
        assert result["correct_count"] == 0
