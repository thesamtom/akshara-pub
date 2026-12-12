"""Unit tests for Malayalam Sandhi matching & lookup module."""
from __future__ import annotations


import definitions
from test_definitions import response
from backend.malayalam_sandhi import (
    normalize_text,
    tokenize_words,
    string_similarity,
    align_reading_sandhi,
    split_known_suffixes,
)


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
    assert "wrong" in res["expected_status"] or "missing" in res["expected_status"]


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
    assert res["expected_status"] == ["correct", "correct", "wrong", "correct", "correct"]
    assert res["spoken_status"] == ["correct", "correct", "wrong", "correct", "correct"]
    assert res["accuracy"] == 80  # 4 out of 5 correct

