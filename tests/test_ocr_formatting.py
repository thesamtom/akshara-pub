from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from urllib.error import HTTPError

import server
from evaluate_ocr import measure
from ocr.restoration import normalize_ocr_text, restoration_issue


DRAFT = "ചോദ്യങ്ങൾ 1. എന്താണ്? ഉത്തരം: ഇത് ഒരു മരം."
FORMATTED = "  ചോദ്യങ്ങൾ\n\n1. എന്താണ്?\n   ഉത്തരം: ഇത് ഒരു മരം."
client = TestClient(server.app)


def response(text=FORMATTED, finish_reason="stop"):
    return io.BytesIO(json.dumps({
        "choices": [{
            "finish_reason": finish_reason,
            "message": {"content": text},
        }],
    }).encode())


@pytest.fixture
def openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_OCR_CLEANUP_MODEL", "test-text-model")
    transport = Mock(side_effect=AssertionError("Unexpected provider request"))
    monkeypatch.setattr(server, "urlopen", transport)
    return transport


@pytest.mark.parametrize("raw,clean", [
    ("ചർച്ചകൾ മുന്നോട്ടു പോകുകയാ\nണ്. എല്ലാ പദ്ധതികൾക്കും ഉദ്യോ\nഗസ്ഥ ഭരണതലങ്ങളിലെ കാല\nതാമസം ഒഴിവാക്കുമെന്നും മന്ത്രി പറഞ്ഞു.",
     "ചർച്ചകൾ മുന്നോട്ടു പോകുകയാണ്. എല്ലാ പദ്ധതികൾക്കും ഉദ്യോഗസ്ഥ ഭരണതലങ്ങളിലെ കാലതാമസം ഒഴിവാക്കുമെന്നും മന്ത്രി പറഞ്ഞു."),
    ("' _ നഞ്ചൻകോട്- നിലമ്പൂർ .\n' പാത യാഥാർഥ്യമാക്കുന്നതിന് ' _ ഇരട്ട തുരങ്കപ്പാത സംബന്ധിച്ച്",
     "നഞ്ചൻകോട് - നിലമ്പൂർ പാത യാഥാർഥ്യമാക്കുന്നതിന് ഇരട്ട തുരങ്കപ്പാത സംബന്ധിച്ച്"),
    ("അവന്‍ പറഞ് ഞു. പുസ്തകംമേശപ്പുറത്തുണ്ട്.\n\n2024-ൽ അവൻ 12 പുസ്തകങ്ങൾ വാങ്ങി.",
     "അവൻ പറഞ്ഞു. പുസ്തകം മേശപ്പുറത്തുണ്ട്.\n\n2024-ൽ അവൻ 12 പുസ്തകങ്ങൾ വാങ്ങി."),
])
def test_text_only_restoration(openai, raw, clean):
    openai.side_effect = [response(clean)]
    assert client.post("/api/clean", json={"text": raw}).json() == {"cleaned_text": clean, "formatted": True}
    openai.assert_called_once()
    body = json.loads(openai.call_args.args[0].data)
    assert body["model"] == "test-text-model"
    assert body["messages"][1] == {"role": "user", "content": normalize_ocr_text(raw)}


@pytest.mark.parametrize("bad_output", ["", "```\nnew text\n```"])
def test_keeps_original_on_unusable_formatting(openai, bad_output):
    openai.side_effect = [response(bad_output) for _ in range(2)]
    result = client.post("/api/clean", json={"text": FORMATTED})
    assert result.json() == {"cleaned_text": FORMATTED, "formatted": False}


def test_keeps_original_on_incomplete_response(openai):
    openai.side_effect = [response(finish_reason="length") for _ in range(2)]
    assert client.post("/api/clean", json={"text": DRAFT}).json()["cleaned_text"] == DRAFT


@pytest.mark.parametrize("bad", ["A short summary.", "അവൻ 25 മരങ്ങൾ കണ്ടു.", "അവൻ 12 മരങ്ങൾ കണ്ടു." * 6,
                                  "അവൻ 12 മരങ്ങൾ കണ്ടു."])
def test_unreliable_restorations_preserve_original(openai, bad):
    raw = "അവൻ 12 മരങ്ങൾ കണ്ടു. പിന്നീട് അവൻ വീട്ടിലേക്കു മടങ്ങി."
    openai.side_effect = [response(bad) for _ in range(2)]
    assert client.post("/api/clean", json={"text": raw}).json() == {"cleaned_text": raw, "formatted": False}


def test_number_change_and_rate_limit(openai):
    raw = "അവൻ 12 മരങ്ങൾ കണ്ടു."
    openai.side_effect = [response(raw.replace("12", "25")), HTTPError("mock", 429, "quota", {}, None)]
    assert client.post("/api/clean", json={"text": raw}).json() == {"cleaned_text": raw, "formatted": False}
    assert openai.call_count == 2


def test_keeps_original_without_key_or_network(openai, monkeypatch):
    openai.side_effect = TimeoutError
    assert client.post("/api/clean", json={"text": FORMATTED}).json()["cleaned_text"] == FORMATTED
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.post("/api/clean", json={"text": FORMATTED}).json()["cleaned_text"] == FORMATTED
    openai.assert_called_once()


def test_formatting_refuses_remote_urls_and_oversize_input(openai):
    assert client.post("/api/clean", json={"text": DRAFT, "image_data_url": "https://example.com/image.jpg"}).status_code == 422
    assert client.post("/api/clean", json={"text": "x" * 16001}).status_code == 422
    openai.assert_not_called()


def test_chillu_normalization_preserves_other_shaping_and_punctuation():
    legacy = "".join(letter + "\u0d4d\u200d" for letter in "ണനരലളകമയഴ")
    other = " സ്\u200cകൂൾ ദ്\u200dധ, മേശപ്പുറത്തുണ്ട്."
    normalized = normalize_ocr_text(legacy + other + "\r\nക\u0d46\u0d3e")
    assert normalized == "ൺൻർൽൾൿൔൕൖ" + other + "\nകൊ"
    assert normalize_ocr_text(normalized) == normalized


def test_supplied_newspaper_regression(openai):
    sample = json.loads(Path(__file__).with_name("ocr_samples.json").read_text(encoding="utf8"))[0]
    assert sample["name"] == "newspaper-supplied"
    # Replay the recorded provider result, never send the reference to the service.
    openai.side_effect = [response(sample["improved"])]
    result = client.post("/api/clean", json={"text": sample["raw"]}).json()
    assert result == {"cleaned_text": sample["reference"], "formatted": True}
    body = json.loads(openai.call_args.args[0].data)
    assert sample["reference"] not in body["messages"][0]["content"]
    assert body["messages"][1]["content"] == normalize_ocr_text(sample["raw"])
    openai.assert_called_once()


def test_keeps_legitimate_short_trailing_text(openai):
    raw = "പുസ്തകം മേശപ്പുറത്തുണ്ട്. അവനോട് ചോദിച്ചു. ക്ലി"
    openai.side_effect = [response(raw)]
    assert server.clean_text_with_openai(raw) == (raw, True)


def test_missing_wrapped_ending_is_retried(openai):
    sample = json.loads(Path(__file__).with_name("ocr_samples.json").read_text(encoding="utf8"))[1]
    openai.side_effect = [response(sample["previous"]), response(sample["improved"])]
    assert server.clean_text_with_openai(sample["raw"]) == (sample["reference"], True)
    assert openai.call_count == 2


def test_recorded_outputs_pass_current_safeguards():
    samples = json.loads(Path(__file__).with_name("ocr_samples.json").read_text(encoding="utf8"))
    for sample in samples:
        assert not restoration_issue(normalize_ocr_text(sample["raw"]), sample["improved"])


def test_retry_uses_same_draft_and_accepts_normalized_text(openai, monkeypatch):
    monkeypatch.setenv("OPENAI_OCR_CLEANUP_MODEL", "gpt-4.1")
    raw = "അവന്‍  12 പുസ്തകങ്ങള്‍ വായിച്ചു ."
    openai.side_effect = [response(raw.replace("12", "13")), response(raw)]
    assert server.clean_text_with_openai(raw) == ("അവൻ 12 പുസ്തകങ്ങൾ വായിച്ചു.", True)
    first, second = [json.loads(call.args[0].data) for call in openai.call_args_list]
    assert first["temperature"] == 0.1 and first["max_completion_tokens"] >= 16000
    assert second["messages"][1] == first["messages"][1]
    assert "numbers" in second["messages"][0]["content"]


def test_paragraphs_and_indented_answers(openai):
    openai.side_effect = [response(FORMATTED)]
    assert server.clean_text_with_openai(DRAFT) == (FORMATTED, True)


def test_dialogue_turns(openai):
    raw = "“എവിടെ ?” അവന്‍ ചോദിച്ചു .\n“ഇവിടെ,” അവൾ പറഞ്ഞു ."
    openai.side_effect = [response(raw.replace("\n", " "))]
    assert server.clean_text_with_openai(raw) == ("“എവിടെ?” അവൻ ചോദിച്ചു.\n“ഇവിടെ,” അവൾ പറഞ്ഞു.", True)


@pytest.mark.parametrize("wrong", [
    "Here is your text: {text}", "**{text}**", "“{text}”", "# {text}",
    "{text}\n\nഇത് കൂടി വായിക്കുക.",
])
def test_no_wrappers_or_additions(openai, wrong):
    raw = "അവന്‍ വീട്ടില്‍ പോയി. കുട്ടികള്‍ പുസ്തകങ്ങള്‍ വായിച്ചു."
    openai.side_effect = [response(wrong.format(text=raw)) for _ in range(2)]
    assert server.clean_text_with_openai(raw) == ("അവൻ വീട്ടിൽ പോയി. കുട്ടികൾ പുസ്തകങ്ങൾ വായിച്ചു.", False)
    assert openai.call_count == 2


@pytest.mark.parametrize("before,after", [
    ("ഡോ. മായ", "ഡോ. ലത"), ("കൊച്ചി - കൊല്ലം", "കൊച്ചി - കണ്ണൂർ"),
    ("12.05.2025", "12.06.2025"), ("\n\n", " "), ("പറഞ്ഞു.", ""),
])
def test_content_safeguards(before, after):
    raw = "ഡോ. മായ 12.05.2025 ന് കൊച്ചി - കൊല്ലം പാത സന്ദർശിച്ചു.\n\nയാത്ര സുഖകരമായിരുന്നുവെന്ന് പറഞ്ഞു."
    assert restoration_issue(raw, raw.replace(before, after))
    assert not restoration_issue(raw, raw)


@pytest.mark.parametrize("error", [TimeoutError(), HTTPError("mock", 429, "quota", {}, None)])
def test_no_transport_retry(openai, error):
    openai.side_effect = error
    assert server.clean_text_with_openai("അവന്‍ പോയി.") == ("അവൻ പോയി.", False)
    openai.assert_called_once()


def test_malformed_response_retry(openai):
    openai.side_effect = [io.BytesIO(b"invalid"), io.BytesIO(b"{}")]
    assert server.clean_text_with_openai("അവന്‍ പോയി.") == ("അവൻ പോയി.", False)
    assert openai.call_count == 2


def test_benchmark_normalization_and_edit_direction():
    counts = measure("അവൻ പോയി.", "അവന്‍ പോയി.! ")
    assert counts["insert"] == 2 and counts["punctuation"] == 1 and counts["word_errors"] == 1
    assert measure("മല", "മ")["delete"] == 1
    assert measure("മല", "കല")["replace"] == 1
