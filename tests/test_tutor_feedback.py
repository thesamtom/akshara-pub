from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

import server as server_module
from server import app
import definitions
from test_definitions import response as dictionary_response

client = TestClient(app)

def test_tutor_feedback_endpoint_fallback_without_keys() -> None:
    # Test fallback when API keys are not in environment
    with patch.dict("os.environ", {"OPENAI_API_KEY": "", "SARVAM_TTS_API_KEY": ""}):
        payload = {
            "totalWords": 10,
            "correctWords": 8,
            "partialWords": 1,
            "incorrectWords": 1,
            "accuracy": 85,
            "readingTime": "12s",
            "averageSpeed": "50 WPM",
            "incorrectWordList": ["test"],
            "partialWordList": ["word"],
            "observations": ["Some issues"]
        }
        response = client.post("/api/tutor_feedback", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "feedback_text" in data
        assert "85%" in data["feedback_text"]
        assert data["audio_base64"] == ""


def test_tutor_feedback_endpoint_success() -> None:
    # Test successful flow when keys are present and mock API calls
    mock_openai_response = MagicMock()
    mock_openai_response.__enter__.return_value = mock_openai_response
    mock_openai_response.read.return_value = json.dumps({
        "choices": [{
            "message": {
                "content": "Encouraging feedback from tutor."
            }
        }]
    }).encode("utf-8")

    mock_sarvam_response = MagicMock()
    mock_sarvam_response.__enter__.return_value = mock_sarvam_response
    mock_sarvam_response.read.return_value = json.dumps({
        "audios": ["dGVzdF9hdWRpb19iYXNlNjQ="]
    }).encode("utf-8")

    with patch("server.urlopen") as mock_urlopen, patch("definitions.lookup_words", return_value=[]):
        mock_urlopen.side_effect = [mock_openai_response, mock_sarvam_response]
        
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fake-openai-key", "SARVAM_TTS_API_KEY": "fake-sarvam-key"}):
            payload = {
                "totalWords": 10,
                "correctWords": 8,
                "partialWords": 1,
                "incorrectWords": 1,
                "accuracy": 85,
                "readingTime": "12s",
                "averageSpeed": "50 WPM",
                "incorrectWordList": ["test"],
                "partialWordList": ["word"],
                "observations": ["Some issues"]
            }
            response = client.post("/api/tutor_feedback", json=payload)
            assert response.status_code == 200
            data = response.json()
            assert data["feedback_text"] == "Encouraging feedback from tutor."
            assert data["audio_base64"] == "dGVzdF9hdWRpb19iYXNlNjQ="

def test_tutor_reuses_dictionary_and_omits_partial_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(definitions, "DB_PATH", str(tmp_path / "cache.db"))
    monkeypatch.setenv("OPENAI_API_KEY", "mock-key")
    monkeypatch.setenv("SARVAM_TTS_API_KEY", "")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setattr(server_module, "_rate_counts", {})
    definitions.init_db()
    dictionary = MagicMock(side_effect=[dictionary_response(), dictionary_response("മരങ്ങൾ", entries=[]), TimeoutError()])
    monkeypatch.setattr(definitions, "urlopen", dictionary)
    assert client.post("/api/define", json={"word": "മരം"}).json()["found"]
    tutor_response = MagicMock()
    tutor_response.__enter__.return_value = tutor_response
    tutor_response.read.return_value = b'{"choices":[{"message":{"content":"Good effort!"}}]}'
    with patch("server.urlopen", return_value=tutor_response) as tutor:
        result = client.post("/api/tutor_feedback", json={"incorrectWordList": ["മരം", "മരങ്ങൾ", "മരം"]})
    assert result.json()["feedback_text"] == "Good effort!"
    assert dictionary.call_count == 3
    report = json.loads(json.loads(tutor.call_args.args[0].data)["messages"][1]["content"])
    assert report["incorrectWordDefinitions"] == {"മരം": "tree"}


def test_tutor_fallback_on_provider_failure(monkeypatch):
    import definitions

    monkeypatch.setenv("OPENAI_API_KEY", "mock-key")
    monkeypatch.setenv("SARVAM_TTS_API_KEY", "")
    monkeypatch.setattr(server_module, "_rate_counts", {})
    monkeypatch.setattr(definitions, "lookup_words", lambda _: [{"found": False, "error": "provider_failure"}])
    with patch("server.urlopen", side_effect=TimeoutError):
        result = client.post("/api/tutor_feedback", json={"accuracy": 80, "incorrectWordList": ["മരം"]})
    assert result.status_code == 200
    assert "80%" in result.json()["feedback_text"]
