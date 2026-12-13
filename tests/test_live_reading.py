"""Test the real FastAPI socket with an in-process Sarvam peer. No network or keys."""
import asyncio
import base64
import io
import json
import wave
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from websockets.exceptions import InvalidStatus

import server


class Peer:
    def __init__(self):
        self.events = asyncio.Queue()
        self.received = []
        self.closed = False
        self.response = None

    async def send(self, raw):
        msg = json.loads(raw)
        self.received.append(msg)
        if self.response:
            await self.events.put(self.response)
        if msg == {"type": "flush"}:
            await self.events.put({"type": "data", "data": {
                "transcript": "മരം", "speech_start": 0.15, "speech_end": 1.1,
            }})

    async def __aiter__(self):
        while True:
            event = await self.events.get()
            if event == "close":
                return
            yield json.dumps(event)


@pytest.fixture
def peer(monkeypatch):
    remote = Peer()

    @asynccontextmanager
    async def connect(url, **options):
        assert urlsplit(url).netloc == "api.sarvam.ai"
        assert urlsplit(url).path == "/speech-to-text/ws"
        params = parse_qs(urlsplit(url).query)
        assert params["language-code"] == ["ml-IN"] and params["model"] == ["saaras:v3"]
        assert params["mode"] == ["transcribe"] and params["sample_rate"] == ["16000"]
        assert params["input_audio_codec"] == ["wav"]
        assert params["flush_signal"] == params["vad_signals"] == ["true"]
        assert params["negative_frames_count"] == params["negative_frames_window"] == ["6"]
        assert not ({"prompt", "keyterms", "hotwords"} & params.keys())
        assert options["additional_headers"] == {"api-subscription-key": "test-secret"}
        try:
            yield remote
        finally:
            remote.closed = True

    monkeypatch.setattr(server.websockets, "connect", connect)
    monkeypatch.setenv("SARVAM_STT_API_KEY", " test-secret ")
    monkeypatch.delenv("READING_DEBUG", raising=False)
    return remote


def test_wav_round_trip_flush_and_release(peer):
    with TestClient(server.app).websocket_connect("/ws/reading") as ws:
        assert ws.receive_json() == {"type": "ready", "debug": False}
        pcm = bytes([0,128,255,127,0,0,255,255]) * 400
        ws.send_bytes(pcm)
        ws.send_json({"type": "flush", "final": True})
        assert ws.receive_json() == {"type":"transcript", "text":"മരം", "final":True, "start":0.15, "end":1.1}
        assert ws.receive_json() == {"type":"drained", "incomplete":False}
        assert ws.receive()["code"] == 1000
    assert peer.closed and peer.received[1] == {"type":"flush"}
    payload = peer.received[0]["audio"]
    assert payload["encoding"] == "audio/wav" and payload["sample_rate"] == "16000"
    with wave.open(io.BytesIO(base64.b64decode(payload["data"]))) as audio:
        assert audio.getparams()[:4] == (1,2,16000,1600)
        assert audio.readframes(1600) == pcm


@pytest.mark.parametrize("bad", [b"", b"x", bytes(32002)], ids=["empty", "odd", "oversized"])
def test_reject_invalid_pcm(peer, bad):
    with TestClient(server.app).websocket_connect("/ws/reading") as ws:
        ws.receive_json()
        ws.send_bytes(bad)
        assert "Invalid speech" in ws.receive_json()["error"]
    assert not peer.received


def test_auth_failure_is_safe(monkeypatch):
    @asynccontextmanager
    async def denied(*args, **kwargs):
        raise InvalidStatus(SimpleNamespace(status_code=403,reason_phrase="secret"))
        yield

    monkeypatch.setenv("SARVAM_STT_API_KEY", "secret")
    monkeypatch.setattr(server.websockets,"connect",denied)
    with TestClient(server.app).websocket_connect("/ws/reading") as ws:
        msg = ws.receive_json()
        assert "authentication" in msg["error"] and "secret" not in str(msg)
        assert ws.receive()["code"] == 1011


def test_missing_key_and_health(monkeypatch):
    monkeypatch.setenv("SARVAM_STT_API_KEY","  ")
    client = TestClient(server.app)
    assert not client.get("/api/health").json()["sarvam_stt_configured"]
    with client.websocket_connect("/ws/reading") as ws:
        assert "not configured" in ws.receive_json()["error"]


@pytest.mark.parametrize("response", ["close", {"type":"error","data":{"message":"secret"}}])
def test_upstream_ends_while_browser_waits(peer, response):
    peer.response = response
    with TestClient(server.app).websocket_connect("/ws/reading") as ws:
        ws.receive_json()
        ws.send_bytes(bytes(3200))
        msg = ws.receive_json()
        assert msg["type"] == "error" and "secret" not in str(msg)
        assert ws.receive()["code"] == 1011


@pytest.mark.parametrize("flag", ["is_final", "final"])
def test_interim_and_legacy_audio(peer, monkeypatch, flag):
    monkeypatch.setenv("READING_DEBUG","true")
    peer.response = {"type":"data","data":{"transcript":"പൂവ്",flag:False}}
    with TestClient(server.app).websocket_connect("/ws/reading") as ws:
        assert ws.receive_json()["debug"]
        ws.send_json({"type":"audio","data":base64.b64encode(bytes(3200)).decode()})
        event = ws.receive_json()
        assert event["text"] == "പൂവ്" and event["final"] is False


def test_transcript_revisions_and_uncertainty(peer):
    events = [
        ("partial", {}, False), ("transcript.partial", {}, False),
        ("interim", {}, False), ("data", {"is_final": "false"}, False),
        ("unknown", {}, False), ("data", {}, True), ("data", {"final": True}, True),
    ]
    # A distinct client keeps this fixture independent of the other tests'
    # connection quotas, with the actual guard still in place.
    client = TestClient(server.app, client=("transcript-fixture", 50001))
    with client.websocket_connect("/ws/reading") as ws:
        ws.receive_json()
        for revision, (kind, fields, final) in enumerate(events):
            peer.response = {"type": kind, "data": {
                "transcript": "പുസ്തകം", "speech_start": 0, "speech_end": 1.35,
                "segment_id": "part-2", "revision": revision, **fields,
            }}
            ws.send_bytes(bytes(3200))
            assert ws.receive_json() == {
                "type": "transcript", "text": "പുസ്തകം", "start": 0, "end": 1.35,
                "segment_id": "part-2", "revision": revision, "final": final,
            }
