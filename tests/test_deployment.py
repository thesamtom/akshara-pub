"""Deployment regressions: real routes and ASGI boundaries, mocked paid providers."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import server
from backend.provider_cache import ProviderCache
from backend.security import POLICIES, PublicAPIGuard, allowed_origins, origin_allowed
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect


def guarded_app():
    app = FastAPI()
    app.add_middleware(PublicAPIGuard)

    @app.post('/api/tts')
    async def endpoint():
        return {'ok': True}
    return app


@pytest.mark.parametrize('path', ['.env', 'server.py', 'definitions.py', 'cache.db', '.git/config', 'backend/security.py', 'requirements.txt'])
def test_private_files_not_served(path):
    assert TestClient(server.app).get('/' + path).status_code == 404


def test_static_types_and_route_manifest():
    client = TestClient(server.app)
    for path, content_type in [('/sw.js', 'javascript'), ('/static/tesseract/tesseract-core.wasm', 'application/wasm'), ('/static/tesseract/tessdata/mal.traineddata.gz', 'application/gzip')]:
        response = client.get(path)
        assert response.status_code == 200
        assert content_type in response.headers['content-type']
        assert 'no-cache' in response.headers['cache-control']
    assert client.get('/manus-routes.json').status_code == 404
    assert client.get('/manus-webdev.json').status_code == 404
    for asset in ('config.js', 'static/backend.js', 'static/fonts/fonts.css'):
        assert client.get('/' + asset).status_code == 200


def test_browser_origin_checks_and_no_wildcard_cors():
    client = TestClient(guarded_app())
    assert client.post('/api/tts', headers={'Origin': 'http://testserver'}).status_code == 200
    assert client.post('/api/tts', headers={'Origin': 'https://attacker.example'}).status_code == 403
    assert not origin_allowed({'headers': [(b'origin', b'null'), (b'host', b'testserver')]})
    response = TestClient(server.app).options('/api/tts', headers={'Origin': 'https://attacker.example', 'Access-Control-Request-Method': 'POST'})
    assert response.headers.get('access-control-allow-origin') != '*'


def test_dotenv_and_external_backend_origin(tmp_path, monkeypatch):
    frontend = "https://reader.example"
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.delenv("AKSHARA_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "set-by-runtime")
    (tmp_path / ".env").write_text(f'AKSHARA_ALLOWED_ORIGINS="{frontend}/, *"\nOPENAI_API_KEY=other',
                                   encoding="utf-8-sig")
    server.load_local_env()
    assert server.os.environ["OPENAI_API_KEY"] == "set-by-runtime"
    assert allowed_origins() == [frontend]
    app = guarded_app()
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins(),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    client = TestClient(app, base_url="https://api.example")
    preflight = client.options("/api/tts", headers={
        "Origin": frontend, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == frontend
    assert client.post("/api/tts", headers={"Origin": frontend}).status_code == 200
    for origin in ["https://reader.example.evil.test", "null", "https://api.example@evil.test",
                   "https://[", "http://api.example", "https://reader.example:invalid"]:
        response = client.post("/api/tts", headers={"Origin": origin, "X-Forwarded-Host": "reader.example"})
        assert response.status_code == 403
        assert "access-control-allow-origin" not in response.headers


def test_websocket_origin_guard_is_independent(monkeypatch):
    monkeypatch.setenv("AKSHARA_ALLOWED_ORIGINS", "https://reader.example")
    monkeypatch.setenv("AKSHARA_WS_ALLOWED_ORIGINS", "https://speech.example")
    monkeypatch.delenv("SARVAM_STT_API_KEY", raising=False)
    client = TestClient(server.app)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws/reading", headers={"Origin": "https://reader.example"}):
            pytest.fail("Disallowed socket should be closed before accepting")
    assert closed.value.code == 1008
    for origin in ("https://speech.example", "http://testserver"):
        with client.websocket_connect("/ws/reading", headers={"Origin": origin}) as socket:
            assert "not configured" in socket.receive_json()["error"]
    monkeypatch.delenv("AKSHARA_WS_ALLOWED_ORIGINS")
    assert allowed_origins(websocket=True) == ["https://reader.example"]


def test_all_public_assets_and_private_deployment_files():
    client = TestClient(server.app)
    for name in server.PUBLIC_ASSETS:
        assert client.head("/" + name).status_code == 200
    for name in [".env.example", ".manus/production-verification/results.json", "Dockerfile",
                 ".manus-webdev/repository/.git/config", "ocr/restoration_prompt.txt", "output.json"]:
        assert client.get("/" + name).status_code == 404


def test_rate_limit_prevents_upstream_use(monkeypatch):
    monkeypatch.setitem(POLICIES, '/api/tts', (32768, 2, 10, 3))
    client = TestClient(guarded_app())
    assert client.post('/api/tts').status_code == 200
    assert client.post('/api/tts').status_code == 200
    response = client.post('/api/tts')
    assert response.status_code == 429 and response.headers['retry-after'] == '60'


def test_body_bound_applies_before_endpoint():
    assert TestClient(guarded_app()).post('/api/tts', content=b'x' * 32769).status_code == 413


def test_chunked_body_bound():
    messages = iter([{'type': 'http.request', 'body': b'x' * 20000, 'more_body': True}, {'type': 'http.request', 'body': b'x' * 20000, 'more_body': False}])
    sent = []

    async def receive():
        return next(messages)

    async def send(msg):
        sent.append(msg)

    async def upstream(*args):
        raise AssertionError('Oversized request reached handler')

    asyncio.run(PublicAPIGuard(upstream)({'type': 'http', 'path': '/api/tts', 'headers': [], 'client': ('test', 1)}, receive, send))
    assert sent[0]['status'] == 413


def test_socket_slots_are_released():
    guard = PublicAPIGuard(None)
    assert guard.reserve('/ws/reading', 'learner') is None
    assert guard.reserve('/ws/reading', 'learner') is None
    assert 'busy' in guard.reserve('/ws/reading', 'learner')
    guard.release('/ws/reading', 'learner')
    assert guard.reserve('/ws/reading', 'learner') is None


def test_socket_timeout_closes_and_releases(monkeypatch):
    sent = []

    async def app(scope, receive, send):
        await send({'type': 'websocket.accept'})
        await asyncio.Event().wait()

    original = asyncio.timeout

    def short_wait(delay):
        assert delay == 600
        return original(.01)

    monkeypatch.setattr(asyncio, 'timeout', short_wait)

    async def receive():
        return {'type': 'websocket.connect'}

    async def send(msg):
        sent.append(msg)

    guard = PublicAPIGuard(app)
    asyncio.run(guard({'type': 'websocket', 'path': '/ws/reading', 'headers': [], 'client': ('test', 1)}, receive, send))
    assert sent[-1]['code'] == 1008 and not guard.active


def test_cached_tts_preserves_real_route(monkeypatch):
    monkeypatch.setattr(server, 'tts_cache', ProviderCache())
    monkeypatch.setenv('SARVAM_TTS_API_KEY', 'mock-key')
    calls = []
    monkeypatch.setattr(server, 'request_tts', lambda text, key: calls.append(text) or 'mock-audio')
    client = TestClient(server.app)
    for _ in range(2):
        assert client.post('/api/tts', json={'text': 'മരം'}).json()['audio'] == 'mock-audio'
    assert calls == ['മരം']


def test_cleanup_failures_are_not_cached(monkeypatch):
    monkeypatch.setattr(server, 'cleanup_cache', ProviderCache())
    calls = []
    monkeypatch.setattr(server, 'clean_text_with_openai', lambda text: server.CleanupResult(calls.append(text) or text, False, 'timeout'))
    client = TestClient(server.app)
    for _ in range(2):
        assert not client.post('/api/clean', json={'text': 'മരം'}).json()['formatted']
    assert len(calls) == 2


def test_cache_coalesces_and_is_memory_bounded():
    cache = ProviderCache(max_bytes=20)
    entered, release = Event(), Event()
    calls = []

    def generate():
        calls.append(1)
        entered.set()
        release.wait(2)
        return 'audio'

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.get, ['same'], generate)
        assert entered.wait(1)
        second = pool.submit(cache.get, ['same'], generate)
        release.set()
        assert first.result() == second.result() == 'audio'
    assert len(calls) == 1
    cache.get(['other'], lambda: 'x' * 100)
    assert cache.size <= 20


def test_alignment_inputs_are_bounded():
    client = TestClient(server.app)
    assert client.post('/api/compare_reading', json={'expected': 'a ' * 601}).status_code == 422
    assert client.post('/api/compare_reading', json={'expected': 'a' * 16001}).status_code == 422
