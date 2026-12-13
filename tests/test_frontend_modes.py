"""Offline/static OCR, runtime routing and failure states. All providers are mocked."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread

import pytest
from playwright.sync_api import expect, sync_playwright

from backend.public_assets import PUBLIC_ASSETS
from export_frontend import export_frontend

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        channel = None if Path(pw.chromium.executable_path).exists() else "chrome"
        browser = pw.chromium.launch(channel=os.getenv("AKSHARA_BROWSER", channel))
        yield browser
        browser.close()


def test_export_public_only(tmp_path):
    export_frontend(tmp_path)
    assert {f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*") if f.is_file()} == PUBLIC_ASSETS
    assert 'DEPLOYMENT_MODE: "frontend-only"' in (tmp_path / "config.js").read_text()
    for name in PUBLIC_ASSETS - {"config.js"}:
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()
    with pytest.raises(ValueError):
        export_frontend(tmp_path)


def test_static_ocr_offline_and_backend_disabled(browser, tmp_path):
    export_frontend(tmp_path)
    requests = []

    class StaticHandler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def log_request(self, *args):
            requests.append(self.path)

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(StaticHandler, directory=str(tmp_path))) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        context = browser.new_context()
        try:
            page = context.new_page()
            errors, sockets = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("websocket", lambda ws: sockets.append(ws.url))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            page.wait_for_function("navigator.serviceWorker.controller !== null")
            expect(page.locator("#backend-notice")).to_contain_text("No backend connected")
            for offline in (False, True):
                if offline:
                    context.set_offline(True)
                    page.reload()
                page.locator("#image-input").set_input_files(ROOT / "test.png")
                expect(page.locator("#image-preview")).to_be_visible()
                page.locator("#convert").click()
                expect(page.locator("#status")).to_contain_text("local formatting", timeout=45000)
                assert any("ഀ" <= ch <= "ൿ" for ch in page.locator("#output").input_value())
                page.locator("#output").fill("മരം വളർന്നു.")
                expect(page.locator(".word")).to_have_count(2)
                for control in ("play", "pause", "reading"):
                    expect(page.locator("#" + control)).to_be_disabled()
                page.locator(".word").first.click()
                expect(page.locator("#bubble-content")).to_contain_text("Connect a backend")
                expect(page.locator("#bubble-pronounce")).to_be_disabled()
                page.keyboard.press("Escape")
            assert not sockets and not errors
            assert not any(path.startswith(("/api/", "/ws/")) for path in requests)
            assert not any("/api/" in url for url in page.evaluate(
                "async () => (await (await caches.open((await caches.keys())[0])).keys()).map(r => r.url)"))
        finally:
            context.close()
            http.shutdown()
            thread.join(timeout=5)


def load_page(page, config, handler):
    def route(r):
        url = r.request.url
        if url == "https://reader.example/config.js":
            return r.fulfill(content_type="application/javascript",
                             body="window.AKSHARA_CONFIG = " + json.dumps(config))
        if url.startswith("https://reader.example/?"):
            return r.fulfill(path=ROOT / "index.html")
        if "/api/" in url:
            return handler(r)
        if url.startswith("https://reader.example/"):
            asset = url.split("reader.example/")[1]
            if asset in PUBLIC_ASSETS:
                return r.fulfill(path=ROOT / asset)
        return r.fulfill(status=404)

    page.route("**/*", route)
    page.add_init_script("localStorage.setItem('API_BASE_URL','https://other.example')")
    page.goto("https://reader.example/?API_BASE_URL=https://other.example")


def test_external_https_and_derived_wss(browser):
    page = browser.new_page(service_workers="block")
    calls = []
    sockets = []

    def handler(route):
        calls.append(route.request.url)
        assert "ngrok-skip-browser-warning" not in route.request.headers
        route.fulfill(json={"ok": True}, headers={"Access-Control-Allow-Origin": "https://reader.example"})

    page.route_web_socket("**/ws/reading", lambda ws: sockets.append(ws.url))
    load_page(page, {"DEPLOYMENT_MODE": "production", "API_BASE_URL": "https://api.example/"}, handler)
    page.evaluate("""async () => {
        for (const feature of ['cleanup', 'dictionary', 'speech', 'tutor']) {
          await backend.post(feature, {text:'മരം'});
        }
        const socket = backend.readingSocket();
        await new Promise(resolve => socket.onopen = resolve);
        socket.close();
    }""")
    assert calls == ["https://api.example/api/" + name for name in ("clean", "define", "tts", "tutor_feedback")]
    assert sockets == ["wss://api.example/ws/reading"]
    page.close()


def test_invalid_or_missing_configuration_fails_closed(browser):
    page = browser.new_page(service_workers="block")
    for base, ws in [("", ""), ("http://other.example", ""), ("https://user@api.example", ""),
                     ("https://api.example?q=x", ""), ("https://api.example", "ws://other.example")]:
        config = {"DEPLOYMENT_MODE": "production", "API_BASE_URL": base, "WS_BASE_URL": ws}
        page.route("**/*", lambda r: r.fulfill(body=""))
        page.goto("https://reader.example/")
        page.evaluate("config => { window.AKSHARA_CONFIG = config; }", config)
        page.add_script_tag(content=(ROOT / "static/backend.js").read_text(encoding="utf8"))
        assert not page.evaluate("backend.available('reading') || backend.available('cleanup')")
    page.close()


def test_browser_keeps_validated_text_and_uses_it_for_reading(browser):
    page = browser.new_page(service_workers="block")
    raw = "ചർച്ചകൾ മുന്നോട്ടു പോകുകയാ\nണ്. മന്ത്രി _ പറഞ്ഞു ."
    restored = "ചർച്ചകൾ മുന്നോട്ടു പോകുകയാണ്. മന്ത്രി പറഞ്ഞു."
    pending = []
    load_page(page, {"DEPLOYMENT_MODE": "local"}, pending.append)
    page.evaluate("raw => { processImageLocalTesseract = async () => raw; }", raw)
    page.locator("#image-input").set_input_files(ROOT / "test.png")
    page.locator("#convert").click()
    expect(page.locator("#status")).to_contain_text("Correcting Malayalam text with AI")
    expect(page.locator("#convert")).to_be_disabled()
    expect(page.locator("#reading")).to_be_disabled()
    assert len(pending) == 1 and pending[0].request.post_data_json == {"text": raw}
    pending[0].fulfill(json={"formatted": True, "cleaned_text": restored})
    expect(page.locator("#status")).to_contain_text("AI correction applied")
    expect(page.locator("#output")).to_have_value(restored)
    expect(page.locator("#output")).to_be_editable()
    expect(page.locator("#reading")).to_be_enabled()
    assert page.locator(".word").nth(2).get_attribute("data-word") == "പോകുകയാണ്"
    assert page.locator(".word").nth(2).get_attribute("data-context") == "ചർച്ചകൾ മുന്നോട്ടു പോകുകയാണ്."
    page.locator("#recover-raw").click()
    expect(page.locator("#output")).to_have_value(raw)
    page.close()


@pytest.mark.parametrize("code,reason", [(403, "blocked"), (429, "busy"), (200, "credits")])
def test_browser_recovery_after_cleanup_failure(browser, code, reason):
    page = browser.new_page(service_workers="block")
    payloads = []

    def handler(route):
        payloads.append(route.request.post_data_json)
        route.fulfill(status=code, json={"formatted": False, "reason": "quota"})

    load_page(page, {"DEPLOYMENT_MODE": "local"}, handler)
    raw = "' _ അവന്‍   വീട്ടിൽ\nപോയി .\n\n12 പുസ്തകങ്ങൾ."
    page.evaluate("raw => { processImageLocalTesseract = async () => raw; }", raw)
    page.locator("#image-input").set_input_files(ROOT / "test.png")
    page.locator("#convert").click()
    expect(page.locator("#status")).to_contain_text(reason)
    assert payloads == [{"text": raw.replace("അവന്‍", "അവൻ")}]
    expect(page.locator("#output")).to_have_value("അവൻ വീട്ടിൽ പോയി.\n\n12 പുസ്തകങ്ങൾ.")
    page.locator("#recover-raw").click()
    expect(page.locator("#output")).to_have_value(raw)
    page.close()
