"""Real Chromium event handling against a local HTML fixture and mocked APIs."""
import os
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        default = None if Path(playwright.chromium.executable_path).exists() else "chrome"
        instance = playwright.chromium.launch(channel=os.getenv("AKSHARA_BROWSER", default))
        yield instance
        instance.close()


@pytest.fixture
def reader(browser, request):
    touch = getattr(request, "param", False)
    context = browser.new_context(service_workers="block", has_touch=touch,
                                  viewport={"width": 390 if touch else 1100, "height": 850})
    page = context.new_page()
    page.set_default_timeout(4000)
    requests, audio, delayed = [], [], []
    html = Path(__file__).parents[1] / "index.html"

    def route(r):
        for asset in ("config.js", "static/backend.js", "static/reading-evaluation.js"):
            if r.request.url.endswith("/" + asset):
                return r.fulfill(path=Path(__file__).parents[1] / asset)
        url = r.request.url
        if url == "http://localhost/":
            return r.fulfill(path=html)
        if url.endswith("/api/define"):
            data = r.request.post_data_json
            requests.append(data)
            if data["word"] == "ആന":
                delayed.append(r)
                return
            return r.fulfill(json=entry(data["word"]))
        if url.endswith("/api/tts"):
            audio.append(r.request.post_data_json)
            return r.fulfill(status=503)
        return r.fulfill(json={})

    page.route("**/*", route)
    page.goto("http://localhost/")
    page.locator("#output").fill("ആന നടന്നു. മരം വളർന്നു. മരം വീണു.")
    page.locator(".word").first.scroll_into_view_if_needed()
    yield page, requests, audio, delayed
    context.close()


def entry(word):
    return dict(word=word, definition="tree" if word == "മരം" else "elephant",
                definition_ml="വൃക്ഷം" if word == "മരം" else "ആന", found=True,
                provider="openai", attribution="AI-generated contextual meaning",
                cache_ttl=3600, definitions=[], examples=[], forms=[], synonyms=[],
                antonyms=[], translations=[], components=[])


def test_hover_cancel_switch_popup_and_audio(reader):
    page, requests, audio, delayed = reader
    first, second = page.locator(".word").nth(0), page.locator(".word").nth(2)
    popup = page.locator("#definition-bubble")
    first.hover()
    page.mouse.move(5, 5)
    page.wait_for_timeout(380)
    assert not requests and not audio
    first.hover()
    expect(page.locator("#bubble-content")).to_contain_text("Looking up")
    second.hover()
    expect(popup).to_contain_text("വൃക്ഷം")
    assert requests == [{"word": "ആന", "context": "ആന നടന്നു."}, {"word": "മരം", "context": "മരം വളർന്നു."}]
    delayed.pop().fulfill(json=entry("ആന"))
    popup.hover()
    page.wait_for_timeout(360)
    assert "tree" in popup.inner_text() and "elephant" not in popup.inner_text()
    assert not audio and len(requests) == 2
    assert popup.bounding_box()["y"] >= 0
    page.locator("#bubble-pronounce").click()
    page.wait_for_timeout(80)
    assert audio == [{"text": "മരം"}]
    page.keyboard.press("Escape")
    expect(popup).to_have_class("definition-bubble hidden")
    second.hover()
    expect(popup).to_have_class("definition-bubble")
    assert len(requests) == 2
    page.mouse.move(5, 5)
    expect(popup).to_have_class("definition-bubble hidden")


def test_keyboard_context_cache_and_offline(reader):
    page, requests, audio, _ = reader
    words = page.locator(".word")
    for index in [2, 4, 2]:
        words.nth(index).focus()
        page.keyboard.press("Enter")
        expect(page.locator("#bubble-content")).to_contain_text("tree")
        page.keyboard.press("Escape")
        expect(words.nth(index)).to_be_focused()
    assert [req["context"] for req in requests] == ["മരം വളർന്നു.", "മരം വീണു."]
    assert not audio
    page.wait_for_timeout(150)
    page.reload()
    page.context.set_offline(True)
    page.locator("#output").fill("മരം വളർന്നു.")
    page.locator(".word").first.click()
    expect(page.locator("#bubble-content")).to_contain_text("tree")
    page.keyboard.press("Escape")
    page.locator(".word").last.click()
    expect(page.locator("#bubble-content")).to_contain_text("Internet connection required")
    assert len(requests) == 2


@pytest.mark.parametrize("reader", [True], indirect=True)
def test_touch_tap_and_keyboard_dismissal(reader):
    page, requests, audio, _ = reader
    page.locator(".word").nth(2).tap()
    expect(page.locator("#bubble-content")).to_contain_text("tree")
    assert len(requests) == 1 and not audio
    assert page.locator("#definition-bubble").bounding_box()["width"] <= 390
    page.keyboard.press("Escape")
    expect(page.locator("#definition-bubble")).to_have_class("definition-bubble hidden")
