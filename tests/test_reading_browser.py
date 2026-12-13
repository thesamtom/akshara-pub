"""Chrome microphone lifecycle, real audio graph with a synthetic input and mocked sockets."""
import json
import os
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

from backend.malayalam_sandhi import align_reading_sandhi

ROOT = Path(__file__).parents[1]
PASSAGE = "മരം വളർന്നു."


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        default = None if Path(pw.chromium.executable_path).exists() else "chrome"
        instance = pw.chromium.launch(channel=os.getenv("AKSHARA_BROWSER", default))
        yield instance
        instance.close()


@pytest.fixture
def reader(browser, request):
    origin = getattr(request, "param", "https://reading.example")
    context = browser.new_context(service_workers="block")
    page = context.new_page()
    page.set_default_timeout(6000)
    sockets, frames, signals, reports = [], [], [], []

    def route(r):
        for asset in ("config.js", "static/backend.js", "static/reading-evaluation.js"):
            if r.request.url.endswith("/" + asset):
                return r.fulfill(path=Path(__file__).parents[1] / asset)
        if r.request.url == origin + "/":
            return r.fulfill(path=ROOT / "index.html")
        if r.request.url.endswith("/api/tutor_feedback"):
            reports.append(r.request.post_data_json)
            return r.fulfill(json={"feedback_text": "Good effort."})
        return r.fulfill(json={})

    def connect(ws):
        sockets.append(ws)
        ws.on_message(lambda data: frames.append(len(data)) if isinstance(data,bytes) else signals.append(json.loads(data)))

    page.route("**/*", route)
    page.route_web_socket("**/ws/reading", connect)
    # Chromium loads worklet modules outside Playwright's page.route interception.
    # Use the exact local processor code on these mock HTTP and HTTPS origins.
    processor = (ROOT / "static/reading-capture.js").read_text(encoding="utf8")
    page.add_init_script("""
        if (window.AudioWorklet) {
            const load = AudioWorklet.prototype.addModule;
            AudioWorklet.prototype.addModule = async function(path) {
                if (path !== '/static/reading-capture.js') throw Error('Unexpected processor URL');
                const url = URL.createObjectURL(new Blob([%s], {type: 'application/javascript'}));
                try { await load.call(this, url); } finally { URL.revokeObjectURL(url); }
            };
        }
    """ % json.dumps(processor))
    page.goto(origin)
    page.locator("#output").fill(PASSAGE)
    if page.evaluate("isSecureContext"):
        page.evaluate("""() => {
          window.inputs = [];
          window.devices = ['built-in', 'headset'];
          navigator.mediaDevices.enumerateDevices = async () =>
            devices.map(deviceId => ({kind:'audioinput', deviceId, label:deviceId}));
          navigator.mediaDevices.getUserMedia = async constraints => {
            if (window.denial) throw new DOMException('test', window.denial);
            const audio = readingSession.context;
            const osc = audio.createOscillator();
            const destination = audio.createMediaStreamDestination();
            const gain = audio.createGain();
            gain.gain.value = window.initialLevel ?? 1;
            osc.connect(gain).connect(destination);
            osc.start();
            const track = destination.stream.getAudioTracks()[0];
            const deviceId = constraints.audio.deviceId?.exact || devices[0];
            const settings = track.getSettings.bind(track);
            track.getSettings = () => ({...settings(), deviceId});
            inputs.push({ audio, track, constraints, gain });
            return destination.stream;
          };
        }""")
    yield page,sockets,frames,signals,reports
    context.close()


def ready(page,sockets):
    page.locator("#reading").click()
    expect(page.locator("#mic-state")).to_contain_text("Connecting")
    page.wait_for_function("liveSocket?.readyState === WebSocket.OPEN")
    sockets[-1].send(json.dumps({"type":"ready"}))
    expect(page.locator("#reading")).to_have_text("Stop Reading")
    page.wait_for_function("readingSession.frames > 0 && document.querySelector('#mic-level').value > 0")
    return sockets[-1]


@pytest.mark.parametrize("rate",[44100,48000,16000])
def test_pcm_resampling_bounded_and_continuous(reader,rate):
    page = reader[0]
    stats = page.evaluate("""rate => {
        const sizes = [];
        const encoder = createPcmStream(rate, frame => sizes.push(frame.byteLength));
        const input = new Float32Array(rate);
        for (let i=0;i<rate;i+=1024) encoder.push(input.subarray(i,i+1024));
        encoder.flush();
        let bytes;
        const reference = createPcmStream(16000, frame => bytes = Array.from(new Uint8Array(frame)));
        reference.push([-2,-0.5,0,1,2]);
        reference.flush();
        return {sizes, bytes};
    }""",rate)
    assert stats["sizes"] == [3200]*10
    assert stats["bytes"] == [0,128,0,192,0,0,255,127,255,127]


@pytest.mark.parametrize("error,notice",[
    ("NotAllowedError","permission denied"),("NotFoundError","No microphone"),
    ("NotReadableError","Close other apps"),("AbortError","interrupted"),
])
def test_denial_and_device_handling(reader,error,notice):
    page,sockets,*_ = reader
    page.evaluate("name => window.denial=name",error)
    page.locator("#reading").click()
    expect(page.locator("#status")).to_contain_text(notice)
    expect(page.locator("#mic-panel")).to_be_hidden()
    assert not sockets


@pytest.mark.parametrize("reader",["http://localhost:8090","https://reading.example"],indirect=True)
def test_socket_readiness_transcripts_flush_and_restart(reader):
    page,sockets,frames,signals,reports = reader
    ws = ready(page,sockets)
    assert ws.url == page.url.replace("http","ws")+"ws/reading"
    assert frames and frames[0] == 3200
    assert page.evaluate("inputs[0].constraints.audio.channelCount.ideal === 1")
    assert page.evaluate("readingSession.processor instanceof AudioWorkletNode")
    def transcript(text,final,start):
        ws.send(json.dumps({"type":"transcript","text":text,"final":final,"start":start}))

    transcript("",True,0)
    transcript("മഴ",False,0)
    transcript("മരം",False,0)
    expect(page.locator("#captions-text")).to_have_text("മരം")
    assert page.evaluate("monkeytypeCurrentIndex") == 0
    transcript("മരം",True,0)
    transcript("മരം",True,0)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(1)
    assert page.evaluate("liveTranscript") == "മരം"
    assert page.evaluate("monkeytypeCurrentIndex") == 1
    page.locator("#reading").click()
    page.wait_for_timeout(250)
    assert not reports and signals == [{"type":"flush","final":True}]
    assert page.evaluate("inputs[0].track.readyState === 'ended' && inputs[0].audio.state === 'closed'")
    transcript("വളർന്നു.",True,1)
    ws.send('{"type":"drained"}')
    expect(page.locator(".monkeytype-summary")).to_be_visible()
    page.wait_for_timeout(100)
    assert reports[0]["correctWords"] == 2 and reports[0]["accuracy"] == 100
    second = ready(page,sockets)
    assert len(sockets)==2 and page.evaluate("monkeytypeCurrentIndex === 0 && !liveTranscript")
    # A short substitution must not be absorbed into a long neighbour.
    second.send(json.dumps({"type":"transcript","text":"ആന വളർന്നു","start":0,"final":True}))
    expect(page.locator(".monkeytype-word.incorrect")).to_have_count(1)
    second.close(code=1011)
    expect(page.locator("#status")).to_contain_text("connection lost")
    assert page.evaluate("inputs.every(x=>x.track.readyState==='ended')")


def test_pause_resume_and_disconnect(reader):
    page,sockets,frames,signals,_ = reader
    ws = ready(page,sockets)
    page.locator("#mic-pause").click()
    page.wait_for_timeout(300)
    assert signals == [{"type":"flush","final":False}]
    ws.send('{"type":"drained"}')
    expect(page.locator("#mic-pause")).to_have_text("Resume reading")
    sent = len(frames)
    page.wait_for_timeout(350)
    assert len(frames) == sent and not page.evaluate("inputs[0].track.enabled")
    page.locator("#mic-pause").click()
    page.wait_for_timeout(400)
    assert len(frames)>sent and len(sockets)==1
    page.evaluate("inputs[0].track.dispatchEvent(new Event('ended'))")
    expect(page.locator("#status")).to_contain_text("Microphone disconnected")


def test_no_upload_before_ready_and_offline_cleanup(reader):
    page,sockets,frames,*_ = reader
    page.locator("#reading").click()
    expect(page.locator("#mic-state")).to_contain_text("Connecting")
    page.wait_for_timeout(500)
    assert len(sockets)==1 and not frames
    page.context.set_offline(True)
    expect(page.locator("#reading")).to_be_disabled()
    expect(page.locator("#status")).to_contain_text("Offline Mode")
    assert page.evaluate("inputs[0].track.readyState === 'ended'")


@pytest.mark.parametrize("reader",["http://reading.example"],indirect=True)
def test_insecure_origin(reader):
    page,sockets,*_ = reader
    page.locator("#reading").click()
    expect(page.locator("#status")).to_contain_text("requires HTTPS")
    assert not sockets


def test_quiet_input_before_ready_and_silent_pause(reader):
    page, sockets, frames, *_ = reader
    page.evaluate("window.initialLevel = 0.00006")
    page.locator("#reading").click()
    page.wait_for_function("liveSocket?.readyState === WebSocket.OPEN && micLevel.value > 0.08")
    assert not frames
    assert page.evaluate("0 < readingSession.monitor.rms && readingSession.monitor.rms < 0.0001")
    sockets[0].send('{"type":"ready"}')
    page.wait_for_function("readingSession.frames >= 4")
    quiet = page.evaluate("micLevel.value")
    page.evaluate("inputs[0].gain.gain.value = 0.25")
    page.wait_for_function("micLevel.value > 0.65")
    assert quiet < page.evaluate("micLevel.value")
    sockets[0].send('{"type":"activity","signal":"START_SPEECH"}')
    expect(page.locator("#mic-state")).to_have_text("Voice detected")
    page.evaluate("inputs[0].gain.gain.value = 0")
    sockets[0].send('{"type":"activity","signal":"END_SPEECH"}')
    expect(page.locator("#mic-state")).to_have_text("Processing speech…")
    # If the provider does not return a transcript, resume local status.
    page.wait_for_timeout(5200)
    expect(page.locator("#mic-state")).to_have_text("Listening — waiting for speech.")
    assert page.evaluate("micLevel.value === 0 && readingSession.monitor.callbacks > 10")
    assert len(frames) > 10


def test_device_selection_changes_and_releases_previous_input(reader):
    page, sockets, *_ = reader
    ready(page, sockets)
    selector = page.locator("#mic-input")
    selector.select_option("headset")
    page.wait_for_function("inputs.length === 2 && inputs[0].track.readyState === 'ended'")
    assert page.evaluate("inputs[1].constraints.audio.deviceId.exact") == "headset"
    assert len(sockets) == 1
    page.evaluate("devices.push('usb'); navigator.mediaDevices.dispatchEvent(new Event('devicechange'))")
    expect(selector.locator("option")).to_have_count(3)
    page.wait_for_function("micLevel.value > 0.1")
    page.evaluate("inputs[1].track.enabled = false")
    expect(page.locator("#mic-state")).to_contain_text("muted")
    assert page.evaluate("micLevel.value") == 0
    page.evaluate("inputs[1].track.enabled = true")
    page.wait_for_function("micLevel.value > 0.1")


def test_suspended_context_is_recoverable(reader):
    page, sockets, *_ = reader
    ready(page, sockets)
    page.evaluate("inputs[0].audio.suspend()")
    expect(page.locator("#mic-state")).to_contain_text("suspended")
    page.locator("#mic-resume").click()
    page.wait_for_function("micLevel.value > 0 && readingSession.context.state === 'running'")
    expect(page.locator("#mic-resume")).to_be_hidden()


def test_missing_callbacks_not_silence(reader):
    page, sockets, *_ = reader
    ready(page, sockets)
    page.evaluate("""() => {
        readingSession.source.disconnect();
        readingSession.monitor.started -= 6000;
        readingSession.monitor.lastCallback -= 6000;
        updateMicStatus(readingSession, performance.now());
    }""")
    expect(page.locator("#mic-state")).to_contain_text("No audio samples received")

def test_shared_reading_alignment_contract(reader):
    page = reader[0]
    cases = json.loads((ROOT / "tests/reading_cases.json").read_text(encoding="utf8"))
    results = page.evaluate("""cases => cases.map(c => {
      const expected = normalizedWords(c.expected), spoken = normalizedWords(c.spoken);
      const result = alignReadingDP(expected, spoken);
      const cache = {};
      for (let i = 0; i <= spoken.length; i++) {
        const segment = spoken.slice(0, i);
        const incremental = alignReadingDP(expected, segment, 0.70, cache);
        if (JSON.stringify(incremental) !== JSON.stringify(alignReadingDP(expected, segment))) {
          throw Error('Incremental mismatch on ' + c.id);
        }
      }
      return {...result, stats: readingStats(result.expected_status, result.spoken_status)};
    })""", cases)
    for case, result in zip(cases, results, strict=True):
        assert result["expected_status"] == case["states"], case["id"]
        assert result["spoken_status"] == case["spoken_states"], case["id"]
        assert result["current_index"] == len(case["states"]) - case["states"].count("unread")
        assert result["stats"]["accuracy"] == case["accuracy"]
        assert result["stats"]["extra"] == case["spoken_states"].count("extra")
    assert page.evaluate("alignReadingDP(['പുസ്തകം'], ['പുസ്തക'], 0.95).expected_status") == ["incorrect"]


def test_browser_and_python_match_reasons_on_text_and_sarvam_samples(reader):
    page = reader[0]
    cases = json.loads((ROOT / "tests/reading_cases.json").read_text(encoding="utf8"))
    samples = json.loads((ROOT / "tests/sarvam_reading_samples.json").read_text(encoding="utf8"))
    for sample in samples:
        for preset, segments in sample.items():
            if isinstance(segments, list):
                cases.append({"id": sample["id"] + preset, "expected": sample["reference"],
                              "spoken": " ".join(segments)})
    results = page.evaluate("""cases => cases.map(c => {
      output.value = c.expected;
      const trace = evaluationTrace({evaluationDebug: true}, c.spoken, true);
      return alignReadingDP(normalizedWords(c.expected), normalizedWords(c.spoken), 0.70, null, trace);
    })""", cases)
    for case, result in zip(cases, results, strict=True):
        api = align_reading_sandhi(case["expected"], case["spoken"], diagnostics=True)
        for key in ("expected_status", "spoken_status", "current_index", "diagnostics"):
            assert result[key] == api[key], case["id"]
        indices = [r["expected_index"] for r in result["diagnostics"] if r["expected"]]
        assert indices == list(range(api["current_index"])), case["id"]


def send_transcript(ws, text, start, final=True):
    ws.send(json.dumps({"type": "transcript", "text": text, "start": start, "final": final}))


def test_interim_revision_and_confirmed_correction(reader):
    page, sockets, *_ = reader
    page.locator("#output").fill("പുസ്തകം മേശപ്പുറത്തുണ്ട്.")
    ws = ready(page, sockets)
    first = page.locator(".monkeytype-word").first
    send_transcript(ws, "പു", 0, False)
    expect(page.locator("#captions-text")).to_have_text("പു")
    expect(page.locator(".monkeytype-word.incorrect")).to_have_count(0)
    send_transcript(ws, "പുസ്തക", 0, False)
    expect(page.locator(".monkeytype-word.partial.provisional")).to_have_count(1)
    send_transcript(ws, "പുസ്തകം", 0, False)
    expect(page.locator(".monkeytype-word.correct.provisional")).to_have_count(1)
    assert page.evaluate("monkeytypeStatus") == ["unread", "unread"]
    assert page.evaluate("monkeytypeCurrentIndex") == 0
    send_transcript(ws, "പുസ്തക", 0)
    expect(page.locator(".monkeytype-word.partial:not(.provisional)")).to_have_count(1)
    expect(first).to_have_attribute("aria-label", "പുസ്തകം, Partially correct")
    assert page.evaluate("monkeytypeCurrentIndex") == 1
    send_transcript(ws, "പുസ്തകം", 0)
    send_transcript(ws, "പുസ്തകം", 0)
    send_transcript(ws, "ആന", 0, False)  # late interim for a confirmed segment
    send_transcript(ws, "", 1)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(1)
    expect(page.locator(".monkeytype-word.active")).to_have_text("മേശപ്പുറത്തുണ്ട്")
    assert page.evaluate("liveTranscript") == "പുസ്തകം"
    assert page.evaluate("monkeytypeSpokenStatus") == ["correct"]


def test_skips_highlights_and_early_report(reader):
    page, sockets, frames, signals, reports = reader
    page.locator("#output").fill("അവൻ പുസ്തകം ഇന്ന് പൂവ് സ്കൂളിൽ പോയി.")
    ws = ready(page, sockets)
    send_transcript(ws, "അവൻ പുസ്തക ആന", 0)
    expect(page.locator(".monkeytype-word.active")).to_have_text("പൂവ്")
    send_transcript(ws, "സ്കൂളിൽ", 2, False)
    expect(page.locator(".monkeytype-word.provisional")).to_have_text("സ്കൂളിൽ")
    expect(page.locator(".monkeytype-word.skipped")).to_have_count(0)
    send_transcript(ws, "സ്കൂളിൽ", 2)
    send_transcript(ws, "സ്കൂളിൽ", 2)
    expect(page.locator(".monkeytype-word.skipped")).to_have_text("പൂവ്")
    expect(page.locator(".monkeytype-word.incorrect")).to_have_text("ഇന്ന്")
    expect(page.locator(".monkeytype-word.active")).to_have_text("പോയി")
    assert page.evaluate("monkeytypeCurrentIndex") == 5
    states = ["correct", "partial", "incorrect", "skipped", "correct", "unread"]
    assert page.evaluate("monkeytypeStatus") == states
    # Wait for the 120 ms background transitions to settle.
    page.evaluate("""() => Promise.all(Array.from(document.querySelectorAll('.monkeytype-word'))
        .flatMap(word => word.getAnimations().map(animation => animation.finished)))""")
    assert page.locator(".monkeytype-word").evaluate_all(
        "els => els.map(el => getComputedStyle(el).backgroundColor)") == [
            "rgb(53, 84, 66)", "rgb(101, 87, 47)", "rgb(99, 60, 56)",
            "rgb(99, 60, 56)", "rgb(53, 84, 66)", "rgba(0, 0, 0, 0)"]
    page.evaluate("setTheme('light')")
    expect(page.locator(".monkeytype-word.active")).to_have_css("outline-color", "rgb(83, 74, 183)")
    page.evaluate("setTheme('dark')")
    expect(page.locator(".monkeytype-word.active")).to_have_css("outline-color", "rgb(169, 165, 216)")
    send_transcript(ws, "പോയി", 3, False)
    expect(page.locator(".monkeytype-word.provisional")).to_have_text("പോയി")
    page.evaluate("monkeytypeStartTime = Date.now() - 60000")
    page.locator("#reading").click()
    page.wait_for_function("readingSession?.capturing === false")
    ws.send('{"type":"drained"}')
    expect(page.locator(".monkeytype-summary")).to_be_visible()
    expect(page.locator(".result-word.unread")).to_have_text("പോയി")
    expect(page.locator(".result-word.skipped")).to_have_text("പൂവ്")
    assert page.locator(".difficult-word-badge").all_text_contents() == ["പുസ്തകം", "ഇന്ന്", "പൂവ്"]
    assert page.locator(".summary-card .value").all_text_contents() == [
        "42%", "6", "2", "1", "1", "1", "1", "0", "1m 0s", "4 WPM"]
    expect(page.locator("#tutor-feedback-text")).to_have_text("Good effort.")
    report = reports[0]
    assert report["accuracy"] == 42 and report["skippedWordList"] == ["പൂവ്"]
    assert report["incorrectWordList"] == ["ഇന്ന്"] and report["partialWordList"] == ["പുസ്തകം"]
    assert report["unreadWords"] == 1 and report["extraWords"] == 0


def test_confirmed_skip_and_resynchronization(reader):
    page, sockets, *_ = reader
    page.locator("#output").fill("അവൻ ഇന്ന് രാവിലെ സ്കൂളിൽ പോയി.")
    ws = ready(page, sockets)
    send_transcript(ws, "അവൻ", 0)
    expect(page.locator(".monkeytype-word.active")).to_have_text("ഇന്ന്")
    send_transcript(ws, "സ്കൂളിൽ", 2)
    expect(page.locator(".monkeytype-word.active")).to_have_text("പോയി")
    assert page.evaluate("monkeytypeStatus") == ["correct", "skipped", "skipped", "correct", "unread"]
    send_transcript(ws, "പോയി", 3)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(3)
    expect(page.locator(".monkeytype-word.active")).to_have_count(0)
    assert page.evaluate("monkeytypeCurrentIndex") == 5


def test_live_dictionary_preserves_word_anchors_and_states(reader):
    page, sockets, *_ = reader
    page.locator("#output").fill("അവൻ പുസ്തകം ഇന്ന് പൂവ് സ്കൂളിൽ പോയി.")
    ws = ready(page, sockets)
    send_transcript(ws, "അവൻ പുസ്തക ആന സ്കൂളിൽ", 0)
    expect(page.locator(".monkeytype-word.active")).to_have_text("പോയി")
    before = page.evaluate("monkeytypeStatus")
    requests = []

    def lookup(route):
        word = route.request.post_data_json["word"]
        requests.append(word)
        route.fulfill(json={"word": word, "definition": "test meaning", "found": True,
                            "provider": "openai", "cache_ttl": 1000})

    page.route("**/api/define", lookup)
    for state, word in [("correct", "അവൻ"), ("incorrect", "ഇന്ന്"), ("skipped", "പൂവ്"),
                        ("unread", "പോയി"), ("partial", "പുസ്തകം")]:
        page.locator(".monkeytype-word." + state).first.hover()
        expect(page.locator("#definition-bubble")).to_be_visible()
        expect(page.locator("#bubble-content")).to_contain_text("test meaning")
        assert requests[-1] == word
        assert page.evaluate("monkeytypeStatus") == before
        if state != "partial":
            page.keyboard.press("Escape")
            expect(page.locator("#definition-bubble")).to_be_hidden()
    send_transcript(ws, "പോയി", 1)
    expect(page.locator(".monkeytype-word.active")).to_have_count(0)
    expect(page.locator("#definition-bubble")).to_be_visible()
    assert page.evaluate("selectedWord.isConnected && selectedWord.classList.contains('partial')")

def test_sandhi_across_segments_and_extra_spoken_word(reader):
    page, sockets, _, _, reports = reader
    page.locator("#output").fill("പുസ്തകം മേശപ്പുറത്തുണ്ട്.")
    ws = ready(page, sockets)
    send_transcript(ws, "പുസ്തകം മേശപ്പുറത്ത്", 0)
    expect(page.locator(".monkeytype-word.partial")).to_have_text("മേശപ്പുറത്തുണ്ട്")
    send_transcript(ws, "ഉണ്ട്", 1)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(2)
    send_transcript(ws, "പിന്നെ", 2)
    page.wait_for_function("monkeytypeSpokenStatus.at(-1) === 'extra'")
    page.locator("#reading").click()
    page.wait_for_function("readingSession?.capturing === false")
    ws.send('{"type":"drained"}')
    expect(page.locator("#tutor-feedback-text")).to_have_text("Good effort.")
    assert reports[0]["extraWords"] == 1 and reports[0]["accuracy"] == 100
    assert reports[0]["incorrectWords"] == reports[0]["skippedWords"] == 0
    expect(page.locator("#practice-difficult-btn")).to_have_count(0)


def test_correction_across_final_segments_excludes_retry_from_report(reader):
    page, sockets, _, _, reports = reader
    page.locator("#output").fill("പുസ്തകം മേശപ്പുറത്തുണ്ട്.")
    ws = ready(page, sockets)
    send_transcript(ws, "പുസ്തക", 0)
    expect(page.locator(".monkeytype-word.partial")).to_have_count(1)
    send_transcript(ws, "പുസ്തകം", 1, False)
    expect(page.locator(".monkeytype-word.provisional.correct")).to_have_text("പുസ്തകം")
    assert page.evaluate("monkeytypeStatus") == ["partial", "unread"]
    send_transcript(ws, "പുസ്തകം മേശപ്പുറത്ത്", 1)
    expect(page.locator(".monkeytype-word.partial")).to_have_text("മേശപ്പുറത്തുണ്ട്")
    send_transcript(ws, "ഉണ്ട്", 2, False)
    expect(page.locator(".monkeytype-word.provisional.correct")).to_have_text("മേശപ്പുറത്തുണ്ട്")
    assert page.evaluate("monkeytypeStatus") == ["correct", "partial"]
    send_transcript(ws, "ഉണ്ട്", 2)
    expect(page.locator(".monkeytype-word.correct:not(.provisional)")).to_have_count(2)
    assert page.evaluate("monkeytypeSpokenStatus") == ["retry", "correct", "correct", "correct"]
    page.locator("#reading").click()
    page.wait_for_function("readingSession?.capturing === false")
    ws.send('{"type":"drained"}')
    expect(page.locator("#tutor-feedback-text")).to_have_text("Good effort.")
    assert reports[0]["correctWords"] == 2 and reports[0]["accuracy"] == 100
    assert reports[0]["extraWords"] == reports[0]["partialWords"] == 0
    assert not reports[0]["partialWordList"]
    expect(page.locator(".result-word.correct")).to_have_count(2)


def test_revised_finals_reorder_and_ignore_stale_events(reader):
    page, sockets, *_ = reader
    page.locator("#output").fill("പുസ്തകം വായിച്ചു ഇന്ന്")
    ws = ready(page, sockets)

    def event(text, start, revision, final=True):
        ws.send(json.dumps({"type": "transcript", "text": text, "start": start,
                            "revision": revision, "final": final}))

    event("വായിച്ചു", 2, 1)
    event("പുസ്തക", 0, 1)
    expect(page.locator(".monkeytype-word.partial")).to_have_text("പുസ്തകം")
    event("പുസ്തകം", 0, 2)
    event("പുസ്തക", 0, 1)
    event("പുസ്തക", 0, 3, False)
    event("ആന", 1, 2, False)
    event("ഇന്ന്", 3, 3, False)
    event("മരം", 3, 1, False)
    expect(page.locator(".monkeytype-word.provisional.correct")).to_have_text("ഇന്ന്")
    assert page.evaluate("monkeytypeCurrentIndex") == 2
    assert page.evaluate("liveTranscript") == "പുസ്തകം വായിച്ചു"
    event("", 3, 4)
    expect(page.locator(".monkeytype-word.provisional")).to_have_count(0)
    assert page.evaluate("monkeytypeStatus") == ["correct", "correct", "unread"]
    event("ഇന്ന്", 3, 5)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(3)
    assert page.evaluate("monkeytypeCurrentIndex") == 3


def test_duplicate_idless_and_intentional_repeat(reader):
    page, sockets, *_ = reader
    page.locator("#output").fill("വാ വാ ഇവിടെ")
    ws = ready(page, sockets)
    send_transcript(ws, "വാ", None)
    send_transcript(ws, "വാ!", None)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(1)
    ws.send('{"type":"activity","signal":"START_SPEECH"}')
    send_transcript(ws, "വാ", None)
    send_transcript(ws, "ഇവിടെ", None)
    expect(page.locator(".monkeytype-word.correct")).to_have_count(3)
    assert page.evaluate("monkeytypeSpokenStatus") == ["correct"] * 3


@pytest.mark.parametrize("reader,enabled", [
    ("http://127.0.0.1:8000", True), ("https://reading.example", False)
], indirect=["reader"])
def test_diagnostics_are_tab_local_and_never_enabled_on_public_origins(reader, enabled):
    page, sockets, *_ = reader
    page.evaluate("""() => {
        sessionStorage.setItem('akshara-evaluation-debug', 'true');
        window.traces = [];
        console.table = value => traces.push(value);
    }""")
    page.locator("#output").fill("അവന്‍ അർഥം പറഞ്ഞു.")
    ws = ready(page, sockets)
    send_transcript(ws, "അവൻ അർത്ഥം", 0, False)
    send_transcript(ws, "അവൻ അർത്ഥം പറഞ്ഞു", 0)
    expect(page.locator(".monkeytype-word.correct:not(.provisional)")).to_have_count(3)
    traces = page.evaluate("traces")
    if enabled:
        assert len(traces) == 2
        assert traces[0][0]["transcript"] == "partial"
        assert traces[1][0]["expected"] == "അവന്‍"
        assert traces[1][0]["normalized_expected"] == "അവൻ"
        assert traces[1][1]["rules"] == ["rtha"]
        assert traces[1][1]["recognized"] == "അർത്ഥം"
        assert traces[1][1]["status"] == "correct"
        assert traces[1][1]["transcript"] == "final"
    else:
        assert not traces
