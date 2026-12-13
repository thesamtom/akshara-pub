from __future__ import annotations

import io
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError

import pytest
from fastapi.testclient import TestClient

import definitions
import server

client = TestClient(server.app)
WORD = "മരം"
SENTENCE = "ഇതൊരു മരം."


def response(word=WORD, meaning="tree", entries=None):
    if entries is None:
        entries = [{"partOfSpeech": "noun", "senses": [{"definition": meaning}]}]
    return io.BytesIO(json.dumps({"word": word, "entries": entries}).encode())


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(definitions, "DB_PATH", str(tmp_path / "cache.db"))
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_DICTIONARY_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(definitions, "_ai_blocked_until", 0)
    monkeypatch.setenv("DICTIONARY_REQUESTS_PER_MINUTE", "30")
    monkeypatch.setenv("DICTIONARY_NEGATIVE_TTL_SECONDS", "3600")
    monkeypatch.setattr(server, "_rate_counts", {})
    monkeypatch.setattr(definitions, "_blocked_until", 0)
    monkeypatch.setattr(definitions, "_requests", 0)
    definitions.init_db()


@pytest.fixture
def provider(monkeypatch):
    from unittest.mock import Mock
    request = Mock(side_effect=AssertionError("Unexpected external request"))
    monkeypatch.setattr(definitions, "urlopen", request)
    return request


def test_dictionary_parsing_and_cache(provider):
    provider.side_effect = [response(entries=[
        {"partOfSpeech": "noun", "pronunciations": [{"type": "ipa", "text": "/mɐɾɐm/"}],
         "forms": [{"word": "maraṁ", "tags": ["romanization"]}, {"word": "മരങ്ങൾ"}],
         "senses": [{"definition": "tree", "synonyms": ["വൃക്ഷം"], "examples": [SENTENCE],
                     "translations": [{"language": {"code": "ml"}, "word": "വൃക്ഷം"}],
                     "subsenses": [{"definition": "wood"}]}]},
        {"senses": [{"definition": "drum", "antonyms": ["example"]}]},
    ])]
    result = client.post("/api/define", json={"word": "“മരം!”", "context": SENTENCE}).json()
    req = provider.call_args.args[0]
    assert req.full_url == "https://freedictionaryapi.com/api/v1/entries/ml/%E0%B4%AE%E0%B4%B0%E0%B4%82?translations=true"
    assert req.get_method() == "GET" and req.data is None and "Authorization" not in req.headers
    assert result["definition"] == "tree"
    assert result["definitions"] == ["tree", "wood", "drum"]
    assert result["definition_ml"] == "വൃക്ഷം" and result["synonyms"] == ["വൃക്ഷം"]
    assert result["antonyms"] == ["example"] and result["examples"] == [SENTENCE]
    assert result["forms"] == ["മരങ്ങൾ"] and result["romanization"] == "maraṁ"
    assert result["ipa"] == "/mɐɾɐm/" and result["part_of_speech"] == "noun"
    assert result["license"]["name"] == "CC BY-SA 4.0" and "/wiki/" in result["source_url"]
    assert result["provider"] == client.get("/api/health").json()["dictionary_provider"]
    assert client.get("/api/define", params={"word": WORD}).json()["definition"] == "tree"
    provider.assert_called_once()


def test_legacy_spelling_then_normalized(provider):
    provider.side_effect = [response("അവൻ", entries=[]), response("അവൻ", "he")]
    assert definitions.lookup_word("അവന്\u200d")["definition"] == "he"
    assert definitions.lookup_word("അവൻ")["definition"] == "he"
    assert provider.call_count == 2


def test_sqlite_cache_evicts_oldest_and_preserves_recent_hits(monkeypatch):
    monkeypatch.setenv("DICTIONARY_CACHE_MAX_ROWS", "2")
    keys = [definitions.CacheKey(word) for word in ("മരം", "പുസ്തകം", "ആന")]
    for key in keys:
        definitions._write_cache(key, {"word": key.word, "entries": [
            {"partOfSpeech": "noun", "senses": [{"definition": "test meaning"}]}]})
    with sqlite3.connect(definitions.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM dictionary_entries").fetchone()[0] == 2
    assert definitions._read_cache(keys[0]) is None
    assert all(definitions._read_cache(key)["found"] for key in keys[1:])


def test_sqlite_cache_removes_expired_rows():
    old = definitions.CacheKey("മരം")
    current = definitions.CacheKey("ആന")
    definitions._write_cache(old, {"word": old.word, "entries": []})
    with sqlite3.connect(definitions.DB_PATH) as conn:
        conn.execute("UPDATE dictionary_entries SET generated_at=0")
    definitions._write_cache(current, {"word": current.word, "entries": []})
    with sqlite3.connect(definitions.DB_PATH) as conn:
        assert conn.execute("SELECT cache_key FROM dictionary_entries").fetchall() == [(current.id,)]


def test_sqlite_cache_does_not_store_oversized_entries():
    key = definitions.CacheKey("മരം")
    definitions._write_cache(key, {"word": key.word, "entries": [], "extra": "x" * 65536})
    with sqlite3.connect(definitions.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM dictionary_entries").fetchone()[0] == 0


def test_negative_ttl_and_legacy_isolation(provider):
    with sqlite3.connect(definitions.DB_PATH) as conn:
        conn.execute("CREATE TABLE contextual_definitions (word TEXT, provider TEXT, entry TEXT)")
        conn.execute("INSERT INTO contextual_definitions VALUES (?, 'openai', 'old')", (WORD,))
    provider.side_effect = [response(entries=[]), response()]
    assert not definitions.lookup_word(WORD)["found"]
    assert not definitions.lookup_word(WORD)["found"]
    with sqlite3.connect(definitions.DB_PATH) as conn:
        assert conn.execute("SELECT entry FROM contextual_definitions").fetchone() == ("old",)
        conn.execute("UPDATE dictionary_entries SET generated_at=0")
    assert definitions.lookup_word(WORD)["found"]
    provider.assert_called()
    assert provider.call_count == 2


@pytest.mark.parametrize("failure,code", [
    (io.BytesIO(b"broken"), "invalid_response"),
    (io.BytesIO(b"{}"), "invalid_response"),
    (URLError("reset"), "network_unavailable"),
    (TimeoutError(), "timeout"),
])
def test_transient_failure_is_not_cached(provider, failure, code):
    provider.side_effect = [failure, response()]
    assert definitions.lookup_word(WORD)["error"] == code
    assert definitions.lookup_word(WORD)["found"]


def test_server_error_retried_once(provider, monkeypatch):
    monkeypatch.setattr(definitions.time, "sleep", lambda _: None)
    provider.side_effect = [HTTPError("url", 503, "down", {}, None) for _ in range(2)] + [response()]
    assert definitions.lookup_word(WORD)["error"] == "provider_failure"
    assert definitions.lookup_word(WORD)["found"]
    assert provider.call_count == 3


def test_rate_limit_allows_cache_and_blocks_retries(provider, monkeypatch):
    provider.side_effect = [response(), HTTPError("url", 429, "slow", {"Retry-After": "60"}, None), response("ആന", "elephant")]
    definitions.lookup_word(WORD)
    result = client.post("/api/define", json={"word": "ആന"})
    assert result.status_code == 429 and result.headers["Retry-After"] == "60"
    assert definitions.lookup_word(WORD)["found"]
    assert definitions.lookup_word("ആന")["error"] == "provider_rate_limited"
    assert provider.call_count == 2
    monkeypatch.setattr(definitions, "_blocked_until", 0)
    assert definitions.lookup_word("ആന")["found"]


def test_root_lookup(provider):
    provider.side_effect = [response("മരങ്ങൾ", entries=[]), response()]
    result = definitions.lookup_word("മരങ്ങൾ")
    assert result["partial_match"] and result["root_word"] == WORD
    assert result["components"][0]["definition"] == "tree"
    assert definitions.lookup_word(WORD)["definition"] == "tree"
    assert provider.call_count == 2


def test_supabase_write_hit_and_local_promotion(provider, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://cache.example")
    monkeypatch.setenv("SUPABASE_KEY", "mock-cache-key")
    remote_rows = []

    def transport(request, **kwargs):
        if request.full_url.startswith("https://freedictionaryapi.com/"):
            return response()
        assert request.headers["Apikey"] == "mock-cache-key"
        if request.get_method() == "POST":
            remote_rows.append(json.loads(request.data))
        return io.BytesIO(json.dumps(remote_rows).encode())

    provider.side_effect = transport
    assert definitions.lookup_word(WORD, SENTENCE)["found"]
    assert remote_rows[0]["provider"] == "freedictionaryapi"
    assert remote_rows[0]["language"] == "ml" and "context" not in remote_rows[0]
    assert remote_rows[0]["generated_at"] > 0
    assert remote_rows[0]["schema_version"] == definitions.SCHEMA_VERSION
    assert provider.call_count == 3
    assert definitions.lookup_word(WORD, SENTENCE)["found"]
    assert provider.call_count == 3
    with sqlite3.connect(definitions.DB_PATH) as conn:
        conn.execute("DELETE FROM dictionary_entries")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert definitions.lookup_word(WORD, SENTENCE)["found"]
    assert provider.call_count == 4
    assert definitions.lookup_word(WORD, SENTENCE)["found"]
    assert provider.call_count == 4


def test_supabase_failure_uses_dictionary_and_sqlite(provider, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://cache.example")
    monkeypatch.setenv("SUPABASE_KEY", "mock-cache-key")
    provider.side_effect = [URLError("remote down"), response(), URLError("remote down")]
    assert definitions.lookup_word(WORD)["found"]
    assert definitions.lookup_word(WORD)["found"]
    assert provider.call_count == 3


def test_duplicate_requests_share_inflight_result(provider, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    waiting = threading.Event()
    future_class = definitions.Future

    class ObservedFuture(future_class):
        def result(self, timeout=None):
            if not self.done():
                waiting.set()
            return super().result(timeout)

    def slow_provider(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return response()

    monkeypatch.setattr(definitions, "Future", ObservedFuture)
    provider.side_effect = slow_provider
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(definitions.lookup_word, WORD, SENTENCE)
        try:
            assert started.wait(5)
            second = pool.submit(definitions.lookup_word, WORD, SENTENCE)
            assert waiting.wait(5)
        finally:
            release.set()
        assert first.result() == second.result()
    provider.assert_called_once()


def test_definition_limits_and_per_client_rate_limit(provider, monkeypatch):
    monkeypatch.setattr(server, "time", type("Clock", (), {"monotonic": staticmethod(lambda: 120)}))
    assert client.post("/api/define", json={"word": "two words"}).status_code == 422
    assert client.post("/api/define", json={"word": WORD, "context": "x" * 481}).status_code == 422
    assert client.post("/api/define", json={"word": "x" * 9000}).status_code == 413
    assert client.post("/api/define", content=WORD.encode()).status_code == 415
    monkeypatch.setenv("DICTIONARY_REQUESTS_PER_MINUTE", "4")
    blocked = client.get("/api/define", params={"word": WORD})
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    provider.assert_not_called()


@pytest.mark.parametrize("path", ["/.env", "/%2eenv", "/cache.db", "/server.py", "/definitions.py",
                                  "/.git/config", "/backend/malayalam_sandhi.py", "/docs/prd/",
                                  "/ocr/tessdata/mal.traineddata", "/static/tesseract/private.key"])
def test_private_assets_are_not_served(path):
    assert client.get(path).status_code == 404
    assert client.head(path).status_code == 404


def test_pwa_asset_urls_and_types():
    assert client.get("/").status_code == 200
    assert client.get("/index.html").status_code == 200
    assert "no-store" in client.head("/sw.js").headers["cache-control"]
    assert client.head("/manifest.json").headers["content-type"] == "application/json"
    assert client.head("/static/tesseract/tessdata/mal.traineddata.gz").headers["content-type"] == "application/gzip"
    assert client.head("/static/tesseract/tesseract-core.wasm").headers["content-type"] == "application/wasm"
    for asset in server.PUBLIC_ASSETS:
        assert client.head("/" + asset).status_code == 200


def test_unrelated_standalone_sense_is_excluded(provider):
    provider.side_effect = [
        response("അവനോട്", entries=[]), response("അവൻ", "he"), response("ഓട്", "bronze"),
    ]
    result = definitions.lookup_word("അവനോട്")
    assert result["partial_match"] and result["root_word"] == "അവൻ"
    assert "bronze" not in result["definition"]
    assert len(result["components"]) == 1


def test_missing_fields_and_explicit_source(provider):
    url = "https://en.wiktionary.org/wiki/%E0%B4%AE%E0%B4%B0%E0%B4%82#Malayalam"
    provider.side_effect = [io.BytesIO(json.dumps({
        "entries": [{"senses": [{"definition": "tree"}]}],
        "source": {"url": url, "license": definitions.LICENSE},
    }).encode())]
    data = definitions.lookup_word(WORD)
    assert data["source_url"] == url
    assert data["ipa"] is None and data["definition_ml"] is None
    assert data["examples"] == [] and not data["partial_match"]


def test_hourly_limit_and_reset(provider, monkeypatch):
    from types import SimpleNamespace
    clock = SimpleNamespace(time=lambda: 3599.5)
    monkeypatch.setattr(definitions, "time", clock)
    monkeypatch.setattr(definitions, "_hour", 0)
    monkeypatch.setattr(definitions, "_requests", 1000)
    assert definitions.lookup_word(WORD)["retry_after"] == 1
    provider.assert_not_called()
    clock.time = lambda: 3600
    provider.side_effect = [response()]
    assert definitions.lookup_word(WORD)["found"]
    assert definitions._requests == 1


def test_bounded_nonrecursive_probes(provider, monkeypatch):
    candidates = [(WORD, WORD), ("മര", "രം"), ("മര", "രം"), ("മറ", "രം"),
                  ("മന", "രം"), ("മല", "രം"), ("മറു", "രം")]
    monkeypatch.setattr(definitions, "split_known_suffixes", lambda _: candidates)
    provider.side_effect = lambda *args, **kwargs: io.BytesIO(b'{"entries":[]}')
    assert not definitions.lookup_word(WORD)["found"]
    urls = [call.args[0].full_url for call in provider.call_args_list]
    assert len(set(urls)) == len(urls) == 1 + definitions.MAX_COMPONENT_LOOKUPS


def ai_response(word, meaning, ml, **changes):
    entry = dict(word=word, found=True, definition=meaning, definition_ml=ml, root_word=None,
                 part_of_speech=None, grammatical_function=None, romanization=None,
                 components=[], example_ml=None, example_en=None, uncertain=False)
    entry.update(changes)
    return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(entry)}}]}).encode())


@pytest.fixture
def hybrid(provider, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "mock-ai-key")
    return provider


def test_exact_avoids_openai(hybrid):
    hybrid.side_effect = [response()]
    assert definitions.lookup_word(WORD, SENTENCE)["context_free"]
    assert definitions.lookup_word(WORD, "മരം വീണു.")["provider"] == definitions.PROVIDER
    hybrid.assert_called_once()


def test_only_selected_sentence_and_cached_without_key(hybrid, monkeypatch):
    hybrid.side_effect = [response(entries=[]), ai_response(WORD, "tree", "വൃക്ഷം")]
    result = definitions.lookup_word(WORD, "അവൻ വന്നു. മരം വളർന്നു. ഒരു പക്ഷി പാടി.")
    assert result["found"]
    body = json.loads(hybrid.call_args.args[0].data)
    assert json.loads(body["messages"][1]["content"])["sentence"] == "മരം വളർന്നു."
    monkeypatch.delenv("OPENAI_API_KEY")
    assert definitions.lookup_word(WORD, "മരം വളർന്നു.")["provider"] == "openai"
    assert hybrid.call_count == 2


@pytest.mark.parametrize("word,sentence,root,meaning,ml", [
    ("യാഥാർഥ്യമാക്കുന്നതിന്", "പാത യാഥാർഥ്യമാക്കുന്നതിന് ചർച്ചകൾ നടത്തി.", "യാഥാർഥ്യമാക്കുക",
     "in order to make it a reality", "നടപ്പാക്കാൻ"),
    ("പദ്ധതികൾക്കും", "എല്ലാ പദ്ധതികൾക്കും അനുമതി കിട്ടി.", "പദ്ധതി", "for the projects", "പദ്ധതികൾക്ക്"),
    ("ഭരണതലങ്ങളിലെ", "ഭരണതലങ്ങളിലെ കാലതാമസം ഒഴിവാക്കും.", "ഭരണതലം", "at administrative levels", "ഭരണത്തിന്റെ വിവിധ തലങ്ങളിൽ"),
    ("ഒഴിവാക്കുമെന്നും", "കാലതാമസം ഒഴിവാക്കുമെന്നും പറഞ്ഞു.", "ഒഴിവാക്കുക", "that it will also be avoided", "ഒഴിവാക്കും എന്നും"),
    ("മേശപ്പുറത്തുണ്ട്", "പുസ്തകം മേശപ്പുറത്തുണ്ട്.", "മേശപ്പുറത്ത്", "is on the table", "മേശയുടെ മുകളിൽ ഉണ്ട്"),
    ("മരത്തിന്റെ", "മരത്തിന്റെ ഇലകൾ വീണു.", "മരം", "of the tree", "മരത്തിന്റേത്"),
    ("വിദ്യാലയത്തിൽ", "അവൾ വിദ്യാലയത്തിൽ പോയി.", "വിദ്യാലയം", "at school", "സ്കൂളിൽ"),
    ("തുരങ്കപ്പാത", "തുരങ്കപ്പാത തുറന്നു.", "തുരങ്കം", "tunnel route", "തുരങ്കം വഴിയുള്ള പാത"),
    ("വന്നിട്ടില്ല", "അവൻ വന്നിട്ടില്ല.", "വന്നിട്ട്", "has not come", "ഇതുവരെ എത്തിയില്ല"),
])
def test_contextual_meaning_after_miss(hybrid, word, sentence, root, meaning, ml):
    def transport(req, **kwargs):
        if req.host == "freedictionaryapi.com":
            return io.BytesIO(b'{"entries":[]}')
        assert req.host == "api.openai.com"
        body = json.loads(req.data)
        assert body["response_format"]["json_schema"]["strict"]
        data = json.loads(body["messages"][1]["content"])
        assert data["word"] == data["normalized_word"] == word
        assert data["sentence"] == sentence and root in data["root_candidates"]
        return ai_response(word, meaning, ml, root_word=root)
    hybrid.side_effect = transport
    result = client.post("/api/define", json={"word":word,"context":sentence}).json()
    assert result["provider"] == "openai" and result["definition_ml"] == ml
    assert result["definition"] == meaning and not result["partial_match"]
    assert result["attribution"] == "AI-generated contextual meaning"
    count = hybrid.call_count
    assert client.get("/api/define",params={"word":word,"context":"  "+sentence}).json()["definition"] == meaning
    assert hybrid.call_count == count <= 2 + definitions.MAX_COMPONENT_LOOKUPS


def test_ambiguity_context_and_model_isolation(hybrid, monkeypatch):
    word = "അടി"
    hybrid.side_effect = [
        response(word, entries=[{"senses":[{"definition":"foot"},{"definition":"strike"}]}]),
        ai_response(word, "foot", "നീളത്തിന്റെ അളവ്"),
        ai_response(word, "strike", "പ്രഹരം"),
        ai_response(word, "a blow", "പ്രഹരം"),
    ]
    assert definitions.lookup_word(word, "അഞ്ച് അടി നീളം.")["definition"] == "foot"
    data = definitions.lookup_word(word, "അടി കിട്ടി.")
    assert data["definition"] == "strike" and data["dictionary_sources"][0]["word"] == word
    assert "dictionary evidence" in data["attribution"]
    assert definitions.lookup_word(word, "അഞ്ച്  അടി നീളം.")["definition"] == "foot"
    monkeypatch.setenv("OPENAI_DICTIONARY_MODEL", "other")
    assert definitions.lookup_word(word, "അടി കിട്ടി.")["definition"] == "a blow"
    assert hybrid.call_count == 4
    with sqlite3.connect(definitions.DB_PATH) as conn:
        rows = conn.execute("select entry from dictionary_entries where provider='openai'").fetchall()
        assert len(rows) == 3 and not any("അടി കിട്ടി." in row[0] for row in rows)


def test_old_empty_entries_rechecked_then_proper_name(hybrid):
    word = "കൊച്ചി"
    key = definitions.CacheKey(word)
    definitions._write_cache(key, {"word": word, "found": False, "entries": []})
    hybrid.side_effect = [HTTPError("url",404,"missing",{},None),
                          ai_response(word,"a place name","ഒരു സ്ഥലത്തിന്റെ പേര്",part_of_speech="proper noun")]
    assert definitions.lookup_word(word,"കൊച്ചി കാണാം.")["part_of_speech"] == "proper noun"
    assert hybrid.call_count == 2
    assert definitions._read_cache(key)["found"] is False


@pytest.mark.parametrize("error", [TimeoutError(), URLError("down"), HTTPError("url",429,"slow",{},None), io.BytesIO(b'{}')])
def test_free_provider_failure_uses_ai(hybrid, error):
    hybrid.side_effect = [error,ai_response(WORD,"tree","വൃക്ഷം")]
    assert definitions.lookup_word(WORD,SENTENCE)["provider"] == "openai"
    assert definitions.lookup_word(WORD,SENTENCE)["definition"] == "tree"
    assert hybrid.call_count == 2


@pytest.mark.parametrize("bad", [
    TimeoutError(), io.BytesIO(b'{'), ai_response("വേറെ","tree","വൃക്ഷം"),
    ai_response(WORD,"tree",""), ai_response(WORD,"tree","വൃക്ഷം",found="true"),
    ai_response(WORD,"tree","വൃക്ഷം",uncertain=True),
])
def test_invalid_ai_not_cached_and_free_miss_not_final(hybrid, bad):
    hybrid.side_effect = [response(entries=[]),bad,ai_response(WORD,"tree","വൃക്ഷം")]
    assert not definitions.lookup_word(WORD,SENTENCE)["found"]
    assert definitions.lookup_word(WORD,SENTENCE)["found"]
    assert hybrid.call_count == 3


def test_ai_quota_preserves_components(hybrid):
    hybrid.side_effect = [response("മരത്തിന്റെ",entries=[]),response(),HTTPError("url",429,"quota",{"Retry-After":"20"},None)]
    result = definitions.lookup_word("മരത്തിന്റെ", "മരത്തിന്റെ ഇലകൾ.")
    assert result["partial_match"] and result["components"][0]["definition"] == "tree"
    assert result["cache_ttl"] == 0
    assert definitions.lookup_word("മരത്തിന്റെ")["partial_match"]
    assert hybrid.call_count == 3


def test_shared_contextual_flight(hybrid):
    started, release = threading.Event(), threading.Event()
    def transport(req, **kwargs):
        if req.host == "freedictionaryapi.com":
            return response(entries=[])
        started.set()
        assert release.wait(5)
        return ai_response(WORD,"tree","വൃക്ഷം")
    hybrid.side_effect = transport
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(definitions.lookup_word, WORD, SENTENCE) for _ in range(4)]
        assert started.wait(5)
        release.set()
        assert all(x.result()["definition"] == "tree" for x in futures)
    assert hybrid.call_count == 2


def test_remote_ai_cache_promoted_and_context_not_stored(hybrid,monkeypatch):
    remote = {}
    def supabase(key,row=None):
        if row:
            remote[key.id]=row
        return remote.get(key.id)
    monkeypatch.setattr(definitions,"_supabase",supabase)
    hybrid.side_effect = [response(entries=[]), ai_response(WORD,"tree","വൃക്ഷം")]
    assert definitions.lookup_word(WORD,SENTENCE)["found"]
    assert len(remote) == 2 and SENTENCE not in json.dumps(remote,ensure_ascii=False)
    with sqlite3.connect(definitions.DB_PATH) as conn:
        conn.execute("DELETE FROM dictionary_entries")
    assert definitions.lookup_word(WORD,SENTENCE)["provider"] == "openai"
    assert hybrid.call_count == 2


def test_tutor_reuses_contextual_fallback(hybrid,monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setenv("SARVAM_TTS_API_KEY","")
    hybrid.side_effect = [response(entries=[]),ai_response(WORD,"tree","വൃക്ഷം")]
    assert definitions.lookup_word(WORD,SENTENCE)["found"]
    tutor = Mock(return_value=io.BytesIO(b'{"choices":[{"message":{"content":"Good!"}}]}'))
    monkeypatch.setattr(server, "urlopen", tutor)
    client.post("/api/tutor_feedback",json={"incorrectWordList":[WORD],"incorrectWordContexts":[{"word":WORD,"context":SENTENCE}]})
    report = json.loads(json.loads(tutor.call_args.args[0].data)["messages"][1]["content"])
    assert report["incorrectWordDefinitions"] == {WORD:"tree"}
    assert hybrid.call_count == 2
