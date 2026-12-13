"""Cache-first Malayalam dictionary with contextual fallback."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.client import HTTPException as HTTPTransportError
from math import ceil
from threading import BoundedSemaphore, Lock
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from backend.malayalam_sandhi import normalize_text, split_known_suffixes
from backend.contextual_dictionary import Meaning, make_request

logger = logging.getLogger("akshara.definitions")
DB_PATH = os.path.join(os.path.dirname(__file__), "cache.db")
SCHEMA_VERSION = 1
HYBRID_VERSION = 3
MAX_WORD = 80
MAX_CONTEXT = 480
MAX_BATCH = 4
TABLE = "dictionary_entries"
PROVIDER = "freedictionaryapi"
ATTRIBUTION = "Definitions via FreeDictionaryAPI.com"
LICENSE = {"name": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/"}
MAX_COMPONENT_LOOKUPS = 4


def setting(name: str, default: int, minimum: int = 1, maximum: int = 86400) -> int:
    try:
        value = int(os.environ.get(name, default))
        if minimum <= value <= maximum:
            return value
    except ValueError:
        pass
    logger.warning("Invalid dictionary setting %s, using default", name)
    return default


def strip_punctuation(value: str) -> str:
    word = value.strip()
    while word and unicodedata.category(word[0]).startswith("P"):
        word = word[1:].lstrip()
    while word and unicodedata.category(word[-1]).startswith("P"):
        word = word[:-1].rstrip()
    return word


def normalize_word(value: str) -> str:
    # Additional legacy chillus beyond the speech aligner's existing conversions.
    for legacy, chillu in (("ണ", "ൺ"), ("ക", "ൿ"), ("മ", "ൔ"), ("യ", "ൕ"), ("ഴ", "ൖ")):
        value = value.replace(legacy + "\u0d4d\u200d", chillu)
    return normalize_text(value)


class LookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    word: str = Field(max_length=MAX_WORD)
    context: str = Field(default="", max_length=MAX_CONTEXT)

    @field_validator("word")
    @classmethod
    def validate_word(cls, value: str) -> str:
        word = normalize_word(strip_punctuation(value))
        if not any(unicodedata.category(char).startswith("L") for char in word) or any(
            not unicodedata.category(char).startswith(("L", "M", "N")) and char not in "'-’"
            for char in word
        ):
            raise ValueError("Enter a single word.")
        return word

    @field_validator("context")
    @classmethod
    def validate_context(cls, value: str, info: ValidationInfo) -> str:
        if any(unicodedata.category(char) in {"Cc", "Cs"} and char not in "\t\r\n" for char in value):
            raise ValueError("Invalid sentence characters.")
        context = " ".join(normalize_word(value).split())
        # Older clients may send several sentences. Keep only the selected one's context.
        sentences = re.findall(r"[^.!?…。।॥]+[.!?…。।॥]*", context)
        if len(sentences) > 1:
            word = info.data.get("word")
            return next((s.strip() for s in sentences if word in re.findall(r"[\wഀ-ൿ]+", s)), "")
        return context


@dataclass(frozen=True)
class CacheKey:
    word: str
    spelling: str = ""
    model: str = ""
    context: str = ""

    @property
    def language(self) -> str:
        return "ml" if re.search(r"[ഀ-ൿ]", self.word) else "en"

    @property
    def id(self) -> str:
        data = json.dumps([PROVIDER, SCHEMA_VERSION, self.language, self.word, self.spelling])
        if self.model:
            data = json.dumps(["openai", HYBRID_VERSION, self.model, self.language, self.word, self.context])
        return hashlib.sha256(data.encode()).hexdigest()

    def metadata(self) -> dict:
        return {
            "cache_key": self.id, "word": self.word, "language": self.language,
            "schema_version": HYBRID_VERSION if self.model else SCHEMA_VERSION,
            "provider": "openai" if self.model else PROVIDER,
        }


def init_db() -> None:
    """Create a separate namespace, preserving any legacy cache table and its rows."""
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS dictionary_entries (
                    cache_key TEXT PRIMARY KEY,
                    word TEXT NOT NULL,
                    language TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    generated_at REAL NOT NULL,
                    entry TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS dictionary_entries_age ON dictionary_entries (generated_at)")
    except sqlite3.Error as error:
        logger.warning("Dictionary SQLite initialization failed (%s)", type(error).__name__)


def _sqlite_read(key: CacheKey):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM dictionary_entries WHERE cache_key = ?", (key.id,)).fetchone()
        if row:
            result = dict(row)
            result["entry"] = json.loads(result["entry"])
            return result
    return None


def _sqlite_write(row: dict) -> None:
    serialized = json.dumps(row["entry"], ensure_ascii=False)
    if len(serialized.encode("utf-8")) > 65536:
        return  # Serve large valid entries, but do not persist them locally.
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn, conn:
            conn.execute("""
                INSERT OR REPLACE INTO dictionary_entries
                (cache_key, word, language, schema_version, provider, generated_at, entry)
                VALUES (:cache_key, :word, :language, :schema_version, :provider, :generated_at, :entry)
            """, {**row, "entry": serialized})
            cutoff = time.time() - max(_ttl(True), _ttl(False))
            conn.execute("DELETE FROM dictionary_entries WHERE generated_at < ?", (cutoff,))
            limit = setting("DICTIONARY_CACHE_MAX_ROWS", 2000, maximum=10000)
            conn.execute("""
                DELETE FROM dictionary_entries WHERE cache_key IN (
                    SELECT cache_key FROM dictionary_entries
                    ORDER BY generated_at DESC, cache_key DESC LIMIT -1 OFFSET ?
                )
            """, (limit,))
    except sqlite3.Error as error:
        logger.warning("Dictionary SQLite write failed (%s)", type(error).__name__)


def _supabase(key: CacheKey, row: dict | None = None):
    base = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    token = os.environ.get("SUPABASE_KEY", "").strip()
    if not (base and token):
        return None
    url = f"{base}/rest/v1/{TABLE}"
    headers = {"apikey": token, "Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if row is None:
        request = Request(f"{url}?cache_key=eq.{key.id}&limit=1", headers=headers)
    else:
        headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
        request = Request(url, data=json.dumps(row).encode(), headers=headers, method="POST")
    with _connections, urlopen(request, timeout=2) as response:
        if row is None:
            rows = json.load(response)
            if isinstance(rows, list) and rows:
                return rows[0]
    return None


def _cached_entry(row, key: CacheKey) -> dict | None:
    if not isinstance(row, dict) or any(row.get(name) != value for name, value in key.metadata().items()):
        return None
    stored = row["entry"]
    if key.model:
        entry = _ai_entry(key, stored)
    else:
        entry = _parse(key, stored)
        # Preserve v1 hits but recheck all pre-hybrid misses once.
        if not entry["found"] and stored.get("_miss_version") != HYBRID_VERSION:
            return None
    ttl = _ttl(entry["found"])
    remaining = ceil(float(row["generated_at"]) + ttl - time.time())
    if 0 < remaining <= ttl:
        return {**entry, "cache_ttl": remaining}
    return None


def _read_cache(key: CacheKey, *, local_only: bool = False) -> dict | None:
    for read in ((_sqlite_read,) if local_only else (_sqlite_read, _supabase)):
        try:
            row = read(key)
            result = _cached_entry(row, key)
            if result is not None:
                if read is _supabase:
                    _sqlite_write(row)
                return result
        except (OSError, HTTPTransportError, sqlite3.Error, ValueError, KeyError, TypeError, OverflowError, RecursionError) as error:
            logger.warning("Dictionary cache read failed (%s, %s)", read.__name__, type(error).__name__)
    return None


def _ttl(found: bool) -> int:
    if found:
        return setting("DICTIONARY_CACHE_TTL_SECONDS", 2592000, maximum=31536000)
    return setting("DICTIONARY_NEGATIVE_TTL_SECONDS", 3600, minimum=0, maximum=604800)


def _write_cache(key: CacheKey, payload: dict) -> None:
    row = {**key.metadata(), "generated_at": time.time(), "entry": payload}
    _sqlite_write(row)
    try:
        _supabase(key, row)
    except (OSError, HTTPTransportError, ValueError) as error:
        logger.warning("Dictionary Supabase write failed (%s)", type(error).__name__)


class ProviderError(Exception):
    def __init__(self, code: str, retry_after: int | None = None):
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


_lock = Lock()
_pending: dict[tuple, Future] = {}
_connections = BoundedSemaphore(6)
_ai_slots = BoundedSemaphore(2)
_ai_blocked_until = 0.0
_hour = -1
_requests = 0
_blocked_until = 0.0
_tutor_pool = ThreadPoolExecutor(max_workers=MAX_BATCH, thread_name_prefix="dictionary")


def _reserve_request() -> None:
    global _hour, _requests
    with _lock:
        now = time.time()
        hour = int(now // 3600)
        if hour != _hour:
            _hour, _requests = hour, 0
        if now < _blocked_until:
            raise ProviderError("provider_rate_limited", ceil(_blocked_until - now))
        if _requests >= 1000:
            raise ProviderError("provider_rate_limited", ceil(3600 - now % 3600))
        _requests += 1


def _retry_after(header: str) -> int | None:
    if re.fullmatch(r"[0-9]{1,9}", header):
        return int(header)
    if header:
        try:
            return max(0, ceil(parsedate_to_datetime(header).timestamp() - time.time()))
        except (ValueError, TypeError, OverflowError):
            pass
    return None


def _fetch(key: CacheKey) -> dict:
    global _blocked_until
    url = f"https://freedictionaryapi.com/api/v1/entries/{key.language}/{quote(key.spelling or key.word, safe='')}?translations=true"
    request = Request(url, headers={"User-Agent": "Akshara/1.0", "Accept": "application/json"})
    timeout = setting("DICTIONARY_TIMEOUT_SECONDS", 5, maximum=30)
    for attempt in range(2):
        _reserve_request()
        try:
            with _connections, urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            status = error.code
            delay = _retry_after(error.headers.get("Retry-After", "") if error.headers else "")
            error.close()
            if status == 404:
                return {"word": key.word, "entries": []}
            if status == 429:
                with _lock:
                    now = time.time()
                    wait = max(1, delay) if delay is not None else ceil(3600 - now % 3600)
                    _blocked_until = max(_blocked_until, now + wait)
                raise ProviderError("provider_rate_limited", wait) from None
            if status not in {408, 500, 502, 503, 504} or attempt or (delay and delay > 2):
                raise ProviderError("provider_failure", delay) from None
            time.sleep(max(0.5, delay or 0))
        except (OSError, HTTPTransportError) as error:
            reason = error.reason if isinstance(error, URLError) else error
            raise ProviderError("timeout" if isinstance(reason, TimeoutError) else "network_unavailable") from None
        except (ValueError, RecursionError):
            raise ProviderError("invalid_response") from None


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _items(value) -> list:
    return value if isinstance(value, list) else []


def _objects(value):
    return (item for item in _items(value) if isinstance(item, dict))


def _senses(entry):
    stack = list(reversed(list(_objects(entry.get("senses")))))
    while stack:
        sense = stack.pop()
        yield sense
        stack.extend(reversed(list(_objects(sense.get("subsenses")))))


def _parse(key: CacheKey, payload: dict) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("Missing dictionary entries")
    if "word" in payload and normalize_word(_text(payload["word"])) != key.word:
        raise ValueError("Mismatched headword")
    source = payload.get("source")
    source = source if isinstance(source, dict) else {}
    url = _text(source.get("url"))
    if not url.startswith("https://en.wiktionary.org/wiki/"):
        url = "https://en.wiktionary.org/wiki/" + quote(key.word, safe="")
    license_info = source.get("license") or payload.get("license")
    if not isinstance(license_info, dict) or license_info.get("url") != LICENSE["url"]:
        license_info = LICENSE
    result = {
        "word": key.word, "language": key.language, "provider": PROVIDER, "source": PROVIDER,
        "source_url": url, "license": {"name": _text(license_info.get("name")) or LICENSE["name"], "url": LICENSE["url"]},
        "attribution": ATTRIBUTION, "partial_match": False, "components": [], "root_word": None, "is_compound": False,
        "definition_ml": None, "part_of_speech": None, "ipa": None, "romanization": None,
        "definitions": [], "examples": [], "synonyms": [], "antonyms": [], "forms": [], "translations": [],
    }
    for entry in _objects(payload["entries"]):
        language = entry.get("language")
        if isinstance(language, dict) and language.get("code") not in (None, key.language):
            continue
        result["romanization"] = result["romanization"] or _text(entry.get("romanization")) or None
        for sound in _objects(entry.get("pronunciations")):
            kind = _text(sound.get("type")).lower()
            if kind in ("ipa", "romanization") and not result[kind]:
                result[kind] = _text(sound.get("text")) or None
        for form in _objects(entry.get("forms")):
            tags = _items(form.get("tags"))
            word = _text(form.get("word"))
            if "romanization" in tags:
                result["romanization"] = result["romanization"] or word or None
            elif word and word != key.word and not any(tag in tags for tag in ("table-tags", "inflection-template", "error-unrecognized-form")):
                result["forms"].append(word)
        for sense in (entry, *_senses(entry)):
            result["definition_ml"] = result["definition_ml"] or _text(sense.get("definition_ml")) or None
            definition = _text(sense.get("definition"))
            if definition:
                if not result["definitions"]:
                    result["part_of_speech"] = _text(entry.get("partOfSpeech")) or None
                result["definitions"].append(definition)
            for field in ("synonyms", "antonyms", "examples"):
                for value in _items(sense.get(field)):
                    text = _text(value.get("text") if isinstance(value, dict) else value)
                    if text:
                        result[field].append(text)
            for translation in _objects(sense.get("translations")):
                language = translation.get("language")
                word = _text(translation.get("word"))
                if not word:
                    continue
                code = _text(language.get("code") if isinstance(language, dict) else language).lower()
                if code == "malayalam":
                    code = "ml"
                if code == "ml" and not result["definition_ml"]:
                    result["definition_ml"] = word
                if code in ("ml", "en"):
                    result["translations"].append(word)
    for field in ("definitions", "examples", "forms", "synonyms", "antonyms", "translations"):
        result[field] = list(dict.fromkeys(result[field]))
    if payload["entries"] and not result["definitions"]:
        raise ValueError("No usable dictionary senses")
    result["found"] = bool(result["definitions"])
    result["definition"] = next(iter(result["definitions"]), None)
    result["example"] = next(iter(result["examples"]), None)
    return result


def _share(key: tuple, lookup) -> dict:
    """Coalesce provider probes and whole contextual requests independently."""
    with _lock:
        pending = _pending.get(key)
        if pending is None:
            future = _pending[key] = Future()
    if pending is not None:
        return pending.result()
    try:
        result = lookup()
        future.set_result(result)
        return result
    except Exception as error:
        future.set_exception(error)
        raise
    finally:
        with _lock:
            del _pending[key]


def _exact(word: str, spelling: str = "", *, checked_remote: bool = False) -> dict:
    """The only network path for headwords and possible constituents."""
    key = CacheKey(word, spelling)

    def lookup():
        result = _read_cache(key, local_only=checked_remote)
        if result is not None:
            return result
        payload = _fetch(key)
        try:
            result = _parse(key, payload)
            json.dumps(payload, ensure_ascii=False).encode()
        except (ValueError, RecursionError):
            raise ProviderError("invalid_response") from None
        result["cache_ttl"] = _ttl(result["found"])
        if result["cache_ttl"]:
            if not result["found"]:
                payload = {**payload, "_miss_version": HYBRID_VERSION}
            _write_cache(key, payload)
        return result

    return _share(("exact", key), lookup)


def _candidates(word: str):
    # Case and plural endings yield possible roots, never definitions on their own.
    for ending, replacement in (("ുന്നതിന്", "ുക"), ("ുമെന്നും", "ുക"), ("കൾക്കും", ""),
                                ("ങ്ങളിലെ", "ം"), ("ങ്ങളിൽ", "ം"), ("ങ്ങൾ", "ം"), ("ത്തിൽ", "ം"),
                                ("ത്തിന്റെ", "ം"), ("ത്തിന്", "ം"), ("കൾ", "")):
        if word.endswith(ending):
            yield (word[:-len(ending)] + replacement,)
    if word.endswith("പ്പാത"):
        yield word[:-len("പ്പാത")] + "ം", "പാത"
    for stem, suffix in split_known_suffixes(word):
        yield stem, suffix
        if stem.endswith("പ്പുറത്ത്"):
            yield stem[:-len("പ്പുറത്ത്")], "പുറത്ത്", suffix


def _components(exact: dict, candidates: list, cache_only: bool = False) -> dict:
    """Probe only leaves. Never recursively decompose generated candidates."""
    checked = {}
    for candidate in candidates:
        parts = []
        for part in candidate:
            if part not in checked:
                if len(checked) >= MAX_COMPONENT_LOOKUPS:
                    break
                try:
                    checked[part] = _read_cache(CacheKey(part)) if cache_only else _exact(part)
                except ProviderError:
                    if not parts:
                        raise
                    break
            entry = checked[part]
            if entry and entry["found"]:
                grammatical = part != candidate[0] and part in {"ഓട്", "ഓടെ", "ഉം"}
                if grammatical and entry["part_of_speech"] not in {"suffix", "postposition", "particle"}:
                    continue
                parts.append(entry)
            elif part == candidate[0]:
                break
        if parts:
            return {
                **exact, "found": True, "partial_match": True, "components": parts,
                "root_word": parts[0]["word"], "is_compound": len(parts) > 1,
                "definition": "Component meaning · " + " · ".join(
                    f"{item['word']} — {item['definition']}" for item in parts
                ),
                "source_url": parts[0]["source_url"],
                "cache_ttl": min(item["cache_ttl"] for item in [exact, *parts]),
            }
    return exact


def _ai_entry(key: CacheKey, stored: dict) -> dict:
    if not isinstance(stored, dict) or stored.get("model") != key.model:
        raise ValueError("Wrong dictionary model")
    meaning = Meaning.model_validate(stored["meaning"])
    if normalize_word(meaning.word) != key.word or not meaning.found or meaning.uncertain:
        raise ValueError("Unreliable cached meaning")
    sources = []
    for source in _objects(stored.get("sources")):
        url = _text(source.get("source_url"))
        if url.startswith("https://en.wiktionary.org/wiki/") and _text(source.get("word")):
            sources.append({"word": source["word"], "source_url": url, "license": LICENSE})
    return {
        **meaning.model_dump(), "word": key.word, "language": "ml", "provider": "openai", "source": "openai",
        "partial_match": False, "is_compound": len(meaning.components) > 1,
        "definitions": [meaning.definition], "examples": [meaning.example_ml] if meaning.example_ml else [],
        "example": meaning.example_ml, "ipa": None, "forms": [], "synonyms": [], "antonyms": [],
        "translations": [], "dictionary_sources": sources,
        "attribution": "AI-generated contextual meaning" + (" with dictionary evidence" if sources else ""),
    }


def _generate(key: CacheKey, selected: str, candidates: list, evidence: list, token: str) -> dict:
    global _ai_blocked_until
    payload = make_request(key.model, selected, key.word, key.context, candidates, evidence)
    request = Request("https://api.openai.com/v1/chat/completions",
                      data=json.dumps(payload, ensure_ascii=False).encode(),
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with _ai_slots, _connections:
            remaining = ceil(_ai_blocked_until - time.time())
            if remaining > 0:
                raise ProviderError("provider_rate_limited", remaining)
            with urlopen(request, timeout=setting("OPENAI_DICTIONARY_TIMEOUT_SECONDS", 15, maximum=60)) as response:
                choice = json.load(response)["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise ValueError("Incomplete dictionary response")
        meaning = Meaning.model_validate_json(choice["message"]["content"])
        if normalize_word(meaning.word) != key.word:
            raise ValueError("Wrong headword")
        if not meaning.found or meaning.uncertain:
            return {"word": key.word, "found": False, "uncertain": True, "provider": "openai"}
        stored = {
            "model": key.model, "meaning": meaning.model_dump(),
            "sources": [{"word": item["word"], "source_url": item["source_url"]} for item in evidence],
        }
        entry = _ai_entry(key, stored)
    except HTTPError as error:
        wait = _retry_after(error.headers.get("Retry-After", "") if error.headers else "")
        error.close()
        if error.code == 429:
            wait = max(1, wait or 60)
            with _lock:
                _ai_blocked_until = max(_ai_blocked_until, time.time() + wait)
            raise ProviderError("provider_rate_limited", wait) from None
        raise ProviderError("provider_failure") from None
    except (OSError, HTTPTransportError) as error:
        reason = error.reason if isinstance(error, URLError) else error
        raise ProviderError("timeout" if isinstance(reason, TimeoutError) else "network_unavailable") from None
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, RecursionError):
        raise ProviderError("invalid_response") from None
    _write_cache(key, stored)
    return {**entry, "cache_ttl": _ttl(True)}


def _needs_context(entry: dict, context: str) -> bool:
    if not entry["found"] or entry["partial_match"]:
        return True
    # A cross-reference to another form gives no usable meaning for the selected form.
    reference = re.match(r"^(?:see |(?:inflection|alternative form|plural|genitive|dative|form) of\b)",
                         entry["definition"], re.IGNORECASE)
    return bool(reference or (context and len(entry["definitions"]) > 1))


def _resolve(key: CacheKey, original: str) -> dict:
    word = key.word
    if key.language != "ml":
        return _exact(word)
    token = os.environ.get("OPENAI_API_KEY", "").strip()
    exact = _read_cache(CacheKey(word))
    if exact and exact["found"] and not _needs_context(exact, key.context):
        return {**exact, "context_free": len(exact["definitions"]) == 1}
    cached = _read_cache(key, local_only=not token)
    if cached:
        return cached

    candidates = []
    failure = None
    try:
        if original != word and not (exact and exact["found"]):
            variant = _exact(word, original)
            if variant["found"]:
                exact = variant
        exact = exact or _exact(word, checked_remote=True)
        if not _needs_context(exact, key.context):
            return {**exact, "context_free": len(exact["definitions"]) == 1}
    except ProviderError as error:
        failure = error
        exact = {**_parse(CacheKey(word), {"entries": []}), "cache_ttl": 0}

    for group in _candidates(word):
        parts = tuple(dict.fromkeys(normalize_word(value) for value in group))
        if (parts and word not in parts and parts not in candidates and
                all(re.fullmatch("[ഀ-ൿ]{2,80}", part) for part in parts)):
            candidates.append(parts)
        if len(candidates) == 8:
            break
    best = exact
    if not exact["found"]:
        try:
            best = _components(exact, candidates, cache_only=bool(failure))
        except ProviderError as error:
            failure = error

    if token:
        evidence = best["components"] if best["partial_match"] else [best] if best["found"] else []
        try:
            generated = _generate(key, original, candidates, evidence, token)
            if generated["found"] or not best["found"]:
                return generated
        except ProviderError as error:
            logger.warning("Contextual dictionary unavailable (%s)", error.code)
            failure = error
    if failure and not best["found"]:
        raise failure
    # A temporary fallback must not suppress the next contextual lookup.
    return {**best, "cache_ttl": 0, "context_unavailable": True}


def lookup_word(word: str, context: str = "") -> dict:
    item = LookupInput(word=word, context=context)
    model = os.environ.get("OPENAI_DICTIONARY_MODEL", "").strip() or "gpt-4o-mini"
    key = CacheKey(item.word, model=model, context=item.context)
    try:
        return _share(("context", key), lambda: _resolve(key, strip_punctuation(word)))
    except ProviderError as error:
        logger.warning("Dictionary lookup failed (%s)", error.code)
        return {"word": item.word, "found": False, "error": error.code, "retry_after": error.retry_after}


def lookup_words(inputs: list[LookupInput]) -> list[dict]:
    if len(inputs) > MAX_BATCH:
        raise ValueError("Dictionary batch is too large.")
    if len(inputs) == 1:
        return [lookup_word(inputs[0].word, inputs[0].context)]
    return list(_tutor_pool.map(lookup_word, [item.word for item in inputs], [item.context for item in inputs]))
