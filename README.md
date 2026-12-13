# Akshara

Akshara converts Malayalam images to editable text and helps learners read aloud. Native PyTesseract handles backend and CLI OCR without credentials. Browser conversion uses Tesseract.js locally both online and offline. The installed PWA can run Tesseract WebAssembly and Malayalam OCR locally after the initial asset download. Sarvam provides online speech recognition and synthesis.

## Run locally

Use Python 3.11 or later. From the repository root in PowerShell, run

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Set OPENAI_API_KEY in .env for optional OCR correction, contextual meanings and AI tutor feedback.
# Set SARVAM_STT_API_KEY and SARVAM_TTS_API_KEY for the corresponding online features.
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open http://127.0.0.1:8000. Wait for the PWA service worker to cache the app and OCR assets before testing offline.

## Hosting modes

See [Deployment and request routing](architecture.md). The default `config.js` uses relative HTTP requests and a WebSocket on the same host. The local app works independently of any hosted site.

To prepare a static release, run `python export_frontend.py ../akshara-static` with an empty destination. Only publish the export directory. Its public `config.js` defaults to frontend-only mode. Image selection, preview, Tesseract.js conversion, conservative formatting, editing, local reading display, theme preferences and previously cached definitions work without a backend. New definitions, AI correction, speech, live evaluation and tutor feedback need a connected server. Native OCR runs only on a Python server or CLI.

## OCR layout formatting

With a connected backend, conversion sends only the extracted text to `POST /api/clean` (16,000 characters maximum). Akshara normalizes legacy Malayalam chillus and Unicode NFC, then requests one restoration using the [Malayalam restoration prompt](ocr/restoration_prompt.txt). Set `OPENAI_OCR_CLEANUP_MODEL` in `.env` and restart the server to change models. The OCR default is `gpt-4.1`. This setting is independent of the dictionary and tutor models.

The server normalizes the output again, formats punctuation and spacing, and checks completeness, numbers, marked names, paragraph breaks and unexpected additions. Invalid output gets at most one correction retry. When correction is unavailable the editor applies conservative local spacing, punctuation and line-break cleanup. The status distinguishes this from validated AI correction and gives a reason. The server never caches failed corrections. **Restore original OCR text** recovers the raw Tesseract draft. Check names and ambiguous endings before reading. The editable text feeds speech, dictionary lookups and reading sessions.

Run `python evaluate_ocr.py` to compare the saved raw, previous and revised outputs with the references in [tests/ocr_samples.json](tests/ocr_samples.json) offline. With the local server running, `python evaluate_ocr.py --live` reruns only the revised pipeline using OpenAI credits and leaves the saved results untouched. The example newspaper passage and textbook samples are regression fixtures. Recorded results reflect the model and prompt used at collection time. These are regression checks, not a representative accuracy estimate.

The evaluator applies the same NFC and chillu normalization to all versions. CER counts Unicode code point edits including whitespace. WER compares whitespace-delimited tokens including punctuation. Insertions, deletions and substitutions transform the reference into the candidate. ExtraP counts surplus punctuation marks by character. Overall rates use the total reference lengths across samples.

## Reading evaluation

Start Reading streams microphone audio through FastAPI to Sarvam Saaras v3. The browser aligns the Malayalam transcript locally. Exact and verified equivalent forms turn green. Approximate words turn yellow. Substitutions and confirmed omissions turn red. The outline marks the next word. An immediate successful retry can replace a partial match.

See [reading rules, opt-in diagnostics and benchmarking](docs/prd/malayalam-sandhi-tolerant-matching.md). Run `python evaluate_reading.py` to check the saved cases offline. Highlights reflect the returned transcript and cannot independently establish what the reader pronounced.

## Verify

1. Paste `മരം` into the editor and hover over it for 300 ms, tap it, or focus it and press Enter. Use the playback button for pronunciation and Escape to dismiss. Expand **Word details** for additional senses. Tap `സത്യമാണ്` to try a joined form.
2. After saving an entry online, switch DevTools to Offline, reload and tap that word again. An unsaved word should request connectivity.
3. In Offline mode upload a Malayalam image, convert it to text, and edit the result. Return online to try pronunciation and live reading with the Sarvam keys configured.
4. Run `python -m pytest -q` for the mocked suite. The browser tests use Playwright with Chromium or installed Google Chrome. If neither is available, run `python -m playwright install chromium` first. The tests use no OpenAI credits.

## Dictionary and API

Definitions via [FreeDictionaryAPI.com](https://freedictionaryapi.com/). English [Wiktionary](https://en.wiktionary.org/) supplies the entries under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The popup links each entry to its original page. Akshara selects and formats senses and labels possible root or component meanings.

A deliberate hover, tap or keyboard activation sends only the selected word and its surrounding sentence to FastAPI. The browser reuses completed lookups and limits requests to two at a time. The backend checks SQLite and optional Supabase. A clear exact FreeDictionaryAPI sense is displayed directly. On a miss the backend checks up to four plausible roots or Sandhi components through the same cache. These component meanings alone cannot establish the meaning of the whole word.

With `OPENAI_API_KEY` configured, a missing, incomplete or contextually ambiguous Malayalam entry, or a dictionary outage, triggers one structured OpenAI request. The [dictionary prompt](backend/contextual_dictionary.py) receives the selected form, normalized spelling, sentence, candidate analyses and any useful dictionary evidence. AI-generated explanations may be inaccurate. They are labelled separately, with links to any supporting dictionary entries. Without a reliable explanation, available dictionary senses or clearly labelled components remain accessible. The tutor reuses full meanings by word and sentence and skips partial and unresolved entries.

| Endpoint | Contract |
|---|---|
| `POST /api/define` | JSON such as `{"word":"മരം"}`. The limit is 80 characters and 8 KiB per body. Include the surrounding sentence as `context` (optional, up to 480 characters). |
| `GET /api/define?word=...` | Single-word lookup with the same response format. |
| `GET /api/health` | Reports the primary provider and `openai_dictionary_configured` flag. |
| `POST /api/tutor_feedback` | Reads up to four unique difficult words through the shared cache when generating feedback. |

A successful lookup includes `word`, `found`, `definition`, `definitions`, `part_of_speech`, `components`, `partial_match`, `provider`, `source_url`, `license`, `attribution` and remaining `cache_ttl` in seconds. Pronunciation, forms, examples, synonyms, antonyms and Malayalam translations depend on available data. An empty result returns HTTP 200 with `found: false`. Rate limiting returns 429, network failure 503, timeout 504, and provider or response errors 502.

### Configuration and caching

- `OPENAI_DICTIONARY_MODEL` defaults to `gpt-4o-mini`. Use a model with strict JSON schema support, such as `gpt-5.4-mini` if available. `OPENAI_DICTIONARY_TIMEOUT_SECONDS` defaults to 15. Only unresolved lookups consume OpenAI dictionary credits.
- SQLite keeps existing positive FreeDictionaryAPI rows in `dictionary_entries`. Legacy misses are rechecked once. New misses suppress only that exact provider probe. AI results use separate keys hashing provider, model, schema version, language, normalized word and normalized sentence. Raw input sentences are excluded from stored lookup metadata. The browser uses memory and IndexedDB for positive results, with separate contextual keys for AI meanings. Offline availability is limited to saved entries.
- `DICTIONARY_CACHE_TTL_SECONDS` defaults to 30 days. `DICTIONARY_NEGATIVE_TTL_SECONDS` defaults to one hour. Set it to zero to disable caching misses. Temporary failures are eligible for a later retry.
- SQLite retains at most `DICTIONARY_CACHE_MAX_ROWS` entries (default 2,000, configurable up to 10,000). Each write removes expired and oldest excess rows in its transaction. Entries larger than 64 KiB are served without local persistence. Evicted meanings can be fetched again; cache failures do not stop reading.
- `DICTIONARY_TIMEOUT_SECONDS` defaults to 5 per attempt. Temporary server failures get at most one retry. Each process shares concurrent lookups and limits upstream calls to 1,000 per UTC hour. The provider applies its limit across all clients sharing an IP. A 429 pauses upstream requests until Retry-After or the next UTC hour. [Provider limits](https://freedictionaryapi.com/)
- `DICTIONARY_REQUESTS_PER_MINUTE` defaults to 30 per client per backend process across dictionary and tutor routes.

### Optional Supabase cache

Run or reapply [the Supabase migration](docs/prd/contextual-definitions-supabase.sql) in the Supabase SQL editor. Configure `SUPABASE_URL` with your project URL and `SUPABASE_KEY` with a server-only service-role key for the REST API. The migration expands the provider constraint, enables row-level security and grants access to the service role. SQLite remains active if the remote cache is absent or unreachable.

Supabase is optional. When enabling remote caching, configure retention on `dictionary_entries`. Local eviction leaves remote rows intact.

## CLI OCR

```powershell
python -m ocr.cli page.jpg --engine tesseract
python -m ocr.cli page.jpg --engine tesseract --output output.json --text-output output.txt
```

### Native installation and upload API

On Windows install Tesseract 5 with `winget install --id UB-Mannheim.TesseractOCR -e`. On Debian or Ubuntu run `sudo apt-get install tesseract-ocr`. Install the Python dependencies with `python -m pip install -r requirements-dev.txt`. Python finds the executable on PATH or in the standard Windows installation directory. Use `TESSERACT_CMD` and `TESSDATA_DIR` to override discovery (shell environment for CLI, environment or .env for FastAPI). Paths may contain spaces. Akshara supplies `ocr/tessdata/mal.traineddata`.

Run `python -m ocr.cli page.jpg` locally. Upload a raster image to a running backend with `curl -F "file=@page.jpg" http://127.0.0.1:8000/api/ocr`. The endpoint accepts up to 20 MiB and 40 megapixels and returns reviewable text, paragraphs and line boxes in preprocessed-image coordinates. The optional text-only cleanup endpoint is separate. Check native binary and model discovery at `/api/health`.

For Docker, create .env from .env.example if needed and ensure cache.db exists as a file (run `python -c "from pathlib import Path; Path('cache.db').touch()"`). Run `docker compose up --build`. The image includes the native executable and repository Malayalam model.
