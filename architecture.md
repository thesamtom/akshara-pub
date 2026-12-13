# Deployment and request routing

## Local full stack

Start FastAPI as described in the [README](README.md). The default `config.js` uses `DEPLOYMENT_MODE: "local"` and empty base URLs. FastAPI serves an explicit set of public files, provides HTTP APIs and accepts the reading WebSocket. No Manus tooling is needed. Runtime environment settings take precedence over the local, untracked `.env`. Restart the server after changing environment settings.

The browser runs Tesseract.js with the bundled Malayalam model. Image selection, preview and recognition stay in the browser. Only extracted text goes to the optional correction endpoint. The API returns `cleaned_text` and `formatted`. On failure it also returns a safe reason. The original text stays available through Restore original OCR text. The native upload endpoint and CLI use PyTesseract separately.

## Static release

Run `python export_frontend.py ../akshara-static` from the full application into an empty directory. This copies the explicit public asset list in `backend/public_assets.py`, including fonts and their licenses, worker, WASM files, compressed Malayalam data and icons. It writes a disconnected `config.js`. Publish only the exported files at the site root over HTTPS. Do not upload the application checkout, a Git directory, databases, environment files, or provider credentials.

The service worker precaches only the app shell and local assets. It requests fresh configuration when online and keeps the last successful configuration for offline startup. Increment the Akshara cache version in `sw.js` for changes to the cached application files. No API response or uploaded image is included in the service worker cache. A reader's previously retrieved definitions can be available in that browser's IndexedDB.

## Future independent backend

1. Run the supplied Dockerfile on the independent host. It includes native Tesseract and `ocr/tessdata/mal.traineddata`. The server binds to `0.0.0.0` on `PORT` (default 8000). Expose HTTPS and allow WebSocket upgrades on `/ws/reading`. Set secrets on that host only. Persist `/app/cache.db` when durable caching is wanted.
2. Set `AKSHARA_ALLOWED_ORIGINS` on the backend to the exact HTTPS frontend origin, without a path. Separate additional origins with commas. The WebSocket guard independently validates the browser origin. It uses the same list unless `AKSHARA_WS_ALLOWED_ORIGINS` is set. Use HTTPS page origins in both settings. Configure a trusted reverse proxy to pass the public host and scheme. Never place a wildcard in these settings.
3. In the published frontend's `config.js` set `API_BASE_URL` to the new HTTPS server origin. Frontend-only mode automatically enables the connection when that setting is populated. The explicit mode `production` also requires a configured server. Leave `WS_BASE_URL` empty to derive WSS from HTTPS, or set a trusted WSS origin for a separate speech host. Update that file and reload the frontend. No changes to application code are needed.
4. Check `GET /api/health`, a browser conversion, a definition and the reading WebSocket from the actual public origin. Health flags report configuration presence. A successful call is needed to verify provider access.

`static/backend.js` reads the shipped settings once. It ignores URL parameters, hash fragments, text input and local storage. It refuses insecure production backends and prevents HTTP redirects from forwarding reading data. API limits, origin validation and successful-result caching remain in place. Rate limits and coalescing are per process. Origin checks are browser protections, not authentication. For a publicly exposed backend use provider spending limits and shared rate controls across replicas.
