"""Bound public-demo resource use without requiring learner accounts.

Limits are process-local: platform scaling can multiply the global limits. Origin
checks stop cross-site browser use, not clients that can forge HTTP headers.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from threading import Lock
from urllib.parse import urlsplit

# body bytes, per-client requests/minute, total requests/minute, concurrency
POLICIES = {
    "/api/ocr": (21 * 1024**2, 12, 60, 2),
    "/api/clean": (128 * 1024, 30, 120, 2),
    "/api/define": (16384, 90, 600, 6),
    "/api/tts": (32 * 1024, 30, 120, 3),
    "/api/compare_reading": (128 * 1024, 180, 1200, 2),
    "/api/tutor_feedback": (65536, 12, 60, 2),
    "/ws/reading": (0, 12, 60, 8),
}


def _origin(value: str) -> str | None:
    """Only exact HTTP(S) origins, never a wildcard, path or forwarded header."""
    try:
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
                or any(c.isspace() or c in "*\\," for c in value)):
            return None
        if parsed.port is not None and parsed.port == 0:
            return None
        return f"{parsed.scheme}://{parsed.netloc.lower()}"
    except ValueError:
        return None


def allowed_origins(*, websocket=False) -> list[str]:
    configured = os.getenv("AKSHARA_ALLOWED_ORIGINS", "")
    if websocket:
        configured = os.getenv("AKSHARA_WS_ALLOWED_ORIGINS", configured)
    return [origin for item in configured.split(",") if (origin := _origin(item.strip()))]


def origin_allowed(scope) -> bool:
    headers = scope.get("headers", [])
    values = [v for k, v in headers if k == b"origin"]
    if not values:
        return True  # CLI and native API clients remain subject to quotas.
    if len(values) != 1:
        return False
    origin = _origin(values[0].decode("latin1"))
    if not origin:
        return False
    if origin in allowed_origins(websocket=scope.get("type") == "websocket"):
        return True
    host = dict(headers).get(b"host", b"").decode("latin1").lower()
    scheme = "https" if scope.get("scheme") in {"https", "wss"} else "http"
    return origin == f"{scheme}://{host}"


class PublicAPIGuard:
    def __init__(self, app):
        self.app = app
        self.lock = Lock()
        self.window = -1
        self.counts = {}
        self.active = {}

    def reserve(self, path, client):
        _, per_client, total, concurrent = POLICIES[path]
        with self.lock:
            window = int(time.monotonic() // 60)
            if window != self.window:
                self.window, self.counts = window, {}
            personal = (path, client)
            global_key = (path, None)
            if (self.counts.get(personal, 0) >= per_client or
                    self.counts.get(global_key, 0) >= total or len(self.counts) >= 10000):
                return "Too many requests. Please wait a minute."
            self.counts[personal] = self.counts.get(personal, 0) + 1
            self.counts[global_key] = self.counts.get(global_key, 0) + 1
            if self.active.get(global_key, 0) >= concurrent or (
                    path == "/ws/reading" and self.active.get(personal, 0) >= 2):
                return "The service is busy. Please try again shortly."
            self.active[global_key] = self.active.get(global_key, 0) + 1
            self.active[personal] = self.active.get(personal, 0) + 1
        return None

    def release(self, path, client):
        with self.lock:
            for key in ((path, None), (path, client)):
                value = self.active.get(key, 0) - 1
                if value > 0:
                    self.active[key] = value
                else:
                    self.active.pop(key, None)

    @staticmethod
    async def reject(scope, send, status, message):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": message})
            return
        body = json.dumps({"detail": message}).encode()
        headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
        if status == 429:
            headers.append((b"retry-after", b"60"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] not in {"http", "websocket"} or path not in POLICIES:
            return await self.app(scope, receive, send)
        if not origin_allowed(scope):
            return await self.reject(scope, send, 403, "Cross-origin API access is not allowed.")
        client = (scope.get("client") or ("unknown",))[0]
        problem = self.reserve(path, client)
        if problem:
            return await self.reject(scope, send, 429, problem)
        try:
            if scope["type"] == "websocket":
                return await self.socket(scope, receive, send)
            limit = POLICIES[path][0]
            declared = dict(scope.get("headers", [])).get(b"content-length")
            if declared is not None:
                try:
                    length = int(declared)
                except ValueError:
                    return await self.reject(scope, send, 400, "Invalid Content-Length.")
                if length < 0:
                    return await self.reject(scope, send, 400, "Invalid Content-Length.")
                if length > limit:
                    return await self.reject(scope, send, 413, "Request body is too large.")
            # Bound even chunked bodies before multipart parsing or JSON validation.
            body = bytearray()
            try:
                async with asyncio.timeout(20):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > limit:
                            return await self.reject(scope, send, 413, "Request body is too large.")
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                return await self.reject(scope, send, 408, "Request upload timed out.")
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            self.release(path, client)

    async def socket(self, scope, receive, send):
        connected, closed = False, False
        window, audio_bytes, messages = time.monotonic(), 0, 0

        async def bounded_receive():
            nonlocal window, audio_bytes, messages
            message = await receive()
            if message["type"] == "websocket.receive":
                now = time.monotonic()
                if now - window >= 1:
                    window, audio_bytes, messages = now, 0, 0
                audio_bytes += len(message.get("bytes") or b"")
                messages += 1
                if audio_bytes > 96000 or messages > 60 or len(message.get("text") or "") > 44000:
                    raise ValueError("Speech stream rate or size exceeded")
            return message

        async def tracked_send(message):
            nonlocal connected, closed
            if message["type"] == "websocket.accept":
                connected = True
            if message["type"] == "websocket.close":
                closed = True
            await send(message)

        try:
            # Ten minutes is a bounded demonstration session, not a persistent recorder.
            async with asyncio.timeout(600):
                await self.app(scope, bounded_receive, tracked_send)
        except asyncio.CancelledError:
            # The ASGI server cancels a closed transport. Inner relay finally blocks
            # already cancel upstream tasks; return without sending to a dead socket.
            return
        except TimeoutError:
            if connected and not closed:
                await send({"type": "websocket.send", "text": json.dumps({"type": "error", "error": "Reading session reached ten minutes. Start a new session."})})
                await send({"type": "websocket.close", "code": 1008})
