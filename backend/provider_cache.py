"""Short-lived, memory-bounded provider cache; never persist learner text or audio."""
from collections import OrderedDict
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock
import json
import time


class ProviderCache:
    def __init__(self, max_bytes=8 * 1024**2, ttl=300):
        self.max_bytes, self.ttl = max_bytes, ttl
        self.entries = OrderedDict()
        self.pending = {}
        self.size = 0
        self.lock = Lock()

    def get(self, parts, generate, accept=lambda value: True):
        key = sha256(json.dumps(parts, ensure_ascii=False).encode()).digest()
        with self.lock:
            now = time.monotonic()
            for old in list(self.entries):
                expires, _, size = self.entries[old]
                if expires <= now:
                    self.size -= size
                    del self.entries[old]
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][1]
            future = self.pending.get(key)
            owner = future is None
            if owner:
                future = self.pending[key] = Future()
        if not owner:
            return future.result(timeout=110)
        try:
            result = generate()
            if accept(result):
                size = len(json.dumps(result, ensure_ascii=False).encode())
                with self.lock:
                    if size <= self.max_bytes:
                        while self.entries and self.size + size > self.max_bytes:
                            _, (_, _, removed) = self.entries.popitem(last=False)
                            self.size -= removed
                        self.entries[key] = (time.monotonic() + self.ttl, result, size)
                        self.size += size
            future.set_result(result)
            return result
        except Exception as error:
            future.set_exception(error)
            raise
        finally:
            with self.lock:
                self.pending.pop(key, None)
