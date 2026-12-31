"""Process-local, bounded cache for validated local model outputs only."""
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from urllib.parse import urlsplit

_entries = OrderedDict()
_lock = threading.Lock()


def cache_key(kind, *inputs):
    base = os.getenv("SUPPORT_LLM_BASE_URL", "").strip()
    model = os.getenv("SUPPORT_LLM_MODEL", "").strip()
    if (os.getenv("SUPPORT_ENABLE_LLM", "").strip().lower() != "true"
            or os.getenv("SUPPORT_ANSWER_CACHE", "true").strip().lower() != "true" or not model):
        return None
    try:
        if urlsplit(base).hostname not in {"localhost", "127.0.0.1", "::1"}:
            return None
    except ValueError:
        return None
    data = [kind, base, model, os.getenv("SUPPORT_LLM_CONTEXT_CHARS"), *inputs]
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).digest()


def lookup(key):
    with _lock:
        entry = _entries.get(key)
        if entry:
            if entry[0] > time.monotonic():
                _entries.move_to_end(key)
                return entry[1]
            del _entries[key]
    return None


def remember(key, value):
    if key and value:
        with _lock:
            _entries[key] = (time.monotonic() + 300, value)
            _entries.move_to_end(key)
            if len(_entries) > 128:
                _entries.popitem(last=False)
