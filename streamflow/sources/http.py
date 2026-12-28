"""One small HTTP helper: retries, polite limits, and a file cache."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import requests

AGENT = "streamflow-forecasting/2.0"
_local = threading.local()


class SourceError(RuntimeError):
    """A public data service did not give a usable answer."""


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = AGENT
    return _local.session


def get(url: str, params: dict | None = None, *, timeout: float = 60, tries: int = 4) -> requests.Response:
    """GET with backoff. A 4xx other than 429 is final; everything else is retried."""
    reason = "no attempt made"
    for attempt in range(tries):
        if attempt:
            time.sleep(min(2.0 ** attempt, 20))
        try:
            reply = _session().get(url, params=params, timeout=timeout)
        except requests.RequestException as error:
            reason = type(error).__name__
            continue
        if reply.ok:
            return reply
        reason = f"HTTP {reply.status_code}"
        if reply.status_code == 429:
            time.sleep(min(float(reply.headers.get("Retry-After") or 15), 60))
        elif 400 <= reply.status_code < 500:
            break
    raise SourceError(f"{url.split('?')[0]}: {reason}")


def cached(path: Path, url: str, params: dict | None = None, **options) -> bytes:
    """Return the file at `path`, fetching it once. A partial download never lands there."""
    if path.exists():
        return path.read_bytes()
    body = get(url, params, **options).content
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".{threading.get_ident()}.part")
    part.write_bytes(body)
    part.replace(path)
    return body
