"""One small HTTP helper: retries, polite limits, and a file cache."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import requests

AGENT = "streamflow-forecasting/2.0"
_local = threading.local()


class SourceError(RuntimeError):
    """A public data service did not give a usable answer. `wait`: seconds it asked us to stay away."""

    wait = 0.0


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = AGENT
    return _local.session


def get(url: str, params: dict | None = None, *, timeout: float = 60, tries: int = 4, query: dict | None = None) -> requests.Response:
    """GET with backoff, or POST if there is a `query`. A 4xx other than a short 429 is final."""
    reason = "no attempt made"
    for attempt in range(tries):
        if attempt:
            time.sleep(min(2.0 ** attempt, 20))
        try:
            reply = _session().request(
                "POST" if query else "GET", url, params=params, timeout=timeout, data=json.dumps(query, separators=(",", ":")) if query else None,
                headers={"Content-Type": "application/query-cql-json"} if query else None)
        except requests.RequestException as error:
            reason = type(error).__name__
            continue
        if reply.ok:
            return reply
        reason = f"HTTP {reply.status_code}"
        if reply.status_code == 429:
            wait = float(reply.headers.get("Retry-After") or 15)
            if wait > 60:  # the hourly limit is used up: trying again soon only uses up more
                error = SourceError(f"{url.split('?')[0]}: {reason}, free again in {wait / 60:.0f} minutes")
                error.wait = wait
                raise error
            time.sleep(wait)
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
