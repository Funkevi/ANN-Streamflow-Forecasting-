"""The local app: serves web/ and refreshes the forecast in the background."""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .paths import WEB, made, newest

STALE_HOURS = 6
LOOK_AGAIN = 600  # seconds between checks whether the forecast has gone stale


class Refresher:
    """Runs one forecast at a time and remembers how it is going."""

    def __init__(self):
        self.lock = threading.Lock()
        self.status = {"running": False, "text": "", "share": 0.0, "error": ""}

    def age_hours(self) -> float:
        when = made(newest())
        if not when:
            return float("inf")
        return (datetime.now(timezone.utc) - datetime.fromisoformat(when)).total_seconds() / 3600

    def start(self) -> bool:
        if not self.lock.acquire(blocking=False):
            return False
        self.status = {"running": True, "text": "Starting", "share": 0.0, "error": ""}
        threading.Thread(target=self._work, daemon=True).start()
        return True

    def _work(self) -> None:
        from . import forecast

        def tell(text: str, share: float) -> None:
            self.status = {"running": True, "text": text, "share": share, "error": ""}

        error = ""
        try:
            forecast.run(tell)
        except Exception as problem:  # noqa: BLE001 - shown to the person in the app
            error = str(problem) or type(problem).__name__
        finally:
            self.status = {"running": False, "text": "", "share": 1.0, "error": error}
            self.lock.release()


    def keep_fresh(self) -> None:
        """While the app is open, make a new forecast whenever the last one is too old."""
        while True:
            if self.age_hours() > STALE_HOURS:
                self.start()
            time.sleep(LOOK_AGAIN if not self.status["error"] else 6 * LOOK_AGAIN)


class Handler(SimpleHTTPRequestHandler):
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {".js": "text/javascript", ".json": "application/json"}

    def __init__(self, *args, refresher: Refresher, **options):
        self.refresher = refresher
        super().__init__(*args, directory=str(WEB), **options)

    def translate_path(self, path):
        """The newest forecast may be this computer's own, which lives outside web/."""
        if not path.startswith("/live/"):
            return super().translate_path(path)
        web, self.directory = self.directory, str(newest())
        try:
            return super().translate_path(path[len("/live"):])
        finally:
            self.directory = web

    def do_GET(self):
        if self.path.split("?")[0] == "/api/status":
            self.reply(self.refresher.status | {"age_hours": min(self.refresher.age_hours(), 1e6)})
        else:
            super().do_GET()

    def do_POST(self):
        # Only this page may start a refresh, not another site open in the same browser.
        origin = self.headers.get("Origin")
        if self.path != "/api/refresh":
            self.send_error(404)
        elif origin and origin != f"http://{self.headers.get('Host')}":
            self.send_error(403)
        else:
            self.reply({"started": self.refresher.start()})

    def reply(self, content: dict) -> None:
        body = json.dumps(content).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows "reuse" would let two copies of the app share one port and answer in turns.
    allow_reuse_address = os.name != "nt"


def start(port: int, refresher: Refresher) -> tuple[Server, str]:
    """Listen on the first free port from `port` on, on this computer only."""
    for number in range(port, port + 20):
        try:
            server = Server(("127.0.0.1", number), partial(Handler, refresher=refresher))
            return server, f"http://127.0.0.1:{server.server_port}/"
        except OSError:
            continue
    raise SystemExit(f"Ports {port} to {port + 19} are all in use")


def serve(port: int = 8850, open_browser: bool = True, refresh: bool = True) -> None:
    refresher = Refresher()
    server, address = start(port, refresher)
    print(f"Streamflow is running at {address}  (Ctrl+C to stop)", flush=True)
    if refresh:
        threading.Thread(target=refresher.keep_fresh, daemon=True).start()
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
        while refresher.status["running"]:
            time.sleep(0.2)
