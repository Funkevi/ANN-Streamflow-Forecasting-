"""Streamflow as a Windows program: the same app in its own window, no Python needed.

The window is Microsoft Edge in app mode, which every Windows 10 and 11 computer has. Closing
it stops the program. Without Edge the app opens in the default browser instead.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from streamflow.paths import DATA
from streamflow.server import Refresher, start


def edge() -> Path | None:
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        path = Path(os.environ.get(base, "")) / "Microsoft/Edge/Application/msedge.exe"
        if path.is_file():
            return path
    return None


def has_window(process: int) -> bool:
    """Does the process own a window on screen or in the taskbar?"""
    user32, found = ctypes.windll.user32, []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def look(window, _):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(owner))
        if owner.value == process and user32.IsWindowVisible(ctypes.c_void_p(window)):
            found.append(window)
        return not found

    user32.EnumWindows(look, None)
    return bool(found)


def wait_for_window(edge_process: subprocess.Popen) -> None:
    """Return once the window is closed. Edge itself can stay on in the background, so stop it too."""
    seen, gone = False, 0
    while edge_process.poll() is None and gone < 2:
        time.sleep(0.5)
        there = has_window(edge_process.pid)
        seen, gone = seen or there, 0 if there or not seen else gone + 1
    if edge_process.poll() is None:
        edge_process.terminate()


def selftest() -> int:
    """Used after building: run the packed model on the packed rivers, without the network."""
    import json

    import numpy as np

    from streamflow import forecast, infer
    from streamflow.paths import SHIPPED

    state, model = forecast.State(), infer.ensemble()
    today = json.loads((SHIPPED / "today.json").read_text())
    q = model(np.zeros((1, 120, 11), np.float32), np.zeros((1, 7, 9), np.float32),
              state.fixed["facts"][:1], np.zeros(1))
    good = len(state.gauges) == len(today["rivers"]) == 120 and q.shape == (1, 7, 9) and bool((np.diff(q, axis=-1) > 0).all())
    return 0 if good else 1


def main() -> None:
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    refresher = Refresher()
    server, address = start(8850, refresher)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=refresher.keep_fresh, daemon=True).start()
    browser = edge()
    if browser:
        # A profile of its own, so this window is not handed to an Edge that is already open.
        wait_for_window(subprocess.Popen([
            str(browser), f"--app={address}", f"--user-data-dir={DATA / 'window'}", "--window-size=1320,940",
            "--no-first-run", "--no-default-browser-check", "--disable-background-mode",
            # Without these a new profile signs in with the Windows account and offers to sync its browsing data.
            "--disable-sync", "--disable-features=msImplicitSignin"]))
    else:
        webbrowser.open(address)
        ctypes.windll.user32.MessageBoxW(0, "Streamflow is open in your browser.\n\nPress OK to stop it.", "Streamflow", 0x40)
    server.shutdown()


if __name__ == "__main__":
    main()
