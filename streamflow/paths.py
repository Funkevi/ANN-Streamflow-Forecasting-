"""Where everything lives.

data/ holds downloads, training runs and the forecasts made on this computer; it is never
committed. The Windows program keeps its own in a folder beside the .exe, so it stays on the
drive the person chose; if that folder is read-only it uses %LOCALAPPDATA%.
"""

import json
import os
import sys
from pathlib import Path

PACKED = getattr(sys, "frozen", False)  # running as the Windows program
ROOT = Path(sys._MEIPASS) if PACKED else Path(__file__).resolve().parent.parent


def beside_program() -> Path:
    folder = Path(sys.executable).parent / "streamflow-data"
    try:
        folder.mkdir(exist_ok=True)
        (folder / "write-test").touch()
        (folder / "write-test").unlink()
        return folder
    except OSError:
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Streamflow"


DATA = Path(os.environ.get("STREAMFLOW_DATA") or (beside_program() if PACKED else ROOT / "data"))
CACHE = DATA / "cache"
WEB = ROOT / "web"
RESULTS = ROOT / "results"
MODEL = ROOT / "models"
SHIPPED = WEB / "live"  # the forecast that comes with the project, or that a website serves
LIVE = DATA / "live"  # the forecasts made on this computer


def made(folder: Path) -> str:
    """When the forecast in this folder was made (ISO time), or '' if there is none."""
    try:
        return json.loads((folder / "today.json").read_text())["generated"]
    except (OSError, ValueError, KeyError):
        return ""


def newest() -> Path:
    return max(LIVE, SHIPPED, key=made)
