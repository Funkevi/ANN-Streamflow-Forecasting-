"""The shipped app: files that belong together, the browser model, and the local server."""

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from streamflow import paths
from streamflow.paths import WEB
from streamflow.server import Handler, Refresher, start

GAUGES = [g["id"] for g in json.loads((WEB / "data" / "gauges.json").read_text())]


def read(*parts):
    return json.loads(WEB.joinpath(*parts).read_text())


def test_every_river_has_its_files():
    today = read("live", "today.json")
    assert len(GAUGES) == 120
    for gauge in GAUGES:
        profile = read("data", "rivers", f"{gauge}.json")
        assert profile["replays"] and len(profile["usual"]) == 53 and profile["high"] > 0
        over = profile["overflow"]
        assert over["level"] > 0 and len(over["ratios"]) == 5 and min(over["ratios"]) >= 1
        assert not over["official"] or over["level"] == pytest.approx(profile["levels"]["minor"], rel=1e-3)
    assert set(today["rivers"]) <= set(GAUGES)


def test_live_forecasts_make_sense():
    for gauge in read("live", "today.json")["rivers"]:
        live = read("live", "rivers", f"{gauge}.json")
        q = np.array(live["q"])
        assert q.shape == (7, 9) and (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()
        assert len(live["flood_chance"]) == 7 and 0 <= max(live["flood_chance"]) <= live["flood_week"] + 1e-3 <= 1.001
        assert len(live["weather"]) == 127 and len(live["flow"]) == 120


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_model_matches_python(tmp_path):
    """Every published forecast is recomputed by web/model.js from the same inputs."""
    script = tmp_path / "check.mjs"
    script.write_text(f"""
import fs from 'node:fs';
import {{ Forecaster, River }} from {json.dumps((WEB / 'model.js').resolve().as_uri())};
const web = {json.dumps(WEB.as_posix() + '/')}, read = p => JSON.parse(fs.readFileSync(web + p));
const blob = fs.readFileSync(web + 'model/weights.bin');
const model = new Forecaster(read('model/weights.json'), blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.length));
let worst = 0, count = 0, odds = 0;
for (const id of Object.keys(read('live/today.json').rivers)) {{
  const live = read(`live/rivers/${{id}}.json`), river = new River(model, read(`data/rivers/${{id}}.json`), live);
  const plain = river.ask(), flood = river.flood(plain.z);
  [...flood.days, flood.week].forEach((p, i) => {{ odds = Math.max(odds, Math.abs(p - [...live.flood_chance, live.flood_week][i])); }});
  plain.flow.forEach((row, d) => row.forEach((v, k) => {{
    const small = Math.max(1, live.q[d][4]) * 0.002;
    worst = Math.max(worst, Math.abs(v - live.q[d][k]) / (Math.abs(live.q[d][k]) + small)); count++; }}));
}}
console.log(JSON.stringify({{ worst, count, odds }}));""", encoding="utf-8")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["count"] >= 100 * 63 and result["worst"] < 0.01 and result["odds"] < 0.01


@pytest.fixture
def server(monkeypatch):
    refresher = Refresher()
    monkeypatch.setattr(refresher, "start", lambda: True)  # never fetch from a test
    running = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, refresher=refresher))
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}"
    running.shutdown()


def ask(url, method="GET", **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method, headers=headers)) as reply:
            return reply.status, reply.headers, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, b""


def test_server(server):
    status, headers, body = ask(server + "/")
    assert status == 200 and b"Streamflow" in body
    assert ask(server + "/app.js")[1]["Content-Type"] == "text/javascript"
    assert json.loads(ask(server + "/api/status")[2])["running"] is False
    assert ask(server + "/api/refresh", "POST")[0] == 200
    assert ask(server + "/api/refresh", "POST", Origin="http://evil.example")[0] == 403
    assert ask(server + "/../pyproject.toml")[0] == 404 and ask(server + "/api/other", "POST")[0] == 404


def test_the_newest_forecast_is_served(server, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LIVE", tmp_path / "none yet")  # this computer may have a newer one
    shipped = ask(server + "/live/today.json")[2]
    assert json.loads(shipped) == read("live", "today.json")
    (tmp_path / "today.json").write_text('{"generated": "2999-01-01T00:00:00+00:00"}')
    monkeypatch.setattr(paths, "LIVE", tmp_path)
    assert json.loads(ask(server + "/live/today.json?x=1")[2])["generated"].startswith("2999")
    assert ask(server + "/live/../../pyproject.toml")[0] == 404
    (tmp_path / "today.json").write_text('{"generated": "1999-01-01T00:00:00+00:00"}')
    assert ask(server + "/live/today.json")[2] == shipped


def test_two_copies_of_the_app_get_different_ports():
    first, one = start(8890, Refresher())
    second, two = start(8890, Refresher())
    first.server_close(), second.server_close()
    assert one != two
