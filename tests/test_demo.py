"""The demo server serves what the page asks for and nothing else; the schedule respects the time windows."""

import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from routing import official
from routing.problems.optw import instance
from scripts import build_site, serve_demo

ROOT = Path(__file__).resolve().parent.parent


def test_every_asset_is_used_and_every_one_used_exists():
    text = "".join((ROOT / name).read_text() for name in ["README.md", *(str(path.relative_to(ROOT)) for path in (ROOT / "docs").glob("*.md"))])
    used = set(re.findall(r"assets/([\w.-]+)", text))
    present = {path.name for path in (ROOT / "assets").iterdir()}
    assert present == used, f"unused: {sorted(present - used)}, missing: {sorted(used - present)}"


def test_the_home_screen_name_is_the_same_everywhere():
    manifest = json.loads((ROOT / "web-demo" / "manifest.webmanifest").read_text())
    page = (ROOT / "web-demo" / "index.html").read_text()
    title = re.search(r'name="apple-mobile-web-app-title" content="([^"]+)"', page).group(1)
    assert title == manifest["short_name"] == "Neural routing"


def test_every_file_the_page_loads_is_in_the_site():
    page = (ROOT / "web-demo" / "index.html").read_text()
    worker = (ROOT / "web-demo" / "worker.js").read_text()
    manifest = json.loads((ROOT / "web-demo" / "manifest.webmanifest").read_text())
    wanted = re.findall(r'<script src="([^"]+)"', page) + re.findall(r'<link [^>]*href="([^"]+)"', page)
    wanted += re.findall(r'"([\w./-]+\.js)"', worker.split(");")[0]) + [icon["src"] for icon in manifest["icons"]]
    wanted += ["worker.js", "models/state.onnx", "models/optw_pr01.onnx", "models/problem_t101.json"]
    speed = (ROOT / "web-demo" / "speed.html").read_text()
    speed_worker = (ROOT / "web-demo" / "speed-worker.js").read_text()
    wanted += re.findall(r'<script src="([^"]+)"', speed) + re.findall(r'<link [^>]*href="([^"]+)"', speed)
    wanted += re.findall(r'"([\w./-]+\.js)"', speed_worker.split(");")[0]) + ["speed-worker.js"]
    assert not [name for name in wanted if name not in build_site.SOURCES]
    assert all(path.is_file() for name, path in build_site.SOURCES.items() if not name.endswith((".onnx", ".json")))


def stand_ins(tmp_path):
    """The site's sources, with a small file for each one that only the export makes."""
    sources = {}
    for name, path in build_site.SOURCES.items():
        if name.startswith("models/") and name.endswith((".onnx", ".json")):
            path = tmp_path / Path(name).name
            path.write_text(name)
        sources[name] = path
    return sources


def stored_list(site):
    text = (site / "sw.js").read_text()
    return (json.loads(text.split("const ASSETS = ")[1].split(";\n")[0]),
            re.search(r"\$\{PREFIX\}(\w+)`", text).group(1))


def test_the_built_site_stores_every_file_and_changes_version_with_them(tmp_path):
    sources, site = stand_ins(tmp_path), tmp_path / "site"

    files = build_site.build(site, sources)

    on_disk = sorted(p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file())
    assert (site / ".nojekyll").is_file()  # for GitHub Pages; the page never asks for it, so it is not stored
    on_disk.remove(".nojekyll")
    assert on_disk == sorted(files)
    assets, version = stored_list(site)
    assert assets == ["./", *sorted(set(on_disk) - {"sw.js"})]
    build_site.build(site, sources)
    assert stored_list(site)[1] == version
    assert f'VERSION = "{version}"' in (site / "speed.js").read_text()
    (tmp_path / "optw_pr01.onnx").write_text("other weights")
    build_site.build(site, sources)
    assert stored_list(site)[1] != version


@pytest.fixture
def url(tmp_path):
    """The demo server's own file table, over a site built with stand-ins for the exported files."""
    site = tmp_path / "site"
    build_site.build(site, stand_ins(tmp_path))
    files = {route: site / path.relative_to(build_site.SITE) for route, path in serve_demo.FILES.items()}
    server = serve_demo.make_server("127.0.0.1", 0, files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def status(url, data=None):
    try:
        with urllib.request.urlopen(url, data=data) as reply:
            return reply.status
    except urllib.error.HTTPError as error:
        return error.code


def test_serves_the_page_and_nothing_else(url):
    types = {".js": "text/javascript", ".html": "text/html; charset=utf-8", ".png": "image/png",
             ".webmanifest": "application/manifest+json", ".wasm": "application/wasm", ".mjs": "text/javascript"}
    for route, path in serve_demo.FILES.items():
        with urllib.request.urlopen(url + route) as reply:  # every file of the site is served, with a type
            assert reply.headers["Content-Type"] == types.get(path.suffix, reply.headers["Content-Type"]), route
    for path in ["/README.md", "/../pyproject.toml", "/demo/index.html", "/.git/config"]:
        assert status(url + path) == 404


def test_nothing_is_accepted_from_the_page(url):
    assert status(f"{url}/results", b"{}") == 501
    assert status(f"{url}/results") == 404


def test_the_page_sends_nothing():
    for name in ["app.js", "worker.js", "speed.js", "speed-worker.js"]:
        assert "POST" not in (ROOT / "web-demo" / name).read_text()


@pytest.mark.skipif(shutil.which("node") is None or not official.AVAILABLE, reason="needs node and optw_rl")
@pytest.mark.parametrize("region", list(official.REGIONS))
def test_schedule_of_the_official_route_fits_the_time_windows(region):
    log = (ROOT / "tests" / "official_runs" / f"{region}_bs.log").read_text()
    route = json.loads(log.split("route: ")[1].split("\n")[0])
    nodes, dist = instance.load(region)
    problem = {"nodes": nodes.flatten().tolist(), "dist": dist.flatten().tolist()}
    script = ('const {schedule} = require("./web-demo/schedule.js");'
              'const [problem, route] = JSON.parse(require("fs").readFileSync(0));'
              "console.log(JSON.stringify(schedule(problem, route)));")

    # On standard input: an instance is too long for a command-line argument on Linux.
    out = subprocess.run(["node", "-e", script], cwd=ROOT, check=True, capture_output=True, text=True,
                         input=json.dumps([problem, route])).stdout

    visits = json.loads(out)
    assert [v["node"] for v in visits] == route[1:]
    assert all(v["begin"] <= v["close"] for v in visits[:-1])
    assert visits[-1]["leave"] <= float(nodes[0, 6])
    assert sum(v["score"] for v in visits) == {"pr01": 308, "t101": 399}[region]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_progress_runs_from_the_start_to_the_last_closing():
    # start at 100, one place closing at 300, return limit 1000
    nodes = [0, 0, 0, 100, 1000, 0, 1000] + [0, 0, 0, 0, 300, 1, 1000] + [0, 0, 0, 100, 1000, 0, 1000]
    script = ('const {progress} = require("./web-demo/schedule.js");'
              f"const p = {{nodes: {nodes}}};"
              "console.log(JSON.stringify([100, 200, 900, undefined].map((t) => progress(p, t))));")

    out = subprocess.run(["node", "-e", script], cwd=ROOT, check=True, capture_output=True, text=True).stdout

    assert json.loads(out) == [0, 0.5, 1, 1]


def test_a_missing_model_file_says_how_to_make_it(tmp_path):
    with pytest.raises(SystemExit, match="scripts.export"):
        build_site.build(tmp_path / "site", {"models/state.onnx": tmp_path / "not-there.onnx"})
