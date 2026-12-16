"""Put the demo into one folder, build/site/, that works offline once loaded: uv run -m scripts.build_site (after
uv run -m scripts.export). scripts/serve_demo.py does this itself.

The folder holds the real model weights.
"""

import hashlib
import json
import shutil
from pathlib import Path

from routing import official

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build" / "site"
ORT = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
ICONS = ["icon-180.png", "icon-192.png", "icon-512.png"]
# path in the site -> source file. The site is flat, so that the page loads each script by its name alone.
SOURCES = {
    **{name: ROOT / "web-demo" / name
       for name in ["index.html", "app.js", "worker.js", "schedule.js", "manifest.webmanifest",
                    "speed.html", "speed.js", "speed-worker.js"]},
    **{name: ROOT / "js" / name for name in ["tensors.js", "search.js", "optw-pointer-network.js"]},
    "optw.js": ROOT / "js" / "problems" / "optw.js",
    "optw-edit.js": ROOT / "js" / "problems" / "optw-edit.js",
    "pointer-network.js": ROOT / "js" / "models" / "pointer-network.js",
    **{f"icons/{name}": ROOT / "web-demo" / "icons" / name for name in ICONS},
    "THIRD_PARTY_NOTICES.txt": ROOT / "THIRD_PARTY_NOTICES.txt",
    "models/state.onnx": ROOT / "build" / "state.onnx",
    **{f"models/{name}": ROOT / "build" / name
       for region in official.REGIONS for name in [f"optw_{region}.onnx", f"problem_{region}.json"]},
    **{f"ort/{name}": ROOT / "third_party" / "ort" / name for name in [*ORT, "ThirdPartyNotices.txt"]},
}


def build(out: Path = SITE, sources: dict = SOURCES) -> list[str]:
    """Write the folder afresh and return the names of its files, the service worker included."""
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}\nThe model files are made with: uv run -m scripts.export")
    shutil.rmtree(out, ignore_errors=True)
    digest = hashlib.sha256()
    for name, source in sorted(sources.items()):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / name)
        digest.update(name.encode() + source.read_bytes())
    template = (ROOT / "web-demo" / "sw.js").read_text()
    digest.update(template.encode())
    assets = ["./", *sorted(sources)]
    worker = template.replace("__VERSION__", digest.hexdigest()[:12]).replace("__ASSETS__", json.dumps(assets))
    (out / "sw.js").write_text(worker)
    if "speed.js" in sources:  # the speed test shows and reports which version it timed
        page = out / "speed.js"
        page.write_text(page.read_text().replace("__VERSION__", digest.hexdigest()[:12]))
    (out / ".nojekyll").touch()  # GitHub Pages: serve the files as they are, without the Jekyll step
    return [*sorted(sources), "sw.js"]


if __name__ == "__main__":
    files = build()
    size = sum((SITE / name).stat().st_size for name in files)
    print(f"wrote {len(files)} files, {size / 1024**2:.0f} MB, to build/site/")
