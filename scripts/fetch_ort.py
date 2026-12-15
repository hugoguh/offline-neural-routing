"""Download the onnxruntime-web files into third_party/ort/. Run with: uv run -m scripts.fetch_ort"""

import urllib.request
from pathlib import Path

# Pin one version. Check https://www.jsdelivr.com/package/npm/onnxruntime-web for the latest.
VERSION = "1.30.0"
BASE = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{VERSION}/dist/"
FILES = [
    "ort.wasm.min.js",              # JS API (WASM backend only), defines global `ort`
    "ort-wasm-simd-threaded.mjs",   # loader glue
    "ort-wasm-simd-threaded.wasm",  # ONNX Runtime compiled to WebAssembly (~10+ MB)
]

out = Path(__file__).resolve().parents[1] / "third_party" / "ort"
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    print("downloading", name)
    urllib.request.urlretrieve(BASE + name, out / name)

# The notices of the software built into the WebAssembly file; the npm package does not carry them.
urllib.request.urlretrieve(f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{VERSION}/ThirdPartyNotices.txt",
                           out / "ThirdPartyNotices.txt")

print("done")