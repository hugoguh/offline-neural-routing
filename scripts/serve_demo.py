"""Serve the demo page: uv run -m scripts.serve_demo (after uv run -m scripts.export).

It builds the demo into build/site/ (see scripts/build_site.py) and serves only those files. Offline use needs HTTPS or
this computer's own http://127.0.0.1 address; over the network in plain HTTP the page works but is not saved.
The models have the real weights: run this on a network you trust, and stop it when done.
"""

import argparse
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.build_site import SITE, SOURCES, build

FILES = {"/": SITE / "index.html", **{f"/{name}": SITE / name for name in [*SOURCES, "sw.js"]}}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
         ".wasm": "application/wasm", ".onnx": "application/octet-stream",
         ".png": "image/png", ".txt": "text/plain; charset=utf-8", ".webmanifest": "application/manifest+json"}

def make_server(host: str, port: int, files: dict = FILES) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes = b"", content_type: str = "text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.path.split("?")[0]
            file = files.get(route)
            if file is None or not file.is_file():
                return self.reply(404)
            self.reply(200, file.read_bytes(), TYPES[file.suffix])

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    build()
    server = make_server(options.host, options.port)
    name = socket.gethostname().removesuffix(".local")
    print(f"on this computer:          http://127.0.0.1:{options.port}/   (can be saved for offline use)")
    print(f"on a device on the network: http://{name}.local:{options.port}/   (works, but is not saved)")
    print("Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
