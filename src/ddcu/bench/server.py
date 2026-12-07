"""Local static server for one benchmark app, with source patches and server faults.

`AppServer(app_dir, patches, faults)` serves `<app_dir>/site/` on a free localhost port. An app
may ship `mock_api.py` (a `ConduitApi`-style class with `handle(...)`), which then answers
`/api/*`. A fresh server per run means fresh in-memory backend state and a fresh browser origin
(so no localStorage carries over).

- `patches`: {"file": "js/app.js", "find": "...", "replace": "..."}; the file is rewritten in
  memory before serving, and `find` must occur, so a stale patch fails loudly.
- `faults`: {"match": "POST /api/articles", "status": 500}; matching requests get that status.
- `/__fault/<status>` always answers with that status, for injected scripts that simulate a
  failing backend call.
"""

from __future__ import annotations

import importlib.util
import json
import mimetypes
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

from ddcu.bench.paths import bench_dir

_FAULT_ROUTE = re.compile(r"/__fault/(\d{3})")


def load_api(app_dir: Path):
    path = app_dir / "mock_api.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"bench_api_{app_dir.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ConduitApi()


class AppServer:
    def __init__(self, app: str, patches: list[dict] | None = None, faults: list[dict] | None = None,
                 apps_dir: Path | None = None):
        self.app_dir = (apps_dir or bench_dir() / "apps") / app
        self.site = (self.app_dir / "site").resolve()
        if not self.site.is_dir():
            raise FileNotFoundError(f"{self.site} missing: run bench/apps/{app}/build.sh")
        self.faults = faults or []
        self.api = load_api(self.app_dir)
        self.overrides = self._patched_files(patches or [])
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_port}/"

    def start(self) -> AppServer:
        # A short poll: shutdown() waits up to one poll interval (0.5 s by default) per flow.
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> AppServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _patched_files(self, patches: list[dict]) -> dict[str, bytes]:
        overrides: dict[str, str] = {}
        for patch in patches:
            name = patch["file"]
            path = self.site / name
            text = overrides.get(name) or path.read_text()
            if patch["find"] not in text:
                raise ValueError(f"patch for {self.app_dir.name}/{name}: {patch['find']!r} not found")
            overrides[name] = text.replace(patch["find"], patch["replace"], 1)
        return {name: text.encode() for name, text in overrides.items()}

    def _fault_status(self, method: str, path: str) -> int | None:
        for fault in self.faults:
            verb, _, prefix = fault["match"].partition(" ")
            if verb == method and path.startswith(prefix):
                return int(fault["status"])
        return None

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, payload: dict) -> None:
                self._send(status, json.dumps(payload).encode(), "application/json")

            def _serve(self, method: str) -> None:
                url = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                if (m := _FAULT_ROUTE.fullmatch(url.path)):
                    return self._json(int(m.group(1)), {"errors": {"server": ["injected fault"]}})
                if (status := server._fault_status(method, url.path)) is not None:
                    return self._json(status, {"errors": {"server": ["injected fault"]}})
                if url.path.startswith("/api/") and server.api is not None:
                    body = json.loads(raw) if raw else None
                    status, payload = server.api.handle(method, url.path, dict(parse_qsl(url.query)), body,
                                                        dict(self.headers))
                    return self._json(status, payload)
                if method != "GET":
                    return self._json(405, {"errors": {"method": ["not allowed"]}})
                self._static(url.path)

            def _static(self, url_path: str) -> None:
                rel = url_path.lstrip("/") or "index.html"
                if rel.endswith("/"):
                    rel += "index.html"
                path = (server.site / rel).resolve()
                if server.site not in path.parents and path != server.site:
                    return self._json(403, {})
                if rel in server.overrides:
                    body = server.overrides[rel]
                elif path.is_file():
                    body = path.read_bytes()
                else:
                    return self._send(404, b"not found", "text/plain")
                content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self._send(200, body, content_type)

            def do_GET(self) -> None:
                self._serve("GET")

            def do_POST(self) -> None:
                self._serve("POST")

            def do_PUT(self) -> None:
                self._serve("PUT")

            def do_DELETE(self) -> None:
                self._serve("DELETE")

        return Handler
