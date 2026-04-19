"""Static WebUI + thin proxy for the LTX-2 video generation service.

Serves ``index.html`` at ``/`` and proxies ``/api/*`` to the backend
(default ``http://127.0.0.1:8000``). Video downloads are served straight
from the local outputs directory when available (falls back to proxy).

Run:
    python scripts/webui/server.py
    python scripts/webui/server.py --port 8888 --backend http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"

logger = logging.getLogger("ltx2-webui")

_JOB_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _make_handler(backend: str, outputs_dir: Path) -> type[BaseHTTPRequestHandler]:
    backend = backend.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            logger.info("%s - %s", self.address_string(), fmt % args)

        # ---------------- routing ----------------
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._serve_index()
                return
            if path == "/healthz":
                self._proxy("GET", "/healthz")
                return
            video = self._match_video(path)
            if video is not None:
                self._serve_video(video)
                return
            api = self._match_api(path)
            if api is not None:
                self._proxy("GET", api)
                return
            self._send_text(HTTPStatus.NOT_FOUND, "not found\n")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            api = self._match_api(path)
            if api is None:
                self._send_text(HTTPStatus.NOT_FOUND, "not found\n")
                return
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            ctype = self.headers.get("content-type", "application/json")
            self._proxy("POST", api, body=body, content_type=ctype)

        # ---------------- helpers ----------------
        def _match_api(self, path: str) -> str | None:
            """``/api/foo`` -> ``/v1/foo``; ``/api/healthz`` -> ``/healthz``."""
            if not path.startswith("/api/"):
                return None
            tail = path[len("/api/"):]
            if tail in ("healthz", "metrics"):
                return "/" + tail
            return "/v1/" + tail

        def _match_video(self, path: str) -> str | None:
            m = re.match(r"^/api/jobs/([^/]+)/video$", path)
            if not m:
                return None
            job_id = m.group(1)
            return job_id if _JOB_ID_RE.match(job_id) else None

        def _serve_index(self) -> None:
            try:
                data = INDEX.read_bytes()
            except FileNotFoundError:
                self._send_text(HTTPStatus.INTERNAL_SERVER_ERROR, "index.html missing\n")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("content-type", "text/html; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _serve_video(self, job_id: str) -> None:
            """Serve the mp4 directly from disk. Defense-in-depth path check."""
            target = (outputs_dir / f"{job_id}.mp4").resolve()
            if not target.is_relative_to(outputs_dir.resolve()):
                self._send_text(HTTPStatus.FORBIDDEN, "forbidden\n")
                return
            if not target.exists():
                # Proxy-fall-through: the backend container sees the same file
                # via its own bind-mount, so try that before 404ing.
                self._proxy("GET", f"/v1/jobs/{job_id}/video")
                return
            size = target.stat().st_size
            self.send_response(HTTPStatus.OK)
            self.send_header("content-type", "video/mp4")
            self.send_header("content-length", str(size))
            self.send_header("accept-ranges", "none")
            self.send_header("cache-control", "no-store")
            self.send_header("content-disposition", f'inline; filename="{job_id}.mp4"')
            self.end_headers()
            with target.open("rb") as fh:
                while chunk := fh.read(1 << 16):
                    self.wfile.write(chunk)

        def _proxy(
            self,
            method: str,
            backend_path: str,
            *,
            body: bytes | None = None,
            content_type: str | None = None,
        ) -> None:
            url = backend + backend_path
            req = urllib.request.Request(url, data=body, method=method)
            if content_type:
                req.add_header("content-type", content_type)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self._relay_response(resp)
            except urllib.error.HTTPError as err:
                # Surface the backend's actual status + body to the browser
                self._relay_response(err)
            except urllib.error.URLError as err:
                self._send_text(HTTPStatus.BAD_GATEWAY, f"backend unreachable: {err.reason}\n")

        def _relay_response(self, resp: object) -> None:
            status = resp.status if hasattr(resp, "status") else resp.code  # type: ignore[attr-defined]
            headers = resp.headers  # type: ignore[attr-defined]
            data = resp.read()  # type: ignore[attr-defined]
            self.send_response(status)
            for k, v in headers.items():
                kl = k.lower()
                if kl in ("transfer-encoding", "connection", "content-length"):
                    continue
                self.send_header(k, v)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)

        def _send_text(self, status: HTTPStatus, text: str) -> None:
            body = text.encode()
            self.send_response(status)
            self.send_header("content-type", "text/plain; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(description="LTX-2 Video Studio WebUI")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--backend", default=os.environ.get("LTX_BACKEND", "http://127.0.0.1:8000"))
    ap.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path(os.environ.get("LTX_OUTPUTS_DIR", HERE.parent.parent / ".omc/artifacts/videos")),
    )
    args = ap.parse_args()

    outputs = args.outputs_dir.resolve()
    handler = _make_handler(args.backend, outputs)
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    logger.info("WebUI on http://%s:%d  →  backend %s  outputs=%s",
                args.host, args.port, args.backend, outputs)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
