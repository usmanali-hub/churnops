"""Stdlib-only HTTP serving surface around the core scorer.

POST /predict  {"rows": [{feature: value, ...}, ...]}
               -> {"predictions": [{"churn_probability": ..., ...}]}
GET  /health   -> {"status": "ok", "version": ...}
Invalid input returns HTTP 400 with {"error": "..."}; nothing is scored.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .model import MODEL_VERSION

MAX_ROWS = 1000
MAX_BODY_BYTES = 1_000_000


def make_handler(scorer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test/CLI output clean
            pass

        def _send(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "version": MODEL_VERSION})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(400, {"error": "missing or oversized body"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                rows = payload["rows"]
                if not isinstance(rows, list) or len(rows) > MAX_ROWS:
                    raise ValueError(f"rows must be a list of at most {MAX_ROWS}")
                predictions = scorer.score_rows(rows)
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, {"predictions": predictions})

    return Handler


def serve(scorer, host: str = "127.0.0.1", port: int = 8000):
    server = ThreadingHTTPServer((host, port), make_handler(scorer))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
