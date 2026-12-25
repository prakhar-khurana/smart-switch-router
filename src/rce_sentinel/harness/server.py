"""Local web app for the harness: static page, JSON API, one event stream per window.

The API can run commands on this machine, so it is closed by default: loopback only, a
per-run token on every API call (kept in the URL fragment, which browsers never send), and
Host and Origin checks against DNS rebinding and cross-site requests.
"""

from __future__ import annotations

import hmac
import json
import queue
import secrets
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from rce_sentinel.harness import catalog, transfer
from rce_sentinel.harness.session import APPROVALS, Busy, Engine, Session
from rce_sentinel.harness.tools import ToolError
from rce_sentinel.portable import atif, importers
from rce_sentinel.preeval.tags import TASK_HELP

WEB = Path(__file__).parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
MAX_BODY = 32 * 1024 * 1024   # an imported conversation
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    engine: Engine
    token: str
    server_version = "harness"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    # --- plumbing ----------------------------------------------------------------------
    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _check(self, api: bool) -> None:
        port = self.server.server_address[1]   # type: ignore[index]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if self.headers.get("Host", "") not in hosts:
            raise ApiError(403, "unexpected Host header")
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{h}" for h in hosts}:
            raise ApiError(403, "cross-origin request refused")
        if api and not hmac.compare_digest(self.headers.get("X-Harness-Token", "").encode(),
                                           self.token.encode()):
            raise ApiError(401, "missing or wrong token; open the link the terminal printed")

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ApiError(413, "message is too large")
        try:
            got = json.loads(self.rfile.read(n) or b"{}")
        except ValueError as exc:
            raise ApiError(400, "body is not JSON") from exc
        if not isinstance(got, dict):
            raise ApiError(400, "body must be a JSON object")
        return got

    def _session(self, sid: str) -> Session:
        if s := self.engine.sessions.get(sid):
            return s
        raise ApiError(404, "no such session")

    def _handle(self, method: str) -> None:
        url = urlsplit(self.path)
        api = url.path.startswith("/api/")
        try:
            self._check(api)
            if not api:
                if method != "GET":
                    raise ApiError(405, "not allowed")
                self._static(url.path)
                return
            parts = url.path.strip("/").split("/")[1:]
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            self._api(method, parts, query)
        except ApiError as exc:
            self._json({"error": str(exc)}, exc.status)
        except Busy as exc:
            self._json({"error": str(exc)}, 409)
        except (ValueError, TypeError, ToolError) as exc:
            self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _static(self, path: str) -> None:
        name = path.lstrip("/") or "index.html"
        target = WEB / name
        if "/" in name or target.suffix not in TYPES or not target.is_file():
            raise ApiError(404, "not found")
        self._send(200, target.read_bytes(), TYPES[target.suffix])

    # --- API ---------------------------------------------------------------------------
    def _api(self, method: str, parts: list[str], query: dict[str, str]) -> None:
        eng = self.engine
        if parts == ["state"] and method == "GET":
            self._json(self._state())
        elif parts == ["models", "refresh"] and method == "POST":
            catalog.refresh(eng.reg)
            self._json(self._state())
        elif parts == ["prefs"] and method == "POST":
            eng.set_prefs(**self._body())
            self._json(self._state())
        elif parts == ["sessions"] and method == "POST":
            body = self._body()
            s = eng.create(str(body.get("model") or "auto"), str(body.get("approve") or "ask"))
            self._json(s.summary(), 201)
        elif parts == ["imports"] and method == "GET":
            self._json({"found": [{k: v for k, v in r.items() if k != "path"}
                                  for r in importers.find(eng.workspace.root)]})
        elif parts == ["imports"] and method == "POST":
            self._json(self._import(self._body()).summary(), 201)
        elif len(parts) == 3 and parts[0] == "sessions":
            self._for_session(method, self._session(parts[1]), parts[2], query)
        else:
            raise ApiError(404, "not found")

    def _import(self, body: dict[str, Any]) -> Session:
        """From uploaded ATIF text, or from a conversation `imports` listed; never a path."""
        if body.get("content"):
            events, info = atif.read(str(body["content"]))
        else:
            hit = next((r for r in importers.find(self.engine.workspace.root)
                        if (r["source"], r["id"]) == (body.get("source"), body.get("id"))), None)
            if hit is None:
                raise ApiError(404, "that conversation is no longer there")
            events, info = importers.load(Path(hit["path"]), hit["source"])
        return self.engine.adopt(events, info)

    def _state(self) -> dict[str, Any]:
        eng = self.engine
        eng.rescan()
        rows = sorted((s.summary() for s in list(eng.sessions.values())),
                      key=lambda r: r["updated"], reverse=True)
        return {"workspace": str(eng.workspace.root), "approvals": APPROVALS,
                "models": catalog.listing(eng.reg), "sessions": rows, "max_usd": eng.max_usd,
                "prefs": {**asdict(eng.personal.prefs), "default_usd": eng.default_usd},
                "kinds": TASK_HELP, "suggested": eng.suggestions(), "pairs": eng.personal.pairs()}

    def _for_session(self, method: str, s: Session, what: str, query: dict[str, str]) -> None:
        if method == "GET":
            if what == "events":
                self._events(s, int(query.get("after") or 0))
            elif what == "context":
                self._json(self.engine.preview(s, query.get("model") or s.settings["model"]))
            elif what == "export":
                name, text = transfer.export(s, query.get("format") or "atif")
                self._json({"name": name, "text": text})
            elif what == "changes":
                self._json({"files": s.changes()})
            elif what == "rewind":
                self._json(s.rewind(int(query.get("to") or 0), apply=False))
            else:
                raise ApiError(404, "not found")
            return
        body = self._body()
        if what == "send":
            s.configure(body.get("model"), body.get("approve"))
            s.send(str(body.get("text") or ""))
        elif what == "rewind":
            s.rewind(int(body.get("to") or 0), files=body.get("files") is not False)
        elif what == "stop":
            s.stop()
        elif what == "grade":
            if not isinstance(body.get("ok"), bool):
                raise ApiError(400, "ok must be true or false")
            s.grade(body["ok"])
        elif what == "answer":
            s.answer(str(body.get("call_id")), body.get("ok") is True,
                     body.get("remember") is True, str(body.get("reason") or ""))
        elif what == "settings":
            s.configure(body.get("model"), body.get("approve"))
            if body.get("model"):
                self.engine.prewarm(s, str(body["model"]))
        else:
            raise ApiError(404, "not found")
        self._json(s.summary())

    def _events(self, s: Session, after: int) -> None:
        q = s.watch(after)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                try:
                    ev = q.get(timeout=15)
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        finally:
            s.unwatch(q)
            self.close_connection = True


def make_app(engine: Engine, port: int = 8790, token: str | None = None
             ) -> tuple[ThreadingHTTPServer, str]:
    """(server, link to open). Always loopback: this API runs commands."""
    token = token or secrets.token_urlsafe(24)
    handler = type("BoundHandler", (Handler,), {"engine": engine, "token": token})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/#t={token}"
