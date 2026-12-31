"""HTTP tool server: lets an agent that runs OUTSIDE this process call the benchmark's corpus tools.

The benchmark owns the corpus and its ``search``/``read`` tools; every call goes through the trial's ``ToolSession``
(``corpus_tools.session``), which logs it. This server is only a thin JSON-over-HTTP door in front of those sessions,
so the retrieval record stays the benchmark's own, whatever the agent does with it.

Endpoints (all JSON, all need ``Authorization: Bearer <per-trial token>``; see adapters/http_agent_contract.md):

    GET  /v1/tools          -> {"tools": [{"name", "description", "parameters"}, ...]}
    POST /v1/tools/{name}   body: a JSON object with the tool's arguments
                            -> {"text": str, "retrieved_doc_ids": [str], "is_error": bool}

Security model:

* The bearer token is the ``ToolSession.token`` of exactly one trial (a random capability). An unknown, closed or
  unregistered token gets 401. A token can only ever reach its own session, so one trial can never add to (or read)
  another trial's log. Closing a session revokes its token.
* The server binds to loopback (127.0.0.1) on an ephemeral port by default. Binding anywhere else needs
  ``allow_external_bind=True`` and EXPOSES THE CORPUS TEXT to whoever can reach that port (and guess a token).
* Request bodies are capped (413), must carry a Content-Length (411) and must be a JSON object (400). Unknown tools
  are 404 and are not logged. Nothing in a request is ever printed: the server writes nothing to stderr, and its
  logger (``corpus_tools.server``, DEBUG only) records the method, a route label and the status, never headers, paths
  or bodies, so a token cannot reach a log.
* The server uses the standard library only (``http.server``), one thread per connection.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from adapters.contract import ToolSession, ToolSpec
from corpus_tools.session import ToolSessionClosed

__all__ = ["CorpusToolServer", "is_loopback_host", "resolve_bind", "DEFAULT_MAX_BODY_BYTES", "MIN_TOKEN_CHARS"]

LOGGER = logging.getLogger("corpus_tools.server")

DEFAULT_MAX_BODY_BYTES = 64 * 1024
MIN_TOKEN_CHARS = 16  # a capability token must not be guessable; ToolSession tokens are 32 hex characters
_DRAIN_MAX_BYTES = 1 << 20  # unread request body we are willing to discard before answering an error
_TOOLS_PATH = "/v1/tools"
_TOOL_PREFIX = "/v1/tools/"
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::"})


# --------------------------------------------------------------------------- #
# Hosts
# --------------------------------------------------------------------------- #
def _bare_host(host: str) -> str:
    return (host or "").strip().strip("[]").rstrip(".").lower()


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and loopback IP addresses (127.0.0.0/8, ::1). Names are NOT resolved: any other
    hostname is treated as remote, so no DNS lookup ever happens here."""
    h = _bare_host(host)
    if h == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_loopback


def resolve_bind(
    host: str, allow_external_bind: bool = False, advertise_host: Optional[str] = None
) -> Tuple[str, str, int]:
    """Decide ``(bind_host, advertise_host, address_family)`` for a tool server, or raise ``ValueError``.

    Pure (opens no socket), so the guard can be tested without binding anything. Loopback is always allowed.
    Anything else needs ``allow_external_bind=True``; a wildcard bind (0.0.0.0, ::) also needs ``advertise_host``,
    the concrete address agents are told to use."""
    bare = _bare_host(host)
    if not bare:
        raise ValueError("tool server host must not be empty")  # "" would mean "every interface" to the socket layer
    bind = "127.0.0.1" if bare == "localhost" else bare
    wildcard = bind in _WILDCARD_HOSTS
    if not is_loopback_host(bind) and not allow_external_bind:
        raise ValueError(
            f"refusing to bind the corpus tool server to non-loopback host {host!r}: that would expose the corpus text "
            "to anyone who can reach the port. Pass allow_external_bind=True only if that is intended"
        )
    advertise = _bare_host(advertise_host) if advertise_host else ("127.0.0.1" if bare == "localhost" else bind)
    if wildcard and not advertise_host:
        raise ValueError(
            f"binding to the wildcard address {host!r} needs advertise_host: the concrete address agents should connect to"
        )
    family = socket.AF_INET6 if ":" in bind else socket.AF_INET
    return bind, advertise, family


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host else host


# --------------------------------------------------------------------------- #
# The HTTP machinery
# --------------------------------------------------------------------------- #
class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address: Tuple[str, int], family: int, owner: "CorpusToolServer") -> None:
        self.address_family = family
        self.owner = owner
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind calls socket.getfqdn(host), a reverse DNS lookup: no network access wanted here.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = port

    def handle_error(self, request: Any, client_address: Any) -> None:
        # The default prints a traceback (and the client address) to stderr; keep the server silent.
        LOGGER.debug("tool server: a connection ended with an error")


class _Handler(BaseHTTPRequestHandler):
    server_version = "oc-bench-tools/1"
    sys_version = ""
    protocol_version = "HTTP/1.0"  # one request per connection: no unread body can leak into a next request

    def setup(self) -> None:
        self.timeout = self.server.owner._request_timeout_s  # StreamRequestHandler applies it to the socket
        self._body_consumed = False
        self._route = "?"
        super().setup()

    # -- silence -----------------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        pass  # request lines can carry attacker-chosen text; the route label is logged in ``_reply`` instead

    def send_error(self, code: int, message: Optional[str] = None, explain: Optional[str] = None) -> None:
        """Errors raised by ``http.server`` itself (bad request line, unsupported method) become JSON too."""
        self._reply(code, _error(_STATUS_CODES.get(code, "error"), message or "bad request"))

    # -- replies -----------------------------------------------------------------
    def _drain_unread(self) -> None:
        """Discard what the client already sent of a body we did not read, so closing the socket does not reset the
        connection before the client has read our answer. Bounded: a huge declared body is not read."""
        if self._body_consumed:
            return
        self._body_consumed = True
        length = _content_length(self.headers) if self.headers is not None else None
        if not length or length > _DRAIN_MAX_BYTES:
            return
        left = length
        try:
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                left -= len(chunk)
        except OSError:
            pass

    def _reply(self, status: int, payload: Mapping[str, Any], headers: Optional[Mapping[str, str]] = None) -> None:
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        try:
            self._drain_unread()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            pass  # the client went away
        self.close_connection = True
        LOGGER.debug("tool server %s %s -> %d", self.command or "-", self._route, status)

    def _fail(self, status: int, code: str, message: str, headers: Optional[Mapping[str, str]] = None) -> None:
        self._reply(status, _error(code, message), headers)

    # -- routing -----------------------------------------------------------------
    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _not_allowed(self) -> None:
        self._route = "method"
        self._fail(405, "method_not_allowed", "use GET /v1/tools or POST /v1/tools/{name}", {"Allow": "GET, POST"})

    do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _not_allowed

    def _handle(self, method: str) -> None:
        try:
            self._handle_inner(method)
        except OSError:
            self.close_connection = True  # timeout or reset while reading: nothing sensible to answer
        except Exception as e:  # noqa: BLE001 - never leak details, never kill the server thread
            LOGGER.warning("tool server: internal error (%s)", type(e).__name__)
            self._fail(500, "internal_error", "internal error")

    def _handle_inner(self, method: str) -> None:
        owner: CorpusToolServer = self.server.owner
        path = urlsplit(self.path).path
        name: Optional[str] = None
        if path == _TOOLS_PATH:
            self._route = "tools"
            if method != "GET":
                return self._fail(405, "method_not_allowed", "use GET /v1/tools", {"Allow": "GET"})
        elif path.startswith(_TOOL_PREFIX) and _TOOL_NAME_RE.match(path[len(_TOOL_PREFIX):]):
            self._route = "call"
            if method != "POST":
                return self._fail(405, "method_not_allowed", "use POST /v1/tools/{name}", {"Allow": "POST"})
            name = path[len(_TOOL_PREFIX):]
        else:
            self._route = "unknown"
            return self._fail(404, "not_found", "unknown path")

        session = owner._authenticate(self.headers.get_all("Authorization"))
        if session is None:
            return self._fail(
                401, "unauthorized", "missing, unknown or revoked bearer token", {"WWW-Authenticate": "Bearer"}
            )
        if name is None:
            return self._reply(200, {"tools": owner._tool_dicts()})
        if name not in owner._tool_names:
            return self._fail(404, "unknown_tool", f"no tool named {name!r}; GET /v1/tools lists them")

        args = self._read_json_object(owner._max_body_bytes)
        if args is None:
            return  # the error reply has been sent
        try:
            result = session.call(name, args)
        except ToolSessionClosed:
            owner._drop(session)
            return self._fail(
                401, "unauthorized", "missing, unknown or revoked bearer token", {"WWW-Authenticate": "Bearer"}
            )
        except Exception as e:  # noqa: BLE001
            LOGGER.warning("tool server: the tool call failed (%s)", type(e).__name__)
            return self._fail(500, "internal_error", "the tool call failed")
        self._reply(200, {
            "text": result.text,
            "retrieved_doc_ids": list(result.retrieved_doc_ids),
            "is_error": bool(result.is_error),
        })

    def _read_json_object(self, cap: int) -> Optional[Dict[str, Any]]:
        if self.headers.get("Transfer-Encoding"):
            self._fail(411, "length_required", "chunked request bodies are not supported; send Content-Length")
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._fail(411, "length_required", "Content-Length is required")
            return None
        length = _content_length(self.headers)
        if length is None:
            self._fail(400, "bad_request", "Content-Length is not a non-negative integer")
            return None
        if length > cap:
            self._fail(413, "payload_too_large", f"request body is limited to {cap} bytes")
            return None
        try:
            data = self.rfile.read(length) if length else b""
        except TimeoutError:
            self._body_consumed = True
            self._fail(408, "timeout", "the request body did not arrive in time")
            return None
        self._body_consumed = True
        if len(data) < length:
            self._fail(400, "bad_request", "the request body ended before Content-Length bytes arrived")
            return None
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            self._fail(400, "bad_request", "the body is not valid UTF-8 JSON")
            return None
        if not isinstance(parsed, dict):
            self._fail(400, "bad_request", "the body must be a JSON object with the tool's arguments (use {} for none)")
            return None
        return parsed


_STATUS_CODES = {
    400: "bad_request", 404: "not_found", 405: "method_not_allowed", 408: "timeout", 411: "length_required",
    413: "payload_too_large", 414: "uri_too_long", 431: "headers_too_large", 501: "not_implemented",
    505: "http_version_not_supported",
}


def _error(code: str, message: str) -> Dict[str, Any]:
    return {"error": code, "message": message}


def _content_length(headers: Any) -> Optional[int]:
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    raw = raw.strip()
    if not (raw.isascii() and raw.isdigit()):
        return None
    return int(raw)


def _bearer(values: Optional[List[str]]) -> Optional[str]:
    """The token of a single ``Authorization: Bearer <token>`` header, else None."""
    if not values or len(values) != 1:
        return None
    scheme, _, token = values[0].strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token or " " in token:
        return None
    return token


# --------------------------------------------------------------------------- #
# The public class
# --------------------------------------------------------------------------- #
class CorpusToolServer:
    """Serves the corpus tools over HTTP to agents that cannot call a Python ``ToolSession`` directly.

    ``specs`` are the tool definitions to advertise (``CorpusEngine.specs()``). Use ``start()`` / ``stop()`` (or a
    ``with`` block), then ``register(session)`` per trial to get the ``{"rest_url", "token"}`` to hand to the agent and
    ``unregister(session)`` when the trial ends. Closing a session also revokes its token.
    """

    def __init__(
        self,
        specs: Sequence[ToolSpec],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        allow_external_bind: bool = False,
        advertise_host: Optional[str] = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        request_timeout_s: float = 30.0,
    ) -> None:
        if max_body_bytes < 1:
            raise ValueError("max_body_bytes must be positive")
        self._bind_host, self._advertise_host, self._family = resolve_bind(host, allow_external_bind, advertise_host)
        self._port = int(port)
        self._specs = [ToolSpec(s.name, s.description, json.loads(json.dumps(s.parameters))) for s in specs]
        self._tool_names = frozenset(s.name for s in self._specs)
        self._max_body_bytes = int(max_body_bytes)
        self._request_timeout_s = float(request_timeout_s)
        self._sessions: Dict[str, ToolSession] = {}
        self._lock = threading.Lock()
        self._httpd: Optional[_HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ---------------------------------------------------------------
    def start(self) -> "CorpusToolServer":
        """Bind and serve in a background thread. Idempotent while running."""
        with self._lock:
            if self._httpd is not None:
                return self
            httpd = _HTTPServer((self._bind_host, self._port), self._family, self)
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                                      name="corpus-tool-server", daemon=True)
            self._httpd, self._thread = httpd, thread
            thread.start()
        return self

    def stop(self) -> None:
        """Stop serving and forget every registration. Idempotent."""
        with self._lock:
            httpd, thread = self._httpd, self._thread
            self._httpd = self._thread = None
            self._sessions.clear()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5)

    def __enter__(self) -> "CorpusToolServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def __repr__(self) -> str:  # tokens are capabilities: never in a repr
        state = self.rest_url if self._httpd is not None else "stopped"
        return f"CorpusToolServer({state}, sessions={len(self._sessions)})"

    @property
    def running(self) -> bool:
        return self._httpd is not None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("the tool server is not running")
        return int(self._httpd.server_address[1])

    @property
    def rest_url(self) -> str:
        """Base URL agents are told to use (no trailing slash); endpoints live under ``/v1/tools``."""
        return f"http://{_url_host(self._advertise_host)}:{self.port}"

    # -- registration ------------------------------------------------------------
    def register(self, session: ToolSession) -> Dict[str, str]:
        """Allow calls with ``session.token`` and return ``{"rest_url", "token"}`` for the agent."""
        token = getattr(session, "token", None)
        if not isinstance(token, str) or len(token) < MIN_TOKEN_CHARS or not token.isascii() or " " in token:
            raise ValueError(f"a session token must be an ASCII string of at least {MIN_TOKEN_CHARS} characters, no spaces")
        with self._lock:
            if self._httpd is None:
                raise RuntimeError("the tool server is not running; call start() first")
            existing = self._sessions.get(token)
            if existing is not None and existing is not session:
                raise ValueError("another session is already registered under this token")
            self._sessions[token] = session
        return {"rest_url": self.rest_url, "token": token}

    def unregister(self, session: ToolSession) -> None:
        """Revoke the session's token. Idempotent; the session itself is not closed."""
        self._drop(session)

    def registered_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    # -- internals used by the handler ---------------------------------------------
    def _drop(self, session: ToolSession) -> None:
        with self._lock:
            for tok in [t for t, s in self._sessions.items() if s is session]:
                del self._sessions[tok]

    def _authenticate(self, authorization: Optional[List[str]]) -> Optional[ToolSession]:
        presented = _bearer(authorization)
        if presented is None:
            return None
        probe = presented.encode("utf-8", errors="replace")
        with self._lock:
            items = list(self._sessions.items())
        found: Optional[ToolSession] = None
        for token, session in items:  # compared in constant time, every entry, no early exit
            if hmac.compare_digest(token.encode("utf-8"), probe):
                found = session
        if found is None:
            return None
        if getattr(found, "closed", False):  # CorpusToolSession exposes ``closed``; closing revokes the token
            self._drop(found)
            return None
        return found

    def _tool_dicts(self) -> List[Dict[str, Any]]:
        return [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in self._specs]
