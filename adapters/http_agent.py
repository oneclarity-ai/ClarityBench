"""``HttpAgentAdapter``: plug an agent that runs elsewhere into the benchmark through the "BAP v1" HTTP contract.

The contract (protocol id ``oc-bench/1``; full text in adapters/http_agent_contract.md) is a small subset of the A2A
protocol: task states, messages made of parts, artifacts. In short:

    GET    /v1/card                the agent describes itself (becomes the run's ``SystemCard``)
    POST   /v1/trials              one trial; the answer is a ``text/event-stream`` ending in ``final`` or ``error``
    DELETE /v1/trials/{trial_id}   best-effort cancel (sent on timeout, budget overrun, abandonment)

Every request carries ``Authorization: Bearer <agent token>``. The token is a secret the agent's owner gives us; it is
read only from the mapping handed to ``build_http_agent_adapter`` and never appears in a transcript, error or log.

If ``provide_tools`` is true (the default) the agent works on the benchmark's own corpus through its ``search``/``read``
tools: this adapter serves them over HTTP (``corpus_tools.server.CorpusToolServer``) with a per-trial token, so the
benchmark's own tool log is the retrieval record (``trace_source = "harness_observed"``) and whatever the agent says
about its own steps is only kept as ``agent:`` messages. The corpus text then travels to the agent, so a REMOTE agent
is refused unless ``allow_external_corpus_access=True``. With ``provide_tools=False`` no corpus text leaves; the agent
uses its own tools and copy of the corpus, and its steps are recorded as it reported them (``agent_reported``).

What the agent receives is only: a trial id (random, unrelated to task ids), the question with the neutral
format hint, the limits, and (with tools) the tool endpoint. Never a gold id, category, scope or ground truth.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
from urllib.parse import quote

import httpx

from adapters.contract import (
    AgentOutput, RunContext, SystemCard, ToolEvent, ToolSession, TrialFailure, TrialRecorder, TrialSpec, Usage,
)
from corpus_tools.server import CorpusToolServer, is_loopback_host

__all__ = [
    "PROTOCOL", "TOKEN_ENV_VAR", "HttpAgentAdapter", "build_http_agent_adapter",
    "HttpAgentError", "AgentProtocolError", "AgentFailedError", "AgentHTTPError", "AgentConnectionError",
]

PROTOCOL = "oc-bench/1"
TOKEN_ENV_VAR = "HTTP_AGENT_TOKEN"

DEFAULT_TIMEOUT_S = 30.0  # connect/write/pool timeout, card fetch; the stream's read timeout is the trial deadline
DEFAULT_IDLE_READ_S = 300.0  # longest silence tolerated on the stream when the trial has no deadline
CANCEL_TIMEOUT_S = 2.0  # a cancel must never delay the end of a trial for long
MAX_CARD_BYTES = 256 * 1024
MAX_EVENT_BYTES = 1 << 20  # one SSE event (a final answer is one event)
MAX_STREAM_BYTES = 16 << 20
MAX_AGENT_STEPS = 200  # agent-reported ``step`` events kept per trial; more are counted, not recorded
MAX_STEP_TEXT = 2000
MAX_STEP_IDS = 200
MAX_REFS = 500
_MIN_SCRUB_CHARS = 6  # secrets shorter than this are not worth scrubbing (they would mangle ordinary text)
_TOKEN_RE = re.compile(r"^[\x21-\x7e]+$")  # visible ASCII, no whitespace: safe inside a header value
_NETWORKS = ("none", "tools_only", "open")
_STEP_TYPES = ("tool_call", "reasoning", "message")
_NON_TERMINAL_STATES = ("SUBMITTED", "WORKING")
_TERMINAL_STATES = ("COMPLETED", "FAILED", "CANCELED", "REJECTED")


# --------------------------------------------------------------------------- #
# Errors. Anything that is not a TrialFailure ends the trial as "crashed" (see harness/runner.py). None of these
# messages ever contains a token or a request header.
# --------------------------------------------------------------------------- #
class HttpAgentError(Exception):
    """Base class of the errors this adapter raises for a misbehaving agent."""


class AgentProtocolError(HttpAgentError):
    """The agent's answer does not follow the contract (no terminal event, bad JSON, wrong state, no answer, ...)."""


class AgentFailedError(HttpAgentError):
    """The agent reported that the trial FAILED (or was CANCELED) on its side."""


class AgentHTTPError(HttpAgentError):
    """The agent answered with an HTTP error status (5xx, or a 4xx that is not an authentication problem)."""


class AgentConnectionError(HttpAgentError):
    """The agent could not be reached, or the connection broke."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _check_url(url: str) -> Tuple[str, str]:
    """``(base_url without trailing slash, host)``; ValueError for anything but a plain http(s) URL with a host. A URL
    with embedded credentials is refused: they would end up in logs and error messages."""
    try:
        parsed = httpx.URL(url) if url else None
    except httpx.InvalidURL:
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.host:
        raise ValueError("the agent URL must be an http(s) URL with a host")
    if parsed.userinfo:
        raise ValueError("the agent URL must not contain credentials; give the token separately (HTTP_AGENT_TOKEN)")
    if parsed.query or parsed.fragment:
        raise ValueError("the agent URL must be a base URL without query or fragment")
    return url.rstrip("/"), parsed.host


def _check_token(token: Optional[str]) -> Optional[str]:
    if token is None:
        return None
    if not isinstance(token, str) or not _TOKEN_RE.match(token):
        raise ValueError("the agent token must be a non-empty string of visible ASCII characters without spaces")
    return token


def _opt_str(value: Any, limit: int = 500) -> Optional[str]:
    return value.strip()[:limit] if isinstance(value, str) and value.strip() else None


def _opt_count(value: Any) -> Optional[int]:
    """A usage counter if the agent sent a real non-negative integer, else None (never a silent 0)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _setup_error(message: str) -> TrialFailure:
    return TrialFailure("setup_error", message)


class _SSEParser:
    """Incremental Server-Sent-Events parser over raw bytes (httpx's own line splitting also splits on characters
    that are legal inside JSON text). Handles ``\\n``, ``\\r\\n`` and ``\\r`` line ends across chunk boundaries,
    ``:`` comments, multi-line ``data:`` and ignores ``id:`` / ``retry:``. ``feed`` and ``finish`` yield
    ``(event_name, data_text)``; an event still open at the end of the stream is dispatched by ``finish``."""

    _EOL = re.compile(rb"\r\n|\r|\n")

    def __init__(self) -> None:
        self._buf = b""
        self._event = ""
        self._data: List[str] = []
        self._size = 0
        self._first = True

    def feed(self, chunk: bytes) -> Iterator[Tuple[str, str]]:
        self._buf += chunk
        while True:
            m = self._EOL.search(self._buf)
            if m is None:
                if len(self._buf) > MAX_EVENT_BYTES:
                    raise AgentProtocolError("an event line from the agent is too long")
                return
            if m.group() == b"\r" and m.end() == len(self._buf):
                return  # might be the first half of \r\n: wait for the next chunk
            line, self._buf = self._buf[:m.start()], self._buf[m.end():]
            out = self._line(line)
            if out is not None:
                yield out

    def finish(self) -> Iterator[Tuple[str, str]]:
        if self._buf.endswith(b"\r"):
            self._buf = self._buf[:-1]  # a lone CR at the very end is a line end
        if self._buf:
            out = self._line(self._buf)
            self._buf = b""
            if out is not None:
                yield out
        out = self._dispatch()
        if out is not None:
            yield out

    def _dispatch(self) -> Optional[Tuple[str, str]]:
        name, data = self._event or "message", self._data
        self._event, self._data, self._size = "", [], 0
        return (name, "\n".join(data)) if data else None

    def _line(self, raw: bytes) -> Optional[Tuple[str, str]]:
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise AgentProtocolError("the event stream is not valid UTF-8") from None
        if self._first:
            self._first = False
            line = line.lstrip("\ufeff")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value
        elif field == "data":
            self._size += len(value) + 1
            if self._size > MAX_EVENT_BYTES:
                raise AgentProtocolError("an event from the agent is too large")
            self._data.append(value)
        return None


class _Trial:
    """Mutable bookkeeping for one trial (never shared between trials)."""

    def __init__(self, wire_id: str, started_at: float) -> None:
        self.wire_id = wire_id
        self.started_at = started_at
        self.sent = False  # the request reached the point of being sent: a cancel makes sense
        self.ended = False  # the trial is over on the agent's side (final / error / HTTP error): no cancel needed
        self.cancelled = False
        self.usage_seen = False
        self.agent_steps = 0
        self.dropped_steps = 0
        self.last_seq = 0  # highest ToolEvent.seq already copied into the recorder
        self.secrets: List[str] = []


# --------------------------------------------------------------------------- #
# The adapter
# --------------------------------------------------------------------------- #
class HttpAgentAdapter:
    """Implements ``contract.AgentAdapterV2`` for an agent behind the BAP v1 HTTP contract."""

    def __init__(
        self,
        base_url: str,
        *,
        token: Optional[str] = None,
        provide_tools: bool = True,
        tool_server_host: str = "127.0.0.1",
        allow_external_corpus_access: bool = False,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Callable[[], float] = time.monotonic,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._base_url, self._host = _check_url(base_url)
        self._token = _check_token(token)
        self.provide_tools = bool(provide_tools)
        self.tool_server_host = tool_server_host
        self.allow_external_corpus_access = bool(allow_external_corpus_access)
        self._clock = clock
        self._timeout_s = float(timeout_s)
        # The harness reads these two (see harness/runner.py): tools only when we serve them, and the trace is
        # "harness_observed" only when it is rebuilt from the benchmark's own tool log.
        self.needs_tools = self.provide_tools
        self.trace_source = "harness_observed" if self.provide_tools else "agent_reported"
        # no redirects (a redirect must not carry the bearer token to another host), no proxy/netrc from the environment
        self._client = httpx.Client(transport=transport, timeout=self._timeout_s, follow_redirects=False, trust_env=False)
        self._tool_server: Optional[CorpusToolServer] = None
        self._tool_specs: List[Dict[str, Any]] = []
        self._tool_spec_sha256: Optional[str] = None
        self._card: Optional[SystemCard] = None
        self._closed = False

    def __repr__(self) -> str:  # never the token
        return f"HttpAgentAdapter({self._base_url!r}, provide_tools={self.provide_tools})"

    # -- identity ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self._card.name if self._card else f"http-agent:{self._host}"

    @property
    def model_version(self) -> str:
        return self._card.version if self._card else "unknown"

    def card(self) -> SystemCard:
        if self._card is not None:
            return self._card
        return SystemCard(
            name=self.name, version=self.model_version, kind="external",
            tool_profile="bench-standard" if self.provide_tools else "agent-own-tools",
            network="open", params={"bap_protocol": PROTOCOL, "bench_tools_provided": self.provide_tools},
            notes="card not fetched yet (prepare() has not run)",
        )

    # -- prepare -------------------------------------------------------------------
    def prepare(self, ctx: RunContext) -> None:
        if self._closed:
            raise _setup_error("the adapter is closed")
        remote = not is_loopback_host(self._host)
        if self.provide_tools:
            if remote and not self.allow_external_corpus_access:
                raise _setup_error(
                    f"refusing to send the corpus to the remote agent host {self._host!r}: with provide_tools the "
                    "benchmark's tools serve the corpus text to the agent, so a remote party would receive it. "
                    "Pass allow_external_corpus_access=True only if that is intended, or provide_tools=False so the "
                    "agent uses its own tools and copy of the corpus"
                )
            if ctx.tools is None:
                raise _setup_error("provide_tools needs the benchmark corpus tools (RunContext.tools is None)")
        card = self._fetch_card()
        system_card = self._make_card(card, ctx, remote)
        if self.provide_tools and self._tool_server is None:
            specs = list(ctx.tools.specs())  # type: ignore[union-attr]  # checked above
            try:
                server = CorpusToolServer(
                    specs, host=self.tool_server_host, allow_external_bind=self.allow_external_corpus_access
                ).start()
            except (ValueError, OSError) as e:
                raise _setup_error(f"cannot start the corpus tool server on {self.tool_server_host!r}: {e}") from None
            self._tool_server = server
            self._tool_specs = [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in specs]
            self._tool_spec_sha256 = getattr(ctx.tools, "spec_sha256", None)
        system_card.tool_spec_sha256 = self._tool_spec_sha256 if self.provide_tools else None
        self._card = system_card

    def _headers(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        headers = dict(extra or {})
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _fetch_card(self) -> Dict[str, Any]:
        url = f"{self._base_url}/v1/card"
        try:
            with self._client.stream("GET", url, headers=self._headers({"Accept": "application/json"}),
                                     timeout=self._timeout_s) as response:
                status = response.status_code
                if status in (401, 403):
                    raise _setup_error(
                        f"the agent at {self._base_url} rejected the credentials (HTTP {status}); "
                        f"check {TOKEN_ENV_VAR}"
                    )
                if status != 200:
                    raise _setup_error(f"GET /v1/card on {self._base_url} returned HTTP {status}; expected 200")
                raw = b""
                for chunk in response.iter_bytes():
                    raw += chunk
                    if len(raw) > MAX_CARD_BYTES:
                        raise _setup_error("the agent's card is larger than 256 KiB")
        except httpx.HTTPError as e:
            raise _setup_error(f"cannot reach the agent at {self._base_url}: {type(e).__name__}") from None
        try:
            card = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _setup_error("the agent's card is not valid JSON") from None
        if not isinstance(card, dict):
            raise _setup_error("the agent's card must be a JSON object")
        return card

    def _make_card(self, card: Mapping[str, Any], ctx: RunContext, remote: bool) -> SystemCard:
        protocol = card.get("protocol")
        if protocol != PROTOCOL:
            raise _setup_error(
                f"protocol mismatch: the agent speaks {protocol!r} (card.protocol), this harness speaks {PROTOCOL!r}"
            )
        name, version = _opt_str(card.get("name"), 200), _opt_str(card.get("version"), 100)
        if not name or not version:
            raise _setup_error("the agent's card must carry a non-empty 'name' and 'version'")
        notes: List[str] = []
        declared_kind = card.get("kind")
        network = card.get("network")
        if network is None:
            network = "open"
            notes.append("network not declared by the agent; recorded as 'open'")
        elif network not in _NETWORKS:
            raise _setup_error(f"card.network must be one of {list(_NETWORKS)}, got {network!r}")
        profile = _opt_str(card.get("tool_profile"), 100)
        if self.provide_tools:
            profile = profile or "bench-standard"
        else:
            # no benchmark tools are given, so a card claiming them would misdescribe what was evaluated
            if not profile or profile == "bench-standard":
                raise _setup_error(
                    "provide_tools is off, so the agent uses its own tools: its card must set tool_profile to a name "
                    "other than 'bench-standard'"
                )
        tools = card.get("tools")
        params = dict(card.get("params")) if isinstance(card.get("params"), dict) else {}
        params.update({"bap_protocol": PROTOCOL, "bench_tools_provided": self.provide_tools})
        if declared_kind not in (None, "external"):
            params["declared_kind"] = str(declared_kind)[:50]
        if remote and self._base_url.startswith("http://"):
            notes.append("agent URL is plain http to a non-loopback host: the token and trial data are unencrypted")
        agent_notes = _opt_str(card.get("notes"), 2000)
        return SystemCard(
            name=name,
            version=version,
            kind="external",  # always: whatever the agent calls itself, it is evaluated as an external system
            provider=_opt_str(card.get("provider"), 100),
            model_id=_opt_str(card.get("model_id"), 200),
            tool_profile=profile,
            tools=[t for t in tools if isinstance(t, str)][:200] if isinstance(tools, list) else [],
            has_own_memory=card.get("has_own_memory") is True,
            network=network,  # type: ignore[arg-type]
            params=params,
            notes="; ".join(([agent_notes] if agent_notes else []) + notes),
        )

    # -- close ---------------------------------------------------------------------
    def close(self) -> None:
        """Stop the tool server and close the HTTP client. Idempotent."""
        if self._closed:
            return
        self._closed = True
        server, self._tool_server = self._tool_server, None
        if server is not None:
            server.stop()
        self._client.close()

    # -- one trial -------------------------------------------------------------------
    def run(self, spec: TrialSpec, rec: TrialRecorder) -> AgentOutput:
        if self._card is None or self._closed:
            raise TrialFailure("setup_error", "prepare() was not called before run(), or the adapter is closed")
        use_tools = self.provide_tools
        if use_tools and (spec.tools is None or self._tool_server is None):
            raise TrialFailure("setup_error", "provide_tools is on but the trial has no tool session")
        if rec.frozen or rec.expired():
            raise TrialFailure("timeout", "the trial deadline passed before the request was sent")

        # random and new for every attempt: unlinkable to task ids, and a retry (or a stale cancel for an earlier
        # attempt that is still running over there) can never be mistaken for this one
        wire_id = "tr-" + secrets.token_hex(10)
        trial = _Trial(wire_id, self._clock())
        if self._token:
            trial.secrets.append(self._token)
        question = spec.question + (f"\n\n{spec.answer_format_hint}" if spec.answer_format_hint else "")
        body: Dict[str, Any] = {
            "protocol": PROTOCOL,
            "trial_id": wire_id,
            "message": {"role": "user", "parts": [{"type": "text", "text": question}]},
            "tools": None,
            "limits": {
                "timeout_s": spec.limits.timeout_s,
                "max_turns": spec.limits.max_turns,
                "max_total_tokens": spec.limits.max_total_tokens,
                "max_tool_calls": spec.limits.max_tool_calls,
            },
        }
        session: Optional[ToolSession] = None
        if use_tools:
            session = spec.tools
            reg = self._tool_server.register(session)  # type: ignore[union-attr]  # checked above
            trial.secrets.append(reg["token"])
            body["tools"] = {"rest_url": reg["rest_url"], "token": reg["token"], "specs": self._tool_specs}

        try:
            return self._exchange(spec, rec, body, trial, session)
        except BaseException:
            if trial.sent and not trial.ended:
                self._cancel(trial)
            raise
        finally:
            try:
                if session is not None:
                    self._sync_tool_steps(session, rec, trial)  # also after a failure: calls already made stay recorded
                if trial.dropped_steps:
                    rec.note(f"{trial.dropped_steps} further agent step events were not recorded")
                if rec.snapshot_steps():  # not before: a note alone must not make an empty trace look like a trace
                    rec.note(f"agent trial id: {wire_id}")
                if not trial.usage_seen:
                    rec.add_usage(Usage(), "unreported")  # makes the totals incomplete -> tokens stay None
            finally:
                if session is not None and self._tool_server is not None:
                    self._tool_server.unregister(session)

    def _timeouts(self, rec: TrialRecorder) -> httpx.Timeout:
        left = rec.remaining_s()
        short = self._timeout_s if left is None else min(self._timeout_s, left)
        read = DEFAULT_IDLE_READ_S if left is None else left
        return httpx.Timeout(connect=max(short, 0.05), read=max(read, 0.05), write=max(short, 0.05), pool=max(short, 0.05))

    def _exchange(
        self, spec: TrialSpec, rec: TrialRecorder, body: Dict[str, Any], trial: _Trial, session: Optional[ToolSession]
    ) -> AgentOutput:
        url = f"{self._base_url}/v1/trials"
        headers = self._headers({"Accept": "text/event-stream"})
        try:
            trial.sent = True
            with self._client.stream("POST", url, headers=headers, json=body, timeout=self._timeouts(rec)) as response:
                self._check_status(response, trial)
                ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype != "text/event-stream":
                    raise AgentProtocolError(f"the agent answered with content-type {ctype or 'none'!r}, not text/event-stream")
                return self._consume(response, spec, rec, trial, session)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            trial.sent = False  # nothing was started on the agent's side
            raise AgentConnectionError(f"cannot connect to the agent: {type(e).__name__}") from None
        except httpx.TimeoutException as e:
            if rec.remaining_s() is not None:  # the only reason for a timeout here is the trial deadline
                raise TrialFailure("timeout", self._scrub(
                    f"no event from the agent before the trial deadline ({type(e).__name__} after "
                    f"{self._clock() - trial.started_at:.1f}s)", trial)) from None
            raise AgentConnectionError(f"timed out waiting for the agent: {type(e).__name__}") from None
        except httpx.HTTPError as e:
            raise AgentConnectionError(f"connection to the agent failed: {type(e).__name__}") from None

    def _check_status(self, response: httpx.Response, trial: _Trial) -> None:
        status = response.status_code
        if status != 200:
            trial.ended = True  # an error status means no trial is running over there
        if status in (401, 403):
            raise TrialFailure("setup_error", f"the agent rejected the credentials (HTTP {status}); check {TOKEN_ENV_VAR}")
        if 300 <= status < 400:
            raise AgentHTTPError(f"the agent answered with a redirect (HTTP {status}); redirects are never followed")
        if status >= 400:
            snippet = ""
            if status < 500:
                try:
                    snippet = ": " + self._scrub(" ".join(response.read().decode("utf-8", "replace").split())[:200], trial)
                except httpx.HTTPError:
                    pass
            raise AgentHTTPError(f"the agent answered HTTP {status}{snippet}")
        if status != 200:
            raise AgentProtocolError(f"the agent answered HTTP {status}; expected 200 with an event stream")

    # -- the event stream ------------------------------------------------------------
    def _consume(
        self, response: httpx.Response, spec: TrialSpec, rec: TrialRecorder, trial: _Trial, session: Optional[ToolSession]
    ) -> AgentOutput:
        parser = _SSEParser()
        received = 0

        def handle(events: Iterator[Tuple[str, str]]) -> Optional[AgentOutput]:
            for name, data in events:
                self._check_alive(rec, trial)
                if session is not None:
                    self._sync_tool_steps(session, rec, trial)
                out = self._event(name, data, spec, rec, trial)
                if out is not None:
                    return out
            return None

        for chunk in response.iter_bytes():
            received += len(chunk)
            if received > MAX_STREAM_BYTES:
                raise AgentProtocolError("the event stream is larger than 16 MiB")
            self._check_alive(rec, trial)
            out = handle(parser.feed(chunk))
            if out is not None:
                return out
        out = handle(parser.finish())
        if out is not None:
            return out
        raise AgentProtocolError(
            "the event stream ended without a terminal event ('final' or 'error') after "
            f"{self._clock() - trial.started_at:.1f}s"
        )

    def _check_alive(self, rec: TrialRecorder, trial: _Trial) -> None:
        if rec.frozen:
            raise TrialFailure("timeout", "the trial was abandoned")
        if rec.expired():
            raise TrialFailure("timeout", f"the trial deadline passed after {self._clock() - trial.started_at:.1f}s")

    def _event(self, name: str, data_text: str, spec: TrialSpec, rec: TrialRecorder, trial: _Trial) -> Optional[AgentOutput]:
        if name not in ("state", "step", "usage", "final", "error"):
            return None  # unknown events are ignored: the contract may grow
        try:
            data = json.loads(data_text)
        except ValueError:
            raise AgentProtocolError(f"the data of a {name!r} event is not valid JSON") from None
        if not isinstance(data, dict):
            raise AgentProtocolError(f"the data of a {name!r} event must be a JSON object")
        if name == "state":
            state = data.get("state")
            if state in _TERMINAL_STATES:
                raise AgentProtocolError(f"a 'state' event carries only non-terminal states, got {state!r}; "
                                         "use 'final' or 'error' to end a trial")
            return None
        if name == "step":
            self._agent_step(data, rec, trial)
            return None
        if name == "usage":
            self._usage(data, spec, rec, trial)
            return None
        if name == "error":
            trial.ended = True
            state = data.get("state")
            message = self._scrub(" ".join(str(data.get("message") or "").split())[:500], trial)
            if state == "REJECTED":
                raise TrialFailure("refused", message or "the agent rejected the trial")
            label = state if state in ("FAILED", "CANCELED") else "FAILED"
            raise AgentFailedError(f"the agent reported {label}" + (f": {message}" if message else ""))
        return self._final(data, rec, trial)  # name == "final"

    def _agent_step(self, data: Mapping[str, Any], rec: TrialRecorder, trial: _Trial) -> None:
        if trial.agent_steps >= MAX_AGENT_STEPS:
            trial.dropped_steps += 1
            return
        trial.agent_steps += 1
        stype = data.get("type") if isinstance(data.get("type"), str) else None
        tool = data.get("tool") if isinstance(data.get("tool"), str) else None
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        content = data.get("content") if isinstance(data.get("content"), str) and data.get("content") else None
        if self.provide_tools:
            # Ground truth is the benchmark's tool log. What the agent says about itself is kept as a message only;
            # its retrieved_doc_ids are deliberately dropped so they can never count as retrieval.
            text = content or " ".join(filter(None, [stype or "step", tool, json.dumps(args, default=str)[:300] if args else None]))
            rec.step(type="message", content=self._scrub("agent: " + text, trial)[:MAX_STEP_TEXT])
            return
        ids = data.get("retrieved_doc_ids")
        rec.step(
            type=stype if stype in _STEP_TYPES else "message",
            tool=tool,
            args=json.loads(self._scrub(json.dumps(args, default=str), trial)) if args else {},
            retrieved_doc_ids=[i for i in ids if isinstance(i, str)][:MAX_STEP_IDS] if isinstance(ids, list) else [],
            content=self._scrub(content, trial)[:MAX_STEP_TEXT] if content else None,
        )

    def _usage(self, data: Mapping[str, Any], spec: TrialSpec, rec: TrialRecorder, trial: _Trial) -> None:
        u = Usage(
            input_tokens=_opt_count(data.get("input_tokens")), output_tokens=_opt_count(data.get("output_tokens")),
            cached_input_tokens=_opt_count(data.get("cached_input_tokens")),
            reasoning_tokens=_opt_count(data.get("reasoning_tokens")), model_calls=_opt_count(data.get("model_calls")),
        )
        trial.usage_seen = True
        rec.add_usage(u, "agent_reported")  # an increment: the totals are the sum of all usage events
        if u.model_calls:
            rec.model_turns += u.model_calls
        cap = spec.limits.max_total_tokens
        total = rec.usage.total_tokens
        if cap is not None and total is not None and total > cap:
            raise TrialFailure("budget_exceeded", f"the agent reported {total} tokens, over the limit of {cap}")

    def _final(self, data: Mapping[str, Any], rec: TrialRecorder, trial: _Trial) -> AgentOutput:
        trial.ended = True
        if data.get("state") != "COMPLETED":
            raise AgentProtocolError(f"a 'final' event must have state 'COMPLETED', got {data.get('state')!r}")
        artifacts = data.get("artifacts")
        if not isinstance(artifacts, list):
            raise AgentProtocolError("the 'final' event has no artifacts list")
        answer: Optional[str] = None
        refs: List[Any] = []
        for art in artifacts:
            if not isinstance(art, dict) or not isinstance(art.get("parts"), list):
                raise AgentProtocolError("every artifact must be an object with a 'parts' list")
            parts = [p for p in art["parts"] if isinstance(p, dict)]
            if art.get("name") == "answer":
                if answer is not None:
                    raise AgentProtocolError("the 'final' event has more than one 'answer' artifact")
                answer = "\n".join(p["text"] for p in parts if p.get("type") == "text" and isinstance(p.get("text"), str))
            elif art.get("name") == "citations":
                for p in parts:
                    payload = p.get("data")
                    if p.get("type") == "data" and isinstance(payload, dict):
                        if isinstance(payload.get("refs"), list):
                            refs.extend(payload["refs"][:MAX_REFS])
                        else:
                            rec.note("citations artifact has no 'refs' list; no citations taken")
        if answer is None:
            raise AgentProtocolError("the 'final' event has no 'answer' artifact")
        if not answer.strip():
            raise AgentProtocolError("the 'answer' artifact is empty")
        agent = data.get("agent")
        if isinstance(agent, dict):
            info = {k: _opt_str(agent.get(k), 100) for k in ("name", "version", "model")}
            card = self._card
            differs = bool(card) and ((info["name"] and info["name"] != card.name)
                                      or (info["version"] and info["version"] != card.version))
            rec.note(self._scrub("agent reported its identity as " + json.dumps(
                {k: v for k, v in info.items() if v}) + (" (differs from its card)" if differs else ""), trial))
        refs = [self._scrub(r, trial) if isinstance(r, str) else r for r in refs]
        return AgentOutput(final_answer=self._scrub(answer, trial), cited_refs=refs)

    # -- tool log -> transcript ------------------------------------------------------
    @staticmethod
    def _sync_tool_steps(session: ToolSession, rec: TrialRecorder, trial: _Trial) -> None:
        """Copy tool calls the benchmark logged since the last sync into the recorder as ``tool_call`` steps (tool, args,
        retrieved ids and duration exactly as the session logged them). Called while the stream is read and once more
        when it ends, even if it failed, so the transcript never misses a call the agent made."""
        try:
            events: List[ToolEvent] = session.events()
        except Exception:  # noqa: BLE001 - the harness notes an unreadable log itself
            return
        for ev in events:
            if ev.seq > trial.last_seq:
                rec.step(type="tool_call", tool=ev.tool, args=ev.args, retrieved_doc_ids=ev.retrieved_doc_ids,
                         duration_ms=ev.duration_ms, result_text=ev.result_text)
                trial.last_seq = ev.seq

    # -- cancel and scrub ------------------------------------------------------------
    def _cancel(self, trial: _Trial) -> None:
        """Best effort ``DELETE /v1/trials/{id}``; never raises, never waits long."""
        if trial.cancelled:
            return
        trial.cancelled = True
        try:
            self._client.delete(f"{self._base_url}/v1/trials/{quote(trial.wire_id, safe='')}",
                                headers=self._headers(), timeout=min(self._timeout_s, CANCEL_TIMEOUT_S))
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _scrub(text: str, trial: _Trial) -> str:
        """Remove the agent token and this trial's tool token from text that came from the agent (it could echo them)."""
        for secret in trial.secrets:
            if secret and len(secret) >= _MIN_SCRUB_CHARS:
                text = text.replace(secret, "[redacted]")
        return text


def build_http_agent_adapter(
    url: str,
    env: Mapping[str, str],
    *,
    provide_tools: bool = True,
    allow_external_corpus_access: bool = False,
    tool_server_host: str = "127.0.0.1",
    transport: Optional[httpx.BaseTransport] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> HttpAgentAdapter:
    """Build the adapter for ``url``. The agent token comes ONLY from ``env["HTTP_AGENT_TOKEN"]`` (the mapping the caller
    read from the agent env file): never ``os.environ``, never a file. No token = no Authorization header. Errors name
    the variable, never its value."""
    raw = env.get(TOKEN_ENV_VAR)
    token = raw.strip() if isinstance(raw, str) and raw.strip() else None
    if token is not None and not _TOKEN_RE.match(token):
        raise ValueError(f"{TOKEN_ENV_VAR} must be a string of visible ASCII characters without spaces")
    return HttpAgentAdapter(
        url, token=token, provide_tools=provide_tools, tool_server_host=tool_server_host,
        allow_external_corpus_access=allow_external_corpus_access, transport=transport, timeout_s=timeout_s,
    )
