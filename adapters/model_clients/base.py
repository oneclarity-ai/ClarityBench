"""Provider-neutral model client types plus the HTTP plumbing shared by the thin clients.

A ``ModelClient`` turns neutral messages + the benchmark's tool specs into one model call and back into a
``ModelTurn``. Neutral message dicts (what ``ToolLoopAgent`` keeps as its conversation):

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id": str, "name": str, "args": dict}, ...]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str, "is_error": bool}

An assistant message may also carry ``"provider_content"`` (copied from ``ModelTurn.provider_content``); a client
that produced it may replay it verbatim, every other client ignores it.

Secrets: a client is built with its API key as an argument and keeps it only to put it in one request header.
``ModelClientError`` messages never contain the key, request headers or request body; they carry the HTTP status
and at most ``ERROR_BODY_CHARS`` characters of the (key-redacted) error body.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

import httpx

from adapters.contract import ToolSpec, Usage

__all__ = [
    "SamplingParams", "ToolCall", "ModelTurn", "ModelClient", "ModelClientError", "ModelDeadlineExceeded",
    "ERROR_BODY_CHARS", "PROTECTED_BODY_KEYS", "post_with_retries", "make_http_client", "parse_retry_after",
    "redact", "sha256_bytes", "check_base_url", "merge_extra", "load_json_body", "optional_int",
]

ERROR_BODY_CHARS = 300
BASE_DELAY_S = 1.0  # first backoff; doubles per retry
MAX_DELAY_S = 30.0  # cap of the exponential backoff
MAX_RETRY_AFTER_S = 120.0  # never sleep longer than this because a server asked us to

# Body keys a caller may not override through ``SamplingParams.extra``: what the model sees is only the system
# prompt, the messages and the tool specs the harness built.
PROTECTED_BODY_KEYS = frozenset({"model", "messages", "system", "tools", "tool_choice"})


# --------------------------------------------------------------------------- #
# Neutral types
# --------------------------------------------------------------------------- #
@dataclass
class SamplingParams:
    """Decoding settings. ``extra`` is the escape hatch for provider-specific top-level body fields (for example
    ``{"top_p": 0.9}``); it can never replace the model, system prompt, messages or tools."""

    temperature: Optional[float] = None
    max_output_tokens: int = 4096
    reasoning_effort: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    id: str
    name: str
    args: Dict[str, Any]
    # Set by a client when the model's arguments could not be read as a JSON object (``args`` is then ``{}``).
    # The loop answers such a call with a "not valid JSON" tool error instead of running the tool. The raw
    # (garbled) text is never kept.
    args_error: Optional[str] = None


@dataclass
class ModelTurn:
    text: str
    tool_calls: List[ToolCall]
    usage: Usage
    stop_reason: str
    raw_sha256: str  # sha256 of the response body bytes, so a logged turn can be matched to what came back
    # Opaque provider-specific assistant content to send back unchanged on the next request (the Anthropic
    # client uses it to preserve thinking blocks across a tool loop). None for providers that need nothing.
    provider_content: Optional[List[Dict[str, Any]]] = None


@runtime_checkable
class ModelClient(Protocol):
    provider: str
    model: str

    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: List[ToolSpec],
        params: SamplingParams,
        system: Optional[str] = None,
        *,
        deadline_s: Optional[float] = None,
    ) -> ModelTurn:
        """One model call. ``deadline_s`` (seconds from now) bounds the whole call including retries and waits;
        a client that cannot honour it may omit the keyword (``ToolLoopAgent`` only passes it to clients whose
        ``complete`` accepts it)."""
        ...


class ModelClientError(Exception):
    """A model call failed for good (non-retryable status, or retries exhausted). Never contains a secret."""

    def __init__(self, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class ModelDeadlineExceeded(ModelClientError):
    """The ``deadline_s`` of a call ran out (before a request could be sent, or while retrying/backing off)."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def redact(text: str, secrets: Sequence[str]) -> str:
    """Remove every secret value from ``text`` (error bodies sometimes echo a key back)."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def check_base_url(base_url: str) -> str:
    """Validate an http(s) base URL and strip a trailing slash. Raises ValueError (the URL is not a secret)."""
    try:
        parsed = httpx.URL(base_url) if base_url else None
    except httpx.InvalidURL:
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.host:
        raise ValueError("base_url must be an http(s) URL with a host")
    return base_url.rstrip("/")


def merge_extra(body: Dict[str, Any], extra: Mapping[str, Any]) -> None:
    """Merge ``SamplingParams.extra`` into a request body, refusing protected keys."""
    clash = sorted(PROTECTED_BODY_KEYS.intersection(extra))
    if clash:
        raise ValueError(f"SamplingParams.extra may not set {', '.join(clash)}")
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(body.get(key), dict):
            body[key] = {**body[key], **value}
        else:
            body[key] = value


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or an HTTP date); None if absent/garbage."""
    if value is None:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if seconds != seconds:  # NaN
        return None
    return max(0.0, seconds)


def make_http_client(transport: Optional[httpx.BaseTransport], timeout_s: float) -> httpx.Client:
    """One httpx client per model client. Redirects are never followed (a redirect must not carry the key to
    another host) and the process environment / ``.netrc`` are not consulted (``trust_env=False``), so a run is
    hermetic: proxy settings, if needed, go in through ``transport=httpx.HTTPTransport(proxy=...)``. In tests,
    pass a ``httpx.MockTransport``."""
    return httpx.Client(transport=transport, timeout=timeout_s, follow_redirects=False, trust_env=False)


# Transport failures worth another attempt. Anything else raised by httpx (bad URL, unsupported protocol,
# undecodable body) is a configuration problem and fails immediately.
_RETRYABLE_TRANSPORT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def _retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def post_with_retries(
    http: httpx.Client,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    query_params: Optional[Mapping[str, str]],
    provider: str,
    secrets: Sequence[str],
    max_retries: int,
    sleep: Callable[[float], None],
    deadline_s: Optional[float] = None,
    timeout_s: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
) -> bytes:
    """POST ``body`` as JSON and return the response body bytes of the first 2xx answer.

    Retries (up to ``max_retries`` extra attempts) on 429, 5xx and transport timeouts/connect errors, with
    exponential backoff (1s, 2s, 4s ... capped) or the server's ``Retry-After`` when given. Any other 4xx
    raises ``ModelClientError`` at once. ``sleep`` and ``clock`` are injected so tests never wait.

    ``deadline_s`` is a budget for the WHOLE call: each request's timeout is capped to what is left, a wait
    (backoff or Retry-After) that would not leave time for another attempt ends the call immediately with
    ``ModelDeadlineExceeded`` instead of sleeping, and time spent in a timed-out request counts. ``timeout_s`` is
    the client's own per-request timeout (the cap never raises it). httpx applies a timeout per phase (connect,
    read, ...), so a server that trickles bytes can still take longer than one request cap; a response that
    arrives in one piece, as these non-streaming calls do, cannot.
    """
    attempts = max(0, int(max_retries)) + 1
    last = "no attempt was made"
    last_status: Optional[int] = None
    start = clock()

    def remaining() -> Optional[float]:
        return None if deadline_s is None else deadline_s - (clock() - start)

    def out_of_time() -> ModelDeadlineExceeded:
        detail = "" if last_status is None and last.startswith("no attempt") else f" (last error: {last})"
        return ModelDeadlineExceeded(f"{provider} request failed: deadline exceeded{detail}", status_code=last_status)

    for attempt in range(attempts):
        retry_after: Optional[float] = None
        left = remaining()
        if left is not None and left <= 0:
            raise out_of_time()
        send_kwargs: Dict[str, Any] = {}
        if left is not None:
            send_kwargs["timeout"] = min(timeout_s, left) if timeout_s is not None else left
        try:
            response = http.post(url, headers=dict(headers), json=body, params=dict(query_params or {}) or None,
                                 **send_kwargs)
        except _RETRYABLE_TRANSPORT as e:
            last = f"transport error {type(e).__name__}: {redact(str(e), secrets)[:200]}"
            last_status = None
        except httpx.HTTPError as e:
            raise ModelClientError(
                f"{provider} request failed: {type(e).__name__}: {redact(str(e), secrets)[:200]}"
            ) from None
        else:
            status = response.status_code
            if 200 <= status < 300:
                return response.content
            snippet = redact(response.content.decode("utf-8", "replace"), secrets)[:ERROR_BODY_CHARS]
            if not _retryable_status(status):
                raise ModelClientError(f"{provider} request failed: HTTP {status}: {snippet}", status_code=status)
            last = f"HTTP {status}: {snippet}"
            last_status = status
            retry_after = parse_retry_after(response.headers.get("retry-after"))
        if attempt + 1 >= attempts:
            break
        if retry_after is not None:
            delay = min(retry_after, MAX_RETRY_AFTER_S) if deadline_s is None else retry_after
        else:
            delay = min(BASE_DELAY_S * (2 ** attempt), MAX_DELAY_S)
        left = remaining()
        if left is not None and delay >= left:
            raise out_of_time()  # no time to wait and then send again: stop now instead of sleeping
        sleep(delay)
    raise ModelClientError(
        f"{provider} request failed after {attempts} attempt{'s' if attempts != 1 else ''}: {last}",
        status_code=last_status,
    )


def load_json_body(content: bytes, provider: str) -> Dict[str, Any]:
    """Parse a 2xx response body; a body that is not a JSON object is a hard error."""
    try:
        data = json.loads(content)
    except ValueError:
        raise ModelClientError(f"{provider} returned a response that is not valid JSON") from None
    if not isinstance(data, dict):
        raise ModelClientError(f"{provider} returned an unexpected response shape")
    return data


def optional_int(value: Any) -> Optional[int]:
    """A usage counter if the provider sent a real integer, else None (never a silent 0)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value

