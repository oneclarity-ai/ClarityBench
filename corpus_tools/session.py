"""One tool session per trial: runs tool calls and keeps the authoritative log of them.

The log (``events()``) is what the harness reads as the retrieval record, so it is written by this module and never
by the agent. A session is independent of every other session (own token, own event list); closing it makes further
calls fail loudly instead of silently returning data nobody records.
"""

from __future__ import annotations

import copy
import hashlib
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

from adapters.contract import ToolEvent, ToolResult
from corpus_tools.budget import last_call_notice, normalize_cap, refusal_text

__all__ = ["ToolSessionClosed", "CorpusToolSession", "text_sha256"]

Dispatch = Callable[[str, Any], ToolResult]


class ToolSessionClosed(RuntimeError):
    """Raised by ``call`` on a session that has been closed."""


def text_sha256(text: str) -> str:
    """sha256 of the UTF-8 bytes of ``text`` (lone surrogates are kept rather than crashing the log)."""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


class CorpusToolSession:
    """Implements ``contract.ToolSession``. Calls within one session are serialised, so ``seq`` is the execution order."""

    def __init__(
        self,
        trial_id: str,
        dispatch: Dispatch,
        *,
        clock: Callable[[], float] = time.perf_counter,  # monotonic; injectable for tests
        token: Optional[str] = None,
        max_calls: Optional[int] = None,
    ) -> None:
        """``max_calls``: the shared tool-call cap (see corpus_tools/budget.py). The call that uses the last allowed one carries a
        notice; every later call is refused with a message and logged (``ok`` False) but never run. None = no cap."""
        self.trial_id = trial_id
        self.token = token or secrets.token_hex(16)
        self._dispatch = dispatch
        self._clock = clock
        self._events: List[ToolEvent] = []
        self._closed = False
        self._lock = threading.Lock()
        self.max_calls = normalize_cap(max_calls)
        self._served = 0  # calls that were run (a refused call is logged but not counted here)
        self._refused = 0

    def __repr__(self) -> str:  # the token is a capability: keep it out of reprs and logs
        return f"CorpusToolSession(trial_id={self.trial_id!r}, calls={len(self._events)}, closed={self._closed})"

    def __enter__(self) -> "CorpusToolSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def exhausted(self) -> bool:
        """True once every allowed call has been used (the next one will be refused)."""
        return self.max_calls is not None and self._served >= self.max_calls

    @property
    def budget_reached(self) -> bool:
        """True once a call was refused for being over the cap: the system was told to answer and tried to go on."""
        return self._refused > 0

    @property
    def calls_used(self) -> int:
        return self._served

    def call(self, name: str, args: Dict[str, Any]) -> ToolResult:
        """Run one tool call and log it. Tool-level problems come back as ``ToolResult(is_error=True)``; only a closed
        session raises (``ToolSessionClosed``)."""
        with self._lock:
            if self._closed:
                raise ToolSessionClosed(f"tool session for trial {self.trial_id!r} is closed")
            logged_args = _copy_args(args)
            t0 = self._clock()
            if self.max_calls is not None and self._served >= self.max_calls:
                self._refused += 1
                result = ToolResult(refusal_text(self.max_calls), [], True)
            else:
                try:
                    result = self._dispatch(name, args)
                except Exception as e:  # a dispatcher should not raise, but a trial must never die inside the log
                    result = ToolResult(f"Tool {name!r} failed with an internal error ({type(e).__name__}).", [], True)
                self._served += 1
                if self.max_calls is not None and self._served == self.max_calls:
                    result = ToolResult(result.text + last_call_notice(self.max_calls), list(result.retrieved_doc_ids), result.is_error)
            duration_ms = (self._clock() - t0) * 1000.0
            self._events.append(
                ToolEvent(
                    seq=len(self._events) + 1,
                    trial_id=self.trial_id,
                    tool=name if isinstance(name, str) else repr(name),
                    args=logged_args,
                    retrieved_doc_ids=list(result.retrieved_doc_ids),
                    ok=not result.is_error,
                    error=result.text if result.is_error else None,
                    duration_ms=duration_ms,
                    result_sha256=text_sha256(result.text),
                    result_text=result.text,
                )
            )
            return result

    def events(self) -> List[ToolEvent]:
        """A copy of the log so far (callers cannot alter the record). Readable after ``close``."""
        with self._lock:
            return copy.deepcopy(self._events)

    def close(self) -> None:
        """Idempotent. Waits for a call in flight, then refuses all further calls."""
        with self._lock:
            self._closed = True


def _copy_args(args: Any) -> Dict[str, Any]:
    """The args as given, detached from the caller's object. Non-dict args (a caller bug) are logged as {}."""
    if not isinstance(args, Mapping):
        return {}
    try:
        return copy.deepcopy(dict(args))
    except Exception:
        return dict(args)
