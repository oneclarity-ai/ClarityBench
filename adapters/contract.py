"""Adapter contract v2: the interface between the harness and any system under test.

Design in one paragraph (see adapters/adapter_architecture.md): the *benchmark* owns the corpus and its search/read
tools. Every system reaches the corpus through those tools, so the tool log kept by the benchmark is the
authoritative record of what was retrieved. Three kinds of systems plug in:

  * raw LLMs      -> ``ToolLoopAgent`` (adapters/tool_loop.py) runs the tool loop through a ``ModelClient``;
  * agent products -> an adapter that drives the product (HTTP/CLI), like the legacy Crew adapter;
  * other orgs    -> a submission bundle graded by us (later).

This module is the shared vocabulary only: dataclasses, protocols and a small recorder. It has no I/O, no
network and no knowledge of any specific agent. v1 (``adapters/base.py``, ``run(question, corpus_ref)``) keeps
working through ``adapters/legacy.py``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, runtime_checkable

from schemas import Status, Step, UsageSource

__all__ = [
    "Status", "Limits", "ToolSpec", "ToolResult", "ToolEvent", "ToolSession", "CorpusTools", "Usage",
    "TrialSpec", "AgentOutput", "SystemCard", "RunContext", "TrialFailure", "TrialRecorder",
    "AgentAdapterV2",
]


# --------------------------------------------------------------------------- #
# Limits and failures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Limits:
    """Per-trial limits the harness enforces. ``None`` = no limit."""

    timeout_s: Optional[float] = 300.0
    max_turns: Optional[int] = None
    max_total_tokens: Optional[int] = None
    # The shared tool-call cap (corpus_tools/budget.py). Enforced by the benchmark's tool session; at the cap a call is refused with a
    # message telling the system to answer, the trial is not failed. Advisory for a system that reads the corpus through its own tools.
    max_tool_calls: Optional[int] = None


class TrialFailure(Exception):
    """Raise from ``run`` to end a trial with a specific non-ok status (partial transcript is kept)."""

    def __init__(self, status: Status, message: str = ""):
        super().__init__(message or status)
        self.status: Status = status
        self.message = message or status


# --------------------------------------------------------------------------- #
# Corpus tools (implemented in corpus_tools/; the harness-side retrieval record)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ToolSpec:
    """Provider-neutral tool definition. ``parameters`` is a JSON Schema object."""

    name: str
    description: str
    parameters: Dict[str, Any]


@dataclass
class ToolResult:
    text: str  # what the agent sees
    retrieved_doc_ids: List[str] = field(default_factory=list)  # corpus docs this result exposed
    is_error: bool = False


@dataclass(frozen=True)
class ToolEvent:
    """One logged tool call. The list of these per trial is the ground-truth retrieval record."""

    seq: int
    trial_id: str
    tool: str
    args: Dict[str, Any]
    retrieved_doc_ids: List[str]
    ok: bool
    error: Optional[str]
    duration_ms: float
    result_sha256: str  # hash of the text returned, so a log can be checked against ``result_text``
    result_text: Optional[str] = None  # the full text returned (what the agent actually read)


@runtime_checkable
class ToolSession(Protocol):
    """Tool access for exactly one trial. Closing it makes further calls fail."""

    token: str  # per-trial capability token (used by the HTTP tool server later)

    def call(self, name: str, args: Dict[str, Any]) -> ToolResult: ...

    def events(self) -> List[ToolEvent]: ...

    def close(self) -> None: ...


@runtime_checkable
class CorpusTools(Protocol):
    """The benchmark-owned search/read tools over one frozen corpus."""

    corpus_sha256: str
    spec_sha256: str  # hash of ``specs()`` so results can record exactly which tool definitions were used

    def specs(self) -> List[ToolSpec]: ...

    def open_session(self, trial_id: str) -> ToolSession: ...


# --------------------------------------------------------------------------- #
# Trial input / output
# --------------------------------------------------------------------------- #
@dataclass
class Usage:
    """Token usage for one or more model calls. ``None`` = not reported (never silently 0)."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None  # part of input_tokens: the prompt tokens read from the provider's prompt cache
    reasoning_tokens: Optional[int] = None
    model_calls: Optional[int] = None
    cache_write_tokens: Optional[int] = None  # part of input_tokens: prompt tokens written to the cache (billed above the input price)

    @property
    def total_tokens(self) -> Optional[int]:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)


@dataclass(frozen=True)
class TrialSpec:
    """Everything an agent may know about a trial. Deliberately NOT a ``Task``: no gold ids, category,
    scope, ground truth or abstention flag ever reach the system under test."""

    trial_id: str
    question: str
    corpus_sha256: str
    limits: Limits = field(default_factory=Limits)
    # A short, neutral format instruction derived from the task's answer_type (e.g. "Answer with a whole
    # number."). Adapters may append it to the question; the legacy Crew shim ignores it on purpose so
    # Crew's inputs stay identical to run 1.
    answer_format_hint: Optional[str] = None
    seed: Optional[int] = None
    tools: Optional[ToolSession] = None  # None = the agent uses its own tools / its own copy of the corpus


@dataclass
class AgentOutput:
    final_answer: str
    cited_refs: List[str] = field(default_factory=list)  # RAW refs as the agent gave them; the harness resolves them


@dataclass
class SystemCard:
    """What was actually evaluated. Printed in every report so results are comparable fairly."""

    name: str
    version: str
    kind: Literal["model", "agent_product", "external"]
    provider: Optional[str] = None
    model_id: Optional[str] = None
    # "bench-standard" = the benchmark's search/read tools; anything else names the agent's own tools
    # (Crew today: "atlas-record-v02", i.e. an agent product with native tools over the corpus).
    tool_profile: str = "bench-standard"
    tools: List[str] = field(default_factory=list)
    tool_spec_sha256: Optional[str] = None
    system_prompt_sha256: Optional[str] = None
    has_own_memory: bool = False
    network: Literal["none", "tools_only", "open"] = "none"
    params: Dict[str, Any] = field(default_factory=dict)  # temperature, reasoning effort, max tokens ...
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class RunContext:
    """Handed to ``prepare`` once per run."""

    corpus_path: str
    corpus_sha256: str
    tools: Optional[CorpusTools] = None


# --------------------------------------------------------------------------- #
# Recorder
# --------------------------------------------------------------------------- #
class TrialRecorder:
    """Collects a trial's steps, usage and notes *as they happen*, so a crash or timeout keeps the partial
    transcript. One recorder per trial; the harness reads it after ``run`` returns or fails."""

    def __init__(
        self,
        trial_id: str,
        deadline: Optional[float] = None,  # absolute time on ``clock``
        clock: Callable[[], float] = time.monotonic,
    ):
        self.trial_id = trial_id
        self.deadline = deadline
        self._clock = clock
        self.steps: List[Step] = []
        self.notes: List[str] = []
        self._usage = Usage()
        self.usage_source: Optional[UsageSource] = None
        self.incomplete_usage = False  # True once any model call reported no usage at all: totals are then partial
        self.model_turns = 0  # increment once per model call; becomes Metrics.n_turns unless overridden
        # The worker thread of a timed-out trial cannot be killed, so after the harness has taken its snapshot it
        # calls ``freeze()``: every later write from the abandoned thread is ignored (never recorded, never billed).
        self._lock = threading.RLock()
        self._frozen = False
        # Legacy / black-box adapters that only report totals put them here; recognised keys are
        # "n_turns", "n_toolcalls", "tokens" (total; counts as usage_source "agent_reported") and "latency_ms".
        self.metrics_override: Dict[str, Any] = {}

    # -- steps ---------------------------------------------------------------
    def step(
        self,
        type: str = "tool_call",
        tool: Optional[str] = None,
        args: Optional[Dict[str, Any]] = None,
        retrieved_doc_ids: Optional[List[str]] = None,
        content: Optional[str] = None,
        duration_ms: Optional[float] = None,
        force: bool = False,
        result_text: Optional[str] = None,
    ) -> Step:
        """Append a step. Ignored (a detached Step is returned) once the recorder is frozen, unless ``force``
        (which only the harness uses for its own notes)."""
        with self._lock:
            s = Step(
                step=len(self.steps) + 1,
                type=type,
                tool=tool,
                args=dict(args or {}),
                retrieved_doc_ids=list(retrieved_doc_ids or []),
                content=content,
                duration_ms=duration_ms,
                result_text=result_text,
            )
            if self._frozen and not force:
                return s
            self.steps.append(s)
            return s

    def note(self, message: str, force: bool = False) -> None:
        with self._lock:
            if self._frozen and not force:
                return
            self.notes.append(message)
            self.step(type="message", content=message, force=True)

    def snapshot_steps(self) -> List[Step]:
        """A consistent copy of the steps, safe to take while a worker thread may still be appending."""
        with self._lock:
            return list(self.steps)

    def freeze(self) -> None:
        """Ignore all further writes from the agent side (see ``__init__``). Idempotent."""
        with self._lock:
            self._frozen = True

    @property
    def frozen(self) -> bool:
        return self._frozen

    # -- usage ---------------------------------------------------------------
    def add_usage(self, u: Usage, source: UsageSource = "provider") -> None:
        """Accumulate usage. A field stays None only while every contribution for it was None. A call that
        reports nothing at all marks the totals incomplete (``incomplete_usage``)."""
        with self._lock:
            if self._frozen:
                return
            fields = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "model_calls", "cache_write_tokens")
            if all(getattr(u, name) is None for name in fields) or (
                u.input_tokens is None and u.output_tokens is None
            ):
                self.incomplete_usage = True
            for name in fields:
                add = getattr(u, name)
                if add is not None:
                    setattr(self._usage, name, (getattr(self._usage, name) or 0) + add)
            # keep the weakest source seen, so one estimated call makes the whole total "estimated"
            order = ["provider", "agent_reported", "estimated", "unreported"]
            if self.usage_source is None or order.index(source) > order.index(self.usage_source):
                self.usage_source = source

    @property
    def usage(self) -> Usage:
        return self._usage

    # -- deadline ------------------------------------------------------------
    def expired(self) -> bool:
        return self.deadline is not None and self._clock() >= self.deadline

    def remaining_s(self) -> Optional[float]:
        """Seconds left until the deadline (0.0 once passed); None when the trial has no deadline."""
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - self._clock())


# --------------------------------------------------------------------------- #
# The adapter protocol
# --------------------------------------------------------------------------- #
@runtime_checkable
class AgentAdapterV2(Protocol):
    def card(self) -> SystemCard: ...

    def prepare(self, ctx: RunContext) -> None:
        """Preflight once per run. Raise ``TrialFailure("setup_error", ...)`` if the system cannot run; that
        is a setup error, not a failed trial."""
        ...

    def run(self, spec: TrialSpec, rec: TrialRecorder) -> AgentOutput:
        """Run one trial. Stream steps/usage into ``rec`` as they happen. Raise ``TrialFailure`` for an
        expected non-ok end (timeout, refusal, budget); any other exception is recorded as ``crashed``."""
        ...

    def close(self) -> None: ...

    # Optional hook (not part of the Protocol check): map an agent-specific alias such as Crew's bare
    # "T838" to candidate corpus doc ids.  def resolve_alias(self, ref: str, retrieved: set[str]) -> list[str]
