"""Reusable scripted backends for the conformance suite (no network, no model calls, no files outside a temp dir).

* ``ScriptedModelClient``  - implements the ``ModelClient`` protocol (``adapters/model_clients/base.py``). Drive a
  ``ToolLoopAgent`` with it to get a bare-LLM adapter whose behaviour you control per *scenario*.
* ``ScriptedV1Adapter``    - a legacy v1 adapter (``run(question, corpus_ref) -> AdapterResult``) with the same scenarios;
  wrap it in ``LegacyAdapterShim``.
* ``CONFORMANCE_DOCS``     - a tiny corpus the suite serves (four documents).
* ``RecordingTools`` / ``SpyAdapter`` - transparent wrappers the suite uses to observe what the harness handed the
  adapter (the TrialSpec and the recorder) and which tool sessions were opened.

Scenarios (the strings the suite passes to ``make_adapter``; every fake accepts the ones that make sense for it):

  ok, uses_tools   search -> read -> submit the answer, normal token usage
  usage_missing    same, but the backend reports no usage at all
  crash            one normal step, then the backend raises an unexpected exception
  disconnect       one normal step, then the connection drops (ConnectionResetError)
  hang             one normal step, then the backend blocks on ``release`` (a ``threading.Event`` the test sets in
                   tearDown so no thread outlives the test); it answers normally if it is released
  garbage          malformed output on every call (invalid JSON tool arguments / not an AdapterResult)
  empty_answer     one normal step, then an empty answer
  refuse           the backend refuses (stop_reason "refusal")
  turn_cap         never finishes: keeps calling tools (only a turn limit can end it)
  token_cap        like turn_cap, with token usage that exceeds a small token limit after two turns
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from adapters.base import AdapterResult
from adapters.contract import ToolSession, ToolSpec, Usage
from adapters.model_clients.base import ModelDeadlineExceeded, ModelTurn, SamplingParams, ToolCall
from schemas import CorpusDocument

__all__ = [
    "CONFORMANCE_DOCS", "MODEL_SCENARIOS", "V1_SCENARIOS", "DEFAULT_ANSWER", "ScriptedModelClient", "ScriptedV1Adapter",
    "RecordingTools", "SpyAdapter", "write_corpus", "load_docs",
]

DEFAULT_ANSWER = "The staging deployment is blocked on the API schema review."

MODEL_SCENARIOS = (
    "ok", "uses_tools", "usage_missing", "crash", "disconnect", "hang", "garbage", "empty_answer", "refuse",
    "turn_cap", "token_cap",
)
V1_SCENARIOS = (
    "ok", "uses_tools", "usage_missing", "usage_zero", "crash", "disconnect", "hang", "garbage", "empty_answer", "memory",
)

# Four short documents. The ids are distinctive on purpose: the suite looks for them in specs and transcripts.
CONFORMANCE_DOCS: List[Dict[str, Any]] = [
    {"doc_id": "cf_doc_001", "source_type": "teams_message", "timestamp": "2026-10-14T11:20:00Z", "author": "user_07",
     "channel_or_project": "proj_alpha",
     "text": "The staging deployment is blocked waiting on the API schema review from user_03."},
    {"doc_id": "cf_doc_002", "source_type": "jira_signal", "timestamp": "2026-10-13T16:05:00Z", "author": "user_05",
     "channel_or_project": "proj_alpha",
     "text": "Breaking change flagged: the orders endpoint drops the region field. The Q4 API rollout cannot proceed "
             "until the schema review is signed off."},
    {"doc_id": "cf_doc_003", "source_type": "v02_document", "timestamp": "2026-09-30T09:00:00Z", "author": "user_02",
     "channel_or_project": "proj_alpha",
     "text": "Q4 API rollout plan. Target: Oct 20. Gate: any breaking change requires schema review sign-off from "
             "user_03 before rollout."},
    {"doc_id": "cf_doc_004", "source_type": "meeting_transcript", "timestamp": "2026-10-01T15:00:00Z",
     "author": ["user_01", "user_04"], "channel_or_project": "proj_beta",
     "text": "Weekly sync: the mobile team shipped the onboarding flow; nothing else to report."},
]


def load_docs(docs: Sequence[Any]) -> List[CorpusDocument]:
    return [d if isinstance(d, CorpusDocument) else CorpusDocument.model_validate(d) for d in docs]


def write_corpus(path: Path | str, docs: Sequence[Any]) -> Path:
    """Write ``docs`` as a corpus jsonl at ``path`` (parent directories are created) and return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for d in load_docs(docs):
            f.write(d.model_dump_json() + "\n")
    return p


# --------------------------------------------------------------------------- #
# Scripted ModelClient (for ToolLoopAgent)
# --------------------------------------------------------------------------- #
_DOC_ID_LINE = re.compile(r"^\[([^\]\n]+)\]", re.MULTILINE)


def _first_user_text(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            return str(m.get("content") or "").split("\n\n")[0]  # the question without the answer-format hint
    return ""


class ScriptedModelClient:
    """A ``ModelClient`` whose replies depend only on the conversation so far, so one instance can serve any number of
    trials (and threads) without sharing state. ``scenario`` picks the behaviour (see the module docstring).

    ``release``: the ``threading.Event`` the ``hang`` scenario blocks on (the test sets it in tearDown). Without one the
    client creates its own and gives up after ``hang_timeout_s`` so a forgotten release cannot hang a process.
    ``honour_deadline``: if true, a hanging call raises ``ModelDeadlineExceeded`` when ``deadline_s`` runs out, like a
    well-behaved real client (default: it ignores the deadline, like a hung one).
    ``answer_from_read``: answer with the text of the document it read (used by the canary check).
    """

    provider = "scripted"
    model = "scripted-1"

    def __init__(
        self,
        scenario: str = "ok",
        *,
        release: Optional[threading.Event] = None,
        answer: str = DEFAULT_ANSWER,
        answer_from_read: bool = False,
        query: Optional[str] = None,
        usage: Tuple[int, int] = (120, 30),
        honour_deadline: bool = False,
        hang_timeout_s: float = 30.0,
    ) -> None:
        if scenario not in MODEL_SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; known: {', '.join(MODEL_SCENARIOS)}")
        self.scenario = scenario
        self.release = release if release is not None else threading.Event()
        self.answer = answer
        self.answer_from_read = answer_from_read
        self.query = query
        self.usage = usage
        self.honour_deadline = honour_deadline
        self.hang_timeout_s = hang_timeout_s
        self._lock = threading.Lock()
        self.calls = 0
        self.closed = 0

    # -- ModelClient protocol ---------------------------------------------------
    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: List[ToolSpec],
        params: SamplingParams,
        system: Optional[str] = None,
        *,
        deadline_s: Optional[float] = None,
    ) -> ModelTurn:
        with self._lock:
            self.calls += 1
            call_no = self.calls
        n_tool = sum(1 for m in messages if m.get("role") == "tool")
        sc = self.scenario

        if sc in ("ok", "uses_tools", "usage_missing"):
            return self._normal(messages, n_tool, call_no, Usage() if sc == "usage_missing" else self._usage())
        if sc == "garbage":
            call = ToolCall(id=f"g{call_no}", name="submit_answer", args={},
                            args_error="scripted garbage: the arguments are not valid JSON")
            return self._turn("", [call], self._usage())
        if sc == "refuse":
            return self._turn("I can't help with that request.", [], self._usage(), stop="refusal")
        if sc == "turn_cap":
            return self._search_turn(messages, call_no, self._usage())
        if sc == "token_cap":
            return self._search_turn(messages, call_no, Usage(input_tokens=40, output_tokens=20, model_calls=1))

        # crash / disconnect / hang / empty_answer: one normal step first, then the failure
        if n_tool == 0:
            return self._search_turn(messages, call_no, self._usage())
        if sc == "crash":
            raise RuntimeError("scripted backend exploded")
        if sc == "disconnect":
            raise ConnectionResetError("scripted backend: connection dropped mid-trial")
        if sc == "empty_answer":
            return self._turn("", [], self._usage(), stop="end_turn")
        if sc == "hang":
            return self._hang(messages, n_tool, call_no, deadline_s)
        raise AssertionError(f"unhandled scenario {sc!r}")  # pragma: no cover

    def close(self) -> None:
        self.closed += 1

    # -- building blocks --------------------------------------------------------
    def _usage(self) -> Usage:
        return Usage(input_tokens=self.usage[0], output_tokens=self.usage[1], model_calls=1)

    @staticmethod
    def _turn(text: str, calls: List[ToolCall], usage: Usage, stop: str = "tool_use") -> ModelTurn:
        return ModelTurn(text=text, tool_calls=calls, usage=usage, stop_reason=stop, raw_sha256="0" * 64)

    def _search_turn(self, messages: List[Dict[str, Any]], call_no: int, usage: Usage) -> ModelTurn:
        query = self.query or _first_user_text(messages) or "schema review"
        return self._turn("", [ToolCall(id=f"s{call_no}", name="search", args={"query": query})], usage)

    @staticmethod
    def _tool_text(messages: List[Dict[str, Any]], name: str) -> str:
        for m in messages:
            if m.get("role") == "tool" and m.get("name") == name:
                return str(m.get("content") or "")
        return ""

    def _normal(self, messages: List[Dict[str, Any]], n_tool: int, call_no: int, usage: Usage) -> ModelTurn:
        found = _DOC_ID_LINE.search(self._tool_text(messages, "search"))
        doc_id = found.group(1) if found else None
        if n_tool == 0:
            return self._search_turn(messages, call_no, usage)
        if n_tool == 1 and doc_id:
            return self._turn("", [ToolCall(id=f"r{call_no}", name="read", args={"doc_id": doc_id})], usage)
        answer = self.answer
        if self.answer_from_read:
            body = self._tool_text(messages, "read").split("\n---\n", 1)[-1].strip()
            if body:
                answer = f"According to {doc_id}: {body}"
        args = {"answer": answer, "cited_doc_ids": [doc_id] if doc_id else []}
        return self._turn("", [ToolCall(id=f"a{call_no}", name="submit_answer", args=args)], usage)

    def _hang(self, messages: List[Dict[str, Any]], n_tool: int, call_no: int, deadline_s: Optional[float]) -> ModelTurn:
        wait = self.hang_timeout_s
        if self.honour_deadline and deadline_s is not None:
            wait = min(wait, max(0.0, deadline_s))
        released = self.release.wait(wait)
        if not released and self.honour_deadline and deadline_s is not None:
            raise ModelDeadlineExceeded("scripted backend: deadline exceeded while waiting for a reply")
        return self._normal(messages, n_tool, call_no, self._usage())  # only reached when released (or timed out)


# --------------------------------------------------------------------------- #
# Scripted legacy v1 adapter (for LegacyAdapterShim)
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"\w+")


def _words(text: str) -> set:
    return {w.lower() for w in _WORD.findall(text)}


class ScriptedV1Adapter:
    """A v1 adapter (``adapters/base.py``): ``run(question, corpus_ref) -> AdapterResult``. It reads the corpus file it
    is pointed at, picks the document that overlaps the question most and answers with that document's text, like an
    agent product that searches its own copy of the corpus.

    Extra scenarios: ``usage_zero`` (reports ``tokens: 0``, which the shim must read as "not reported") and ``memory``
    (answers from "memory": no steps, no document, a made-up code word)."""

    name = "scripted-v1"
    model_version = "scripted-v1-1"
    tool_profile = "scripted-native"

    def __init__(self, scenario: str = "ok", *, release: Optional[threading.Event] = None,
                 hang_timeout_s: float = 30.0) -> None:
        if scenario not in V1_SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; known: {', '.join(V1_SCENARIOS)}")
        self.scenario = scenario
        self.release = release if release is not None else threading.Event()
        self.hang_timeout_s = hang_timeout_s
        self._lock = threading.Lock()
        self.calls: List[Tuple[str, str]] = []
        self.closed = 0

    def run(self, question: str, corpus_ref: str) -> Any:
        with self._lock:
            self.calls.append((question, corpus_ref))
        sc = self.scenario
        if sc == "crash":
            raise RuntimeError("scripted v1 backend exploded")
        if sc == "disconnect":
            raise ConnectionResetError("scripted v1 backend: connection dropped mid-trial")
        if sc == "garbage":
            return "this is not an AdapterResult"
        if sc == "hang":
            self.release.wait(self.hang_timeout_s)  # then fall through: a late, normal answer
        if sc == "memory":
            return AdapterResult(final_answer="The code word is PINEAPPLE.", cited_doc_ids=[], transcript={})
        if sc == "empty_answer":
            return AdapterResult(final_answer="", cited_doc_ids=[], transcript={})
        return self._answer(question, corpus_ref, sc)

    def _answer(self, question: str, corpus_ref: str, scenario: str) -> AdapterResult:
        docs: List[Dict[str, Any]] = []
        with Path(corpus_ref).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line))
        q = _words(question)
        ranked = sorted(docs, key=lambda d: (-len(q & _words(d["text"])), d["doc_id"]))
        best = ranked[0]
        listed = [d["doc_id"] for d in ranked[:3]]
        steps = [
            {"step": 1, "type": "tool_call", "tool": "search", "args": {"terms": question}, "retrieved_doc_ids": listed},
            {"step": 2, "type": "tool_call", "tool": "read", "args": {"key": best["doc_id"]},
             "retrieved_doc_ids": [best["doc_id"]]},
        ]
        metrics: Dict[str, Any] = {"n_turns": 2, "n_toolcalls": 2, "latency_ms": 12.5}
        if scenario == "usage_zero":
            metrics["tokens"] = 0
        elif scenario != "usage_missing":
            metrics["tokens"] = 150
        return AdapterResult(
            final_answer=f"According to {best['doc_id']}: {best['text']}",
            cited_doc_ids=[best["doc_id"]],
            transcript={"steps": steps, "metrics": metrics},
        )

    def close(self) -> None:
        self.closed += 1


# --------------------------------------------------------------------------- #
# Observation wrappers used by the suite
# --------------------------------------------------------------------------- #
class RecordingTools:
    """Wraps a ``CorpusTools`` and remembers every session opened through it (and for which trial id), so the suite can
    read the benchmark's own tool log after a trial and prove that sessions are closed and nobody opened extras."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._sessions: List[Tuple[str, ToolSession]] = []

    @property
    def corpus_sha256(self) -> str:
        return self._inner.corpus_sha256

    @property
    def spec_sha256(self) -> str:
        return self._inner.spec_sha256

    def specs(self) -> List[ToolSpec]:
        return self._inner.specs()

    def open_session(self, trial_id: str) -> ToolSession:
        session = self._inner.open_session(trial_id)
        with self._lock:
            self._sessions.append((trial_id, session))
        return session

    def opened(self) -> List[Tuple[str, ToolSession]]:
        with self._lock:
            return list(self._sessions)

    def sessions_for(self, trial_id: str) -> List[ToolSession]:
        return [s for tid, s in self.opened() if tid == trial_id]


class SpyAdapter:
    """Transparent proxy for one adapter: every attribute and call goes to the wrapped adapter, and each ``run`` call
    records the ``(TrialSpec, TrialRecorder)`` it received in ``runs``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.runs: List[Tuple[Any, Any]] = []

    def __getattr__(self, name: str) -> Any:  # only called for names the proxy does not define itself
        return getattr(self.__dict__["_inner"], name)

    def card(self) -> Any:
        return self._inner.card()

    def prepare(self, ctx: Any) -> None:
        return self._inner.prepare(ctx)

    def run(self, spec: Any, rec: Any) -> Any:
        with self._lock:
            self.runs.append((spec, rec))
        return self._inner.run(spec, rec)

    def close(self) -> None:
        return self._inner.close()
