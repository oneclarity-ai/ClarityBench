"""Run ONE trial of a v2 adapter and always return a Transcript.

``run_trial_v2`` is the only place that touches an adapter during a trial. Guarantees:

* the adapter receives a ``TrialSpec`` built from the task's question only (never gold ids, category, scope, ground truth
  or the abstention flag);
* a trial that fails is recorded, not raised: ``timeout``, ``crashed`` and whatever status a ``TrialFailure`` carries all
  come back as a Transcript with that ``status``, an ``error`` message and the steps recorded so far. The one exception is
  ``NotImplementedError``, which is re-raised: an adapter that is not implemented is a setup problem, not a failed trial.
  Everything else that could go wrong while building the transcript (malformed metrics, an invalid ``trace_source``, a
  broken ``card()``, a lone surrogate in a string) also ends as a ``crashed`` transcript, never as an exception;
* the adapter runs in a daemon worker thread that is joined with the timeout (plus a short grace period). A thread cannot
  be killed: on timeout the harness stops waiting and records the trial, but a hung adapter keeps running in the
  background until it returns or the process exits. So that it cannot change the record afterwards, the recorder is
  FROZEN first (every later write from that thread is ignored) and the transcript is built from one snapshot of it. The
  abandoned thread can still reach the network or its tool session until the session is closed; the CLI therefore does
  not read credentials in this process while such a thread is alive (see ``abandoned``);
* a tool session opened for the trial (``adapter.needs_tools``) is always closed, whatever happened;
* unreported or incomplete usage stays ``None`` (``usage_source`` "unreported"), never a silent 0 or a partial sum;
* ``trace_source`` is earned, not declared: "harness_observed" survives only when the steps the adapter recorded agree with
  the benchmark's own tool log; without a tool session it is downgraded to "agent_reported", and an
  "agent_reported" trace with no steps at all is "none".
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from adapters.contract import AgentOutput, Limits, RunContext, TrialFailure, TrialRecorder, TrialSpec, Usage
from harness.citations import resolve_citations
from harness.formats import format_hint, sanitize_obj, sanitize_text
from schemas import Metrics, Status, Step, Task, Transcript

# How long to keep waiting after the deadline for an adapter that honours ``rec.expired()`` and stops on its own.
TIMEOUT_GRACE_S = 1.0

_CORPUS_IDS_CACHE: Dict[Tuple[str, int, int], frozenset] = {}


def corpus_doc_ids(corpus_path: str | Path) -> frozenset:
    """The doc ids in a corpus jsonl, cached per (path, mtime, size) because it is asked for once per trial."""
    p = Path(corpus_path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if key not in _CORPUS_IDS_CACHE:
        ids = set()
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ids.add(json.loads(line)["doc_id"])
        _CORPUS_IDS_CACHE[key] = frozenset(ids)
    return _CORPUS_IDS_CACHE[key]


def redact_text(text: str, secrets: Iterable[str]) -> str:
    """Replace any secret value (8+ characters) that leaked into an error message."""
    for s in secrets:
        if s and len(s) >= 8:
            text = text.replace(s, "[redacted]")
    return text


def build_spec(task: Task, trial_id: str, ctx: RunContext, limits: Limits, tools: Any = None) -> TrialSpec:
    """Everything an agent may know about a trial. Built field by field from the task so nothing else can leak in."""
    return TrialSpec(
        trial_id=trial_id,
        question=task.question,
        corpus_sha256=ctx.corpus_sha256,
        limits=limits,
        answer_format_hint=format_hint(task.answer_type),
        seed=None,
        tools=tools,
    )


def _retrieved_in(steps: Iterable[Step]) -> Set[str]:
    return {d for s in steps if s.type == "tool_call" for d in s.retrieved_doc_ids}


def _all_retrieved_in(steps: Iterable[Step]) -> Set[str]:
    return {d for s in steps for d in s.retrieved_doc_ids}


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """True when ``fn`` takes a keyword argument called ``name`` (or any ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _short(e: BaseException, limit: int = 400) -> str:
    return " ".join(f"{type(e).__name__}: {e}".split())[:limit]


def _copy_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    for _ in range(5):  # a hung worker may still be writing to it
        try:
            return dict(d)
        except RuntimeError:
            continue
    return {}


def _build_metrics(
    ov: Dict[str, Any], turns: int, usage: Usage, usage_source: Optional[str], incomplete: bool,
    steps: List[Step], elapsed_ms: float,
) -> Metrics:
    n_turns = ov["n_turns"] if ov.get("n_turns") is not None else turns
    n_calls = ov["n_toolcalls"] if ov.get("n_toolcalls") is not None else sum(1 for s in steps if s.type == "tool_call")
    latency = ov["latency_ms"] if ov.get("latency_ms") else elapsed_ms
    tokens: Optional[int]
    source: Optional[str]
    if ov.get("tokens") is not None:
        tokens, source = ov["tokens"], "agent_reported"
    elif incomplete:
        tokens, source = None, "unreported"  # one model call reported nothing: any sum would be a partial total
    else:
        tokens = usage.total_tokens
        source = (usage_source or "agent_reported") if tokens is not None else "unreported"
    if tokens is None and not incomplete and (ov.get("input_tokens") is not None or ov.get("output_tokens") is not None):
        # a v1 adapter reported only the split: the total is its sum, and it is as reported as the split itself
        tokens, source = int((ov.get("input_tokens") or 0) + (ov.get("output_tokens") or 0)), "agent_reported"

    def split(name: str, recorded: Optional[int]) -> Optional[int]:
        # a v1 adapter (Crew) reports its input/output/cached split in the metrics it returns; a v2 adapter through the recorder
        return recorded if recorded is not None else ov.get(name)

    return Metrics(
        n_turns=n_turns,
        n_toolcalls=n_calls,
        tokens=tokens,
        latency_ms=latency,
        input_tokens=split("input_tokens", usage.input_tokens),
        output_tokens=split("output_tokens", usage.output_tokens),
        cached_input_tokens=split("cached_input_tokens", usage.cached_input_tokens),
        cache_write_tokens=split("cache_write_tokens", usage.cache_write_tokens),
        reasoning_tokens=split("reasoning_tokens", usage.reasoning_tokens),
        model_calls=split("model_calls", usage.model_calls),
        usage_source=source,  # type: ignore[arg-type]
    )


def _sanitize_transcript(tr: Transcript) -> Transcript:
    """Replace lone surrogates anywhere in the transcript (they cannot be written as UTF-8) and say so in a note."""
    data = tr.model_dump()
    clean, n = sanitize_obj(data)
    if not n:
        return tr
    clean["steps"].append({
        "step": len(clean["steps"]) + 1, "type": "message", "args": {}, "retrieved_doc_ids": [], "duration_ms": None,
        "content": f"{n} text value(s) contained characters that cannot be encoded as UTF-8 (lone surrogates); "
                   "replaced with U+FFFD",
    })
    return Transcript.model_validate(clean)


def _safe_label(adapter: Any) -> Tuple[str, str]:
    """(name, version) for a transcript when the adapter's card is unusable."""
    try:
        card = adapter.card()
        return str(card.name), str(card.version)
    except Exception:  # noqa: BLE001
        return str(getattr(adapter, "name", type(adapter).__name__)), str(getattr(adapter, "model_version", "unknown"))


def failed_transcript(
    trial_id: str, task_id: str, agent_target: str, model_version: str, error: str, *,
    status: Status = "crashed", attempt: int = 1, latency_ms: float = 0.0, steps: Iterable[Step] = (),
    card_ref: Optional[str] = None,
) -> Transcript:
    """A minimal, always-valid failed transcript (used when the real one cannot be built or written)."""
    return Transcript(
        trial_id=sanitize_text(trial_id), task_id=sanitize_text(task_id), agent_target=sanitize_text(agent_target),
        model_version=sanitize_text(model_version), steps=list(steps), error=sanitize_text(error), status=status,
        attempt=attempt, metrics=Metrics(latency_ms=latency_ms, usage_source="unreported"), trace_source=None,
        card_ref=card_ref,
    )


def run_trial_v2(
    adapter: Any,
    task: Task,
    trial_idx: int,
    ctx: RunContext,
    limits: Limits,
    *,
    attempt: int = 1,
    grace_s: Optional[float] = None,
    redact: Iterable[str] = (),
    corpus_ids: Optional[Iterable[str]] = None,
    abandoned: Optional[List[threading.Thread]] = None,
) -> Transcript:
    """Run one trial and return its Transcript (see the module docstring). ``redact``: secret values to scrub from
    ``error``. ``corpus_ids``: override for the ids read from ``ctx.corpus_path`` (tests, or a caller that has them).
    ``abandoned``: if given, the worker thread of a timed-out trial is appended to it (a thread that may still be
    running; the caller can check ``is_alive()`` later)."""
    trial_id = f"{task.task_id}_trial_{trial_idx}"
    secrets = [s for s in redact if s]
    start = time.perf_counter()
    try:
        return _run_trial(adapter, task, trial_id, ctx, limits, attempt, grace_s, secrets, corpus_ids, abandoned, start)
    except NotImplementedError:
        raise  # an adapter that is not implemented is a setup problem, not a failed trial
    except Exception as e:  # noqa: BLE001 - nothing else may escape: a failed trial is a recorded trial
        name, version = _safe_label(adapter)
        return failed_transcript(
            trial_id, task.task_id, name, version, redact_text(_short(e), secrets), attempt=attempt,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


def _run_trial(
    adapter: Any, task: Task, trial_id: str, ctx: RunContext, limits: Limits, attempt: int, grace_s: Optional[float],
    secrets: List[str], corpus_ids: Optional[Iterable[str]], abandoned: Optional[List[threading.Thread]], start: float,
) -> Transcript:
    card = adapter.card()
    card_ref = card.sha256()
    agent_target, model_version = str(card.name), str(card.version)
    declared = getattr(adapter, "trace_source", "agent_reported")

    session = None
    cap_reached = False
    status: Status = "ok"
    error: Optional[str] = None
    output: Optional[AgentOutput] = None
    timed_out = False
    rec = TrialRecorder(trial_id)
    notes: List[str] = []  # harness-written notes, appended to the steps as message steps
    session_ok = False  # True only when the recorded steps agree with the benchmark's own tool log

    try:
        if getattr(adapter, "needs_tools", False):
            if ctx.tools is None:
                status, error = "setup_error", "adapter needs the benchmark's corpus tools but the run context has none"
            else:
                try:
                    hidden = list(getattr(task, "hidden_doc_ids", None) or [])
                    open_kwargs: Dict[str, Any] = {}
                    if hidden:  # an evidence-ablation twin: the benchmark's tools act as if these documents did not exist
                        open_kwargs["hidden_doc_ids"] = hidden
                        notes.append(f"{len(hidden)} corpus document(s) are hidden from this trial's tools (ablation twin)")
                    if limits.max_tool_calls:
                        if _accepts_kwarg(ctx.tools.open_session, "max_calls"):
                            open_kwargs["max_calls"] = limits.max_tool_calls
                        else:
                            notes.append("the tool-call cap was NOT enforced: this tool provider does not support it")
                    session = ctx.tools.open_session(trial_id, **open_kwargs)
                except Exception as e:  # noqa: BLE001
                    status, error = "crashed", f"could not open the tool session: {type(e).__name__}: {e}"

        hidden_for_adapter = list(getattr(task, "hidden_doc_ids", None) or [])
        if status == "ok" and hidden_for_adapter and not getattr(adapter, "needs_tools", False) and callable(getattr(adapter, "set_hidden", None)):
            # an agent product with its own copy of the corpus (Crew): its adapter makes the hiding happen on its side
            try:
                adapter.set_hidden(trial_id, hidden_for_adapter)
                notes.append(f"{len(hidden_for_adapter)} corpus document(s) are hidden from this trial's tools (ablation twin)")
            except Exception as e:  # noqa: BLE001
                status, error = "crashed", f"could not set the hidden documents: {type(e).__name__}: {e}"

        exc: Optional[BaseException] = None
        if status == "ok":
            timeout_s = limits.timeout_s
            rec = TrialRecorder(trial_id, deadline=None if timeout_s is None else time.monotonic() + timeout_s)
            spec = build_spec(task, trial_id, ctx, limits, session)
            box: Dict[str, Any] = {}

            def work() -> None:
                try:
                    box["output"] = adapter.run(spec, rec)
                except BaseException as e:  # noqa: BLE001 - classified below, in the calling thread
                    box["exc"] = e

            worker = threading.Thread(target=work, name=f"trial-{trial_id}", daemon=True)
            worker.start()
            wait = None if timeout_s is None else timeout_s + (TIMEOUT_GRACE_S if grace_s is None else grace_s)
            worker.join(wait)
            timed_out = worker.is_alive()
            if timed_out and abandoned is not None:
                abandoned.append(worker)
            exc, output = box.get("exc"), box.get("output")

        # From here on the transcript is built from ONE snapshot: freeze first so a still-running worker cannot add to
        # the steps, the usage, the turn count or the notes while (or after) they are read.
        rec.freeze()
        snap = rec.snapshot_steps()
        ov = _copy_dict(rec.metrics_override)
        turns = rec.model_turns
        usage = dataclasses.replace(rec.usage)
        usage_source = rec.usage_source
        incomplete = rec.incomplete_usage

        if status == "ok":
            if timed_out:
                status = "timeout"
                error = (f"timeout: no result after {limits.timeout_s:g}s (the adapter's worker thread cannot be killed "
                         "and is abandoned)")
            elif exc is not None:
                if isinstance(exc, NotImplementedError):
                    raise exc  # a setup problem, not a failed trial
                if isinstance(exc, TrialFailure):
                    if exc.status == "ok":
                        status, error = "crashed", "TrialFailure raised with status 'ok'"
                    else:
                        status, error = exc.status, exc.message
                else:
                    status, error = "crashed", f"{type(exc).__name__}: {exc}"

        # The benchmark's own tool log versus the steps the adapter recorded. Equal -> the trace is harness-observed.
        # After a timeout the abandoned thread may have made a call the recorder never saw, so there only the other
        # direction counts (the adapter recorded something the log never showed).
        if session is not None and getattr(session, "budget_reached", False):
            cap_reached = True
            notes.append(f"tool-call cap reached: tool calls beyond {limits.max_tool_calls} were refused and the system was told to give its final answer")
        if session is not None:
            try:
                logged = {d for ev in session.events() for d in ev.retrieved_doc_ids}
                recorded = _all_retrieved_in(snap)
                differs = (not recorded <= logged) if timed_out else (recorded != logged)
                if differs:
                    notes.append(
                        "retrieval record differs from the tool log: "
                        f"only in tool log {sorted(logged - recorded)}, only in recorded steps {sorted(recorded - logged)}"
                    )
                session_ok = not differs
            except Exception as e:  # noqa: BLE001
                notes.append(f"tool log could not be read ({type(e).__name__}); the retrieval record is unverified")
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass

    steps = [s.model_copy() for s in snap]

    final_answer = ""
    cited: List[str] = []
    if status == "ok":
        try:
            if output is None or not hasattr(output, "final_answer"):
                raise TypeError(f"run() returned {type(output).__name__}, expected an AgentOutput")
            final_answer = str(getattr(output, "final_answer", None) or "")
            raw_refs = list(getattr(output, "cited_refs", None) or [])
            try:
                ids: Iterable[str] = corpus_ids if corpus_ids is not None else corpus_doc_ids(ctx.corpus_path)
            except (OSError, ValueError, KeyError) as e:
                ids = ()
                notes.append(f"corpus ids unavailable, citations not resolved ({type(e).__name__})")
            cited, cnotes = resolve_citations(
                raw_refs, ids, _retrieved_in(steps), getattr(adapter, "resolve_alias", None)
            )
            notes.extend(cnotes)
        except Exception as e:  # noqa: BLE001 - a malformed AgentOutput is the adapter's fault
            status, error = "crashed", f"invalid adapter output: {type(e).__name__}: {e}"
            final_answer, cited = "", []

    # trace_source is an assertion that has to be earned
    trace_source = declared
    if trace_source == "harness_observed" and not (session is not None and session_ok):
        trace_source = "agent_reported"
    if trace_source == "agent_reported" and not snap:
        trace_source = "none"

    for n in notes:
        steps.append(Step(step=len(steps) + 1, type="message", content=n))

    elapsed_ms = (time.perf_counter() - start) * 1000
    try:
        metrics = _build_metrics(ov, turns, usage, usage_source, incomplete, steps, elapsed_ms)
        if cap_reached or ov.get("tool_cap_reached"):
            metrics = metrics.model_copy(update={"tool_cap_reached": True})
    except Exception as e:  # noqa: BLE001 - e.g. {"tokens": "n/a"} from a v1 adapter
        status, error = "crashed", f"invalid metrics reported by the adapter: {_short(e)}"
        final_answer, cited = "", []
        metrics = Metrics(latency_ms=elapsed_ms, usage_source="unreported")

    if error:
        error = redact_text(error, secrets)

    def build(**over: Any) -> Transcript:
        fields: Dict[str, Any] = dict(
            trial_id=trial_id, task_id=task.task_id, agent_target=agent_target, model_version=model_version, steps=steps,
            final_answer=final_answer, cited_doc_ids=cited, metrics=metrics, error=error, status=status, attempt=attempt,
            trace_source=trace_source, card_ref=card_ref,
        )
        fields.update(over)
        return _sanitize_transcript(Transcript(**fields))

    try:
        return build()
    except Exception as e:  # noqa: BLE001 - e.g. an invalid trace_source: keep what is valid, say what was not
        msg = redact_text(f"invalid transcript fields: {_short(e)}", secrets)
        for attempt_over in (
            dict(status="crashed", error=msg, trace_source=None, final_answer="", cited_doc_ids=[]),
            dict(status="crashed", error=msg, trace_source=None, final_answer="", cited_doc_ids=[], steps=[],
                 metrics=Metrics(latency_ms=elapsed_ms, usage_source="unreported")),
        ):
            try:
                return build(**attempt_over)
            except Exception:  # noqa: BLE001
                continue
        return failed_transcript(trial_id, task.task_id, agent_target, model_version, msg, attempt=attempt,
                                 latency_ms=elapsed_ms, card_ref=card_ref)
