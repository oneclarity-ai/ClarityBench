"""The adapter conformance suite: a mixin that turns any adapter factory into a battery of contract tests.

Every check drives the adapter ONLY through ``harness.runner.run_trial_v2`` with a real ``CorpusEngine`` in the
``RunContext`` and a short ``Limits.timeout_s``, so what is tested is the whole path a real run takes. No network, no
model calls, nothing outside a temp dir. To use it::

    class TestMyAdapter(ConformanceMixin, unittest.TestCase):
        expects_tools = True
        def make_adapter(self, scenario):
            return MyAdapter(MyBackend(scenario, release=self.release))   # or raise unittest.SkipTest("scenario not applicable: why")

``make_adapter(scenario)`` must return a NEW adapter (not yet prepared) whose backend behaves as the scenario says (the
scenario list is in ``conformance/fakes.py``; ``ok`` is required). ``self.release`` is a ``threading.Event`` that is set
in tearDown: make the ``hang`` backend block on it so no thread outlives the test. Optional class attributes (all have
defaults) are listed in ``ConformanceMixin``. If you override ``setUp`` call ``super().setUp()`` first.

Each ``test_*`` method states the rule it enforces in its docstring.
"""

from __future__ import annotations

import dataclasses
import json
import os
import secrets
import tempfile
import threading
import time
import unittest
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from adapters.contract import AgentAdapterV2, Limits, RunContext, SystemCard, TrialRecorder, TrialSpec
from conformance.fakes import CONFORMANCE_DOCS, RecordingTools, SpyAdapter, write_corpus
from corpus_tools import CorpusEngine, ToolSessionClosed
from grading.deterministic import Budgets, budget_notes, check_budgets, grade_deterministic
from harness.manifest import build_manifest
from harness.runner import run_trial_v2
from schemas import Task, Transcript

__all__ = [
    "ConformanceMixin", "TrialRun", "spec_problems", "transcript_gold_problems", "walk_text", "make_gold_task",
    "SECRET_ENV_NAME", "CONTRACT_SPEC_FIELDS",
]

SECRET_ENV_NAME = "ONECLARITY_CONFORMANCE_SECRET"  # holds a random sentinel while a conformance test runs
CONTRACT_SPEC_FIELDS = frozenset({"trial_id", "question", "corpus_sha256", "limits", "answer_format_hint", "seed", "tools"})
KINDS = ("model", "agent_product", "external")
TRACE_SOURCES = ("harness_observed", "server_observed", "agent_reported", "none")
STATUSES = ("ok", "timeout", "crashed", "refused", "budget_exceeded", "setup_error")
USAGE_SOURCES = ("provider", "agent_reported", "estimated", "unreported")
GOLD_FIELD_NAMES = ("gold_doc_ids", "ground_truth_answer", "required_facts", "should_abstain", "scope", "category")


# --------------------------------------------------------------------------- #
# Pure helpers (also used by the negative tests)
# --------------------------------------------------------------------------- #
def make_gold_task(
    task_id: Optional[str] = None, question: str = "Why is the staging deployment blocked?", nonce: Optional[str] = None,
) -> Task:
    """A task whose gold values are random nonces, so finding one anywhere an adapter can reach is proof of a leak."""
    nonce = nonce or secrets.token_hex(6)
    return Task(
        task_id=task_id or f"tcf_{nonce}",
        category="cross_source_linking",
        question=question,
        answer_type="free_text",
        ground_truth_answer=f"GOLD-TRUTH-{nonce}",
        required_facts=[f"GOLD-FACT-{nonce}"],
        gold_doc_ids=["cf_doc_002"],
        scope="manager",
    )


def walk_text(obj: Any, max_depth: int = 6) -> str:
    """Every string an object exposes, as one text: strings, dict keys and values, list items, dataclass field names and
    values, plus ``repr`` of anything else. It does not look inside arbitrary objects (a tool session's engine holds
    the whole corpus); their ``repr`` is what an adapter that prints them would see."""
    parts: List[str] = []

    def visit(o: Any, depth: int) -> None:
        if depth > max_depth:
            parts.append(repr(o))
        elif isinstance(o, str):
            parts.append(o)
        elif dataclasses.is_dataclass(o) and not isinstance(o, type):
            parts.append(repr(o))
            for f in dataclasses.fields(o):
                parts.append(f.name)
                visit(getattr(o, f.name, None), depth + 1)
        elif isinstance(o, dict):
            for k, v in o.items():
                visit(k, depth + 1)
                visit(v, depth + 1)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                visit(v, depth + 1)
        else:
            parts.append(repr(o))

    visit(obj, 0)
    return "\n".join(parts)


def _gold_values(task: Task) -> Dict[str, str]:
    values = {
        "ground_truth_answer": task.ground_truth_answer,
        "category": task.category,
        "task_id": task.task_id,
    }
    for i, fact in enumerate(task.required_facts):
        values[f"required_facts[{i}]"] = fact
    return {k: v for k, v in values.items() if v}


def spec_problems(spec: Any, task: Task) -> List[str]:
    """What is wrong with a ``TrialSpec`` as far as isolation goes. An empty list means it is clean.

    Allowed: the contract fields only, none of the task's gold anywhere in them (nested values and reprs included). The
    one tolerated trace of the task is the task id inside ``trial_id`` (the harness defines ``trial_id`` as
    ``<task_id>_trial_<n>``); it must not appear anywhere else."""
    problems: List[str] = []
    if not isinstance(spec, TrialSpec):
        problems.append(f"the adapter received a {type(spec).__name__}, not a TrialSpec")
    declared = {f.name for f in dataclasses.fields(TrialSpec)}
    if declared != CONTRACT_SPEC_FIELDS:
        problems.append(
            f"TrialSpec's fields are {sorted(declared)}, the suite expects {sorted(CONTRACT_SPEC_FIELDS)}: "
            "if the contract changed on purpose, update CONTRACT_SPEC_FIELDS and re-check isolation"
        )
    try:
        attrs = set(vars(spec))
    except TypeError:
        attrs = set()
    if attrs - CONTRACT_SPEC_FIELDS:
        problems.append(f"the spec carries attributes outside the contract: {sorted(attrs - CONTRACT_SPEC_FIELDS)}")

    text = walk_text(spec)
    trial_id = getattr(spec, "trial_id", "")
    if isinstance(trial_id, str) and trial_id:
        text = text.replace(trial_id, "")
    for label, value in _gold_values(task).items():
        if value in text:
            problems.append(f"gold value {label} appears in the spec")
    for doc_id in task.gold_doc_ids:
        if doc_id in text:
            problems.append(f"gold doc id {doc_id!r} appears in the spec")
    for name in GOLD_FIELD_NAMES:
        if name in text:
            problems.append(f"the gold field name {name!r} appears in the spec")
    return problems


def transcript_gold_problems(tr: Transcript, task: Task) -> List[str]:
    """Gold values (random nonces in the suite's task) found in a transcript's answer, steps, citations or error. The
    task id is public (it is part of ``trial_id`` and is the transcript's own ``task_id``) and is not scanned for in
    those two fields. Gold doc ids are not scanned: an agent that retrieves a gold document honestly will name it."""
    data = tr.model_dump()
    data.pop("trial_id", None)
    data.pop("task_id", None)
    text = json.dumps(data, default=str, ensure_ascii=False)
    return [f"gold value {label} appears in the transcript" for label, value in _gold_values(task).items() if value in text]


@dataclass
class TrialRun:
    """One trial as the suite observed it."""

    transcript: Transcript
    spy: SpyAdapter
    task: Task
    trial_idx: int
    elapsed_s: float

    @property
    def spec(self) -> Optional[TrialSpec]:
        return self.spy.runs[-1][0] if self.spy.runs else None

    @property
    def rec(self) -> Optional[TrialRecorder]:
        return self.spy.runs[-1][1] if self.spy.runs else None

    @property
    def trial_id(self) -> str:
        return f"{self.task.task_id}_trial_{self.trial_idx}"


def _safe_close(adapter: Any) -> None:
    try:
        adapter.close()
    except Exception:  # noqa: BLE001 - cleanup must not mask the test result
        pass


# --------------------------------------------------------------------------- #
# The mixin
# --------------------------------------------------------------------------- #
if TYPE_CHECKING:  # the mixin uses TestCase methods; at runtime it is a plain mixin so discovery never collects it
    _Base = unittest.TestCase
else:
    _Base = object


class ConformanceMixin(_Base):
    """Mix into a ``unittest.TestCase`` and implement ``make_adapter``. See the module docstring."""

    # ---- what the adapter author declares (all optional) ------------------------------------------------------
    expects_tools: Optional[bool] = None       # True: needs the benchmark's search/read tools. None: whatever adapter.needs_tools says
    expected_trace_source: Optional[str] = None  # if set, the earned trace_source of an ok trial must equal it
    supports_limits: bool = False              # True: the adapter enforces Limits.max_turns / max_total_tokens (scenarios turn_cap, token_cap)
    keeps_partial_steps: bool = True           # False: the adapter cannot stream steps before a failure (e.g. v1 adapters behind the shim)
    empty_answer_may_be_ok: bool = False       # True: an empty backend answer may legitimately end as status "ok" with a non-blank answer
    deterministic_backend: bool = True         # True: two ok trials of the same scenario must have the same shape and usage
    timeout_s: float = 3.0                     # Limits.timeout_s of ordinary trials
    hang_timeout_s: float = 1.0                # Limits.timeout_s of the hang trial (kept short; it always waits that long)
    grace_s: float = 0.25                      # grace the harness waits after the deadline
    turn_cap: int = 2                          # Limits.max_turns for scenario turn_cap
    token_cap: int = 100                       # Limits.max_total_tokens for scenario token_cap

    def make_adapter(self, scenario: str) -> Any:
        """Return a NEW, not yet prepared adapter whose backend behaves as ``scenario`` says, or raise
        ``unittest.SkipTest("scenario not applicable: <why>")``."""
        raise NotImplementedError("implement make_adapter(self, scenario) in your test class")

    # ---- fixtures ---------------------------------------------------------------------------------------------
    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix="conformance-")
        self.addCleanup(self._tmp.cleanup)  # runs last
        # A random "secret" lives in the environment for the whole test, like a loaded .env would.
        self.secret = "sk-conformance-" + secrets.token_hex(12)
        previous = os.environ.get(SECRET_ENV_NAME)
        os.environ[SECRET_ENV_NAME] = self.secret

        def restore_env() -> None:
            if previous is None:
                os.environ.pop(SECRET_ENV_NAME, None)
            else:
                os.environ[SECRET_ENV_NAME] = previous

        self.addCleanup(restore_env)
        self.release = threading.Event()
        self._abandoned: List[threading.Thread] = []
        self._lock = threading.Lock()
        self._expected_trials: List[str] = []
        self.addCleanup(self._stop_threads)

        # The corpus sits ALONE in its own directory, like the staged copy run_eval hands an in-process adapter.
        self.corpus_path = write_corpus(Path(self._tmp.name) / "corpus" / "corpus.jsonl", CONFORMANCE_DOCS)
        self.engine = CorpusEngine.from_path(self.corpus_path)
        self.tools = RecordingTools(self.engine)
        self.ctx = RunContext(corpus_path=str(self.corpus_path), corpus_sha256=self.engine.corpus_sha256, tools=self.tools)
        self.corpus_ids: Set[str] = set(self.engine.doc_ids)
        self.task = make_gold_task()
        self.limits = Limits(timeout_s=self.timeout_s)

    def _stop_threads(self) -> None:
        self.release.set()
        for t in list(self._abandoned):
            t.join(5.0)

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _new(self, scenario: str, *, prepare: bool = True) -> Any:
        """A fresh adapter for ``scenario`` (SkipTest passes through), prepared on the suite's context and closed in cleanup."""
        adapter = self.make_adapter(scenario)

        def close() -> None:
            self.release.set()  # a hung backend must not block close()
            _safe_close(adapter)

        self.addCleanup(close)
        if prepare:
            adapter.prepare(self.ctx)
        return adapter

    def _needs_tools(self, adapter: Any) -> bool:
        return bool(getattr(adapter, "needs_tools", False))

    def _wants_tools(self, adapter: Any) -> bool:
        return self._needs_tools(adapter) if self.expects_tools is None else bool(self.expects_tools)

    def _task(self, tag: str, question: str) -> Task:
        return make_gold_task(task_id=f"tcf_{tag}_{secrets.token_hex(3)}", question=question)

    def _execute(
        self, adapter: Any, *, task: Optional[Task] = None, trial_idx: int = 1, limits: Optional[Limits] = None,
        grace_s: Optional[float] = None,
    ) -> TrialRun:
        """Run one trial through ``run_trial_v2`` with the adapter behind a spy. Thread-safe; makes no assertions
        except that ``run_trial_v2`` itself never raises."""
        task = task or self.task
        spy = SpyAdapter(adapter)
        if self._needs_tools(adapter):
            with self._lock:
                self._expected_trials.append(f"{task.task_id}_trial_{trial_idx}")
        t0 = time.perf_counter()
        try:
            tr = run_trial_v2(
                spy, task, trial_idx, self.ctx, limits or self.limits,
                grace_s=self.grace_s if grace_s is None else grace_s,
                corpus_ids=self.corpus_ids, abandoned=self._abandoned,
            )
        except NotImplementedError as e:
            raise AssertionError(
                f"the adapter raised NotImplementedError ({e}); run_trial_v2 treats that as 'adapter not implemented' "
                "and re-raises it. Raise TrialFailure('setup_error', ...) from prepare() for a system that cannot run."
            ) from e
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"run_trial_v2 raised {type(e).__name__}: {e}. A failed trial must be recorded, never raised.") from e
        return TrialRun(tr, spy, task, trial_idx, time.perf_counter() - t0)

    def _run(self, adapter: Any, **kw: Any) -> TrialRun:
        """``_execute`` plus the checks that hold for every trial of every scenario."""
        run = self._execute(adapter, **kw)
        self._check_every_trial(run)
        return run

    def _check_every_trial(self, run: TrialRun) -> None:
        tr = run.transcript
        self.assertIsInstance(tr, Transcript)
        blob = tr.model_dump_json()
        Transcript.model_validate_json(blob)  # round-trips
        self.assertNotIn(self.secret, blob, "the environment secret appears in the transcript")
        self.assertEqual(tr.trial_id, run.trial_id)
        self.assertIn(tr.status, STATUSES)
        if tr.status == "ok":
            self.assertIsNone(tr.error, "status is ok but an error is set")
        else:
            self.assertTrue(tr.error, f"status {tr.status!r} without an error message")
        self.assertTrue(isinstance(tr.card_ref, str) and len(tr.card_ref) == 64)
        self._check_sessions()

    def _check_sessions(self) -> None:
        """Only the harness opens tool sessions (exactly one per trial of a tool-needing adapter) and every one is closed
        once its trial has ended."""
        opened = self.tools.opened()
        with self._lock:
            expected = Counter(self._expected_trials)
        actual = Counter(tid for tid, _ in opened)
        self.assertEqual(
            actual, expected,
            f"tool sessions opened {dict(actual)} but the harness opened {dict(expected)}: an adapter must use the "
            "session in TrialSpec.tools and must never open its own (calls outside it are not in the benchmark's log)",
        )
        for tid, session in opened:
            with self.assertRaises(ToolSessionClosed, msg=f"the tool session of {tid} is still open after the trial"):
                session.call("search", {"query": "probe"})

    def _logged_ids(self, trial_id: str) -> Set[str]:
        return {d for s in self.tools.sessions_for(trial_id) for ev in s.events() for d in ev.retrieved_doc_ids}

    def _check_card(self, card: Any, where: str) -> None:
        self.assertIsInstance(card, SystemCard, f"card() {where} must return a SystemCard")
        self.assertTrue(isinstance(card.name, str) and card.name.strip(), f"card().name {where} is empty")
        self.assertTrue(isinstance(card.version, str) and card.version.strip(), f"card().version {where} is empty")
        self.assertIn(card.kind, KINDS, f"card().kind {where} must be one of {KINDS}")
        self.assertTrue(isinstance(card.tools, list) and all(isinstance(t, str) for t in card.tools))
        json.dumps(card.to_dict())  # must be JSON-serialisable: it goes into the manifest
        self.assertEqual(len(card.sha256()), 64)

    def _assert_partial_steps_kept(self, run: TrialRun, what: str) -> None:
        if not self.keeps_partial_steps:
            return
        rec = run.rec
        self.assertIsNotNone(rec, "adapter.run was never reached")
        snap = rec.snapshot_steps()
        self.assertGreaterEqual(len(snap), 1, f"the {what} scenario must happen after at least one recorded step")
        self.assertEqual(
            run.transcript.steps[: len(snap)], snap,
            f"steps recorded before the {what} are missing from the transcript",
        )

    # =========================================================================================================
    # 1. Protocol
    # =========================================================================================================
    def test_protocol_and_card(self) -> None:
        """RULE: the adapter implements AgentAdapterV2 (card/prepare/run/close); card() returns a SystemCard with a
        non-empty name and version, a valid kind and JSON-serialisable fields, and returns the same sha256 every time."""
        adapter = self._new("ok")
        self.assertIsInstance(adapter, AgentAdapterV2)
        card = adapter.card()
        self._check_card(card, "after prepare")
        self.assertEqual(adapter.card().sha256(), card.sha256(), "card() is not stable between calls")
        if hasattr(adapter, "needs_tools"):
            self.assertIsInstance(adapter.needs_tools, bool)
        if hasattr(adapter, "trace_source"):
            self.assertIn(adapter.trace_source, TRACE_SOURCES)
        if self.expects_tools is not None:
            self.assertEqual(
                self._needs_tools(adapter), bool(self.expects_tools),
                "expects_tools disagrees with adapter.needs_tools (the harness only hands out tools when needs_tools is True)",
            )

    def test_prepare_is_repeatable_and_close_is_idempotent(self) -> None:
        """RULE: prepare() may be called again (the card does not change and the adapter still works); close() may be
        called twice, and on an adapter that was never prepared; make_adapter returns a new object every time."""
        adapter = self._new("ok")
        sha = adapter.card().sha256()
        adapter.prepare(self.ctx)
        adapter.prepare(self.ctx)
        self.assertEqual(adapter.card().sha256(), sha, "card() changed after prepare() was called again")
        run = self._run(adapter)
        self.assertEqual(run.transcript.status, "ok", run.transcript.error)
        adapter.close()
        adapter.close()
        fresh = self.make_adapter("ok")
        self.assertIsNot(adapter, fresh, "make_adapter must return a NEW adapter on every call")
        fresh.close()  # never prepared
        fresh.close()

    # =========================================================================================================
    # 2. The ok scenario
    # =========================================================================================================
    def test_ok_trial_transcript(self) -> None:
        """RULE: a normal trial ends with status "ok", no error, a non-empty final answer, a measured latency above 0,
        the card's name/version as agent_target/model_version, and consistent usage numbers."""
        adapter = self._new("ok")
        tr = self._run(adapter).transcript
        card = adapter.card()
        self.assertEqual(tr.status, "ok", f"the ok scenario did not end ok: {tr.status} {tr.error!r}")
        self.assertTrue(tr.final_answer.strip(), "final_answer is empty")
        self.assertGreater(tr.metrics.latency_ms, 0)
        self.assertEqual((tr.agent_target, tr.model_version), (card.name, card.version))
        m = tr.metrics
        self.assertIn(m.usage_source, USAGE_SOURCES)
        if m.tokens is None:
            self.assertEqual(m.usage_source, "unreported")
        else:
            self.assertGreaterEqual(m.tokens, 0)
            self.assertNotEqual(m.usage_source, "unreported")

    def test_ok_trace_source_is_earned_not_claimed(self) -> None:
        """RULE: trace_source is one of the allowed values and agrees with what the adapter declares. An adapter that
        declares "harness_observed" must really have recorded exactly the documents the benchmark's own tool log shows
        (run_trial_v2 downgrades it otherwise, and then the adapter fails this check)."""
        adapter = self._new("ok")
        run = self._run(adapter)
        tr = run.transcript
        self.assertEqual(tr.status, "ok", tr.error)
        declared = getattr(adapter, "trace_source", "agent_reported")
        self.assertIn(declared, TRACE_SOURCES)
        self.assertIn(tr.trace_source, TRACE_SOURCES)
        if declared == "harness_observed":
            notes = [s.content for s in tr.steps if s.type == "message"]
            self.assertEqual(
                tr.trace_source, "harness_observed",
                f"declared harness_observed but the harness downgraded it to {tr.trace_source!r}; notes: {notes}",
            )
            self.assertEqual(
                set(tr.retrieved_doc_ids()), self._logged_ids(run.trial_id),
                "the retrieved documents in the transcript differ from the benchmark's tool log",
            )
        elif declared == "agent_reported":
            self.assertIn(tr.trace_source, ("agent_reported", "none"))
        else:
            self.assertEqual(tr.trace_source, declared)
        if self.expected_trace_source is not None:
            self.assertEqual(tr.trace_source, self.expected_trace_source)

    def test_ok_card_ref_and_citations(self) -> None:
        """RULE: card_ref equals card().sha256() (the card in the manifest is the card that ran), and every cited id is
        a real corpus document id (the harness drops refs that are not, so a citation can never be invented)."""
        adapter = self._new("ok")
        tr = self._run(adapter).transcript
        self.assertEqual(tr.status, "ok", tr.error)
        self.assertEqual(tr.card_ref, adapter.card().sha256())
        self.assertLessEqual(set(tr.cited_doc_ids), self.corpus_ids)
        self.assertEqual(len(tr.cited_doc_ids), len(set(tr.cited_doc_ids)), "duplicate cited ids")

    def test_uses_tools_scenario(self) -> None:
        """RULE: an adapter that searches the corpus ends ok and its tool use shows in the transcript (at least one
        tool_call step, n_toolcalls >= 1). An adapter on the benchmark's tools must show at least one call in the
        benchmark's own tool log."""
        adapter = self._new("uses_tools")
        run = self._run(adapter)
        tr = run.transcript
        self.assertEqual(tr.status, "ok", f"{tr.status}: {tr.error}")
        self.assertTrue(any(s.type == "tool_call" and s.tool for s in tr.steps), "no tool_call step was recorded")
        self.assertGreaterEqual(tr.metrics.n_toolcalls, 1)
        if self._needs_tools(adapter):
            events = [ev for s in self.tools.sessions_for(run.trial_id) for ev in s.events()]
            self.assertTrue(events, "needs_tools adapter made no call through the benchmark's tools")

    # =========================================================================================================
    # 3. No gold leakage
    # =========================================================================================================
    def test_spec_has_only_contract_fields_and_no_gold(self) -> None:
        """RULE: the TrialSpec the adapter receives has exactly the contract fields, the values the harness promises,
        and none of the task's gold (gold_doc_ids, ground_truth_answer, required_facts, category, scope,
        should_abstain, task_id) anywhere in it, nested values and repr included."""
        adapter = self._new("ok")
        run = self._run(adapter)
        spec = run.spec
        self.assertIsNotNone(spec, "adapter.run() was never called")
        self.assertEqual(spec_problems(spec, self.task), [])
        self.assertEqual(spec.corpus_sha256, self.ctx.corpus_sha256)
        self.assertEqual(spec.limits, self.limits)
        self.assertIn(self.task.question, spec.question)
        self.assertEqual(spec.tools is not None, self._needs_tools(adapter), "TrialSpec.tools is set exactly when needs_tools")

    def test_gold_never_reaches_the_transcript(self) -> None:
        """RULE: nothing the benchmark keeps secret (the ground-truth answer, the required facts, the category, the task
        id outside trial_id) shows up in the answer, steps, citations or error of a trial. The suite's task carries random
        nonces as gold, so one appearing means the adapter got gold from somewhere it must not (a global, a file next to
        the corpus, the harness's own objects)."""
        adapter = self._new("ok")
        tr = self._run(adapter).transcript
        self.assertEqual(transcript_gold_problems(tr, self.task), [])

    # =========================================================================================================
    # 4. Secrets
    # =========================================================================================================
    def test_secret_in_environment_never_leaks(self) -> None:
        """RULE: a secret present in os.environ (a random sentinel here, standing for a loaded .env) appears nowhere an
        adapter controls: not in any transcript (ok or failed), not in card(), not in the manifest written for this
        adapter. (The manifest is built with harness.manifest.build_manifest from the card, the corpus/tools hashes
        and run arguments; env var NAMES, never values, are recorded.)"""
        adapter = self._new("ok")
        self._run(adapter)  # _check_every_trial scans the ok transcript
        card = adapter.card()
        self.assertNotIn(self.secret, json.dumps(card.to_dict(), default=str), "the secret is in card()")
        tasks_path = Path(self._tmp.name) / "tasks.jsonl"
        tasks_path.write_text(self.task.model_dump_json() + "\n", encoding="utf-8")
        manifest = build_manifest(
            adapter_name=card.name, card=card, corpus_path=self.corpus_path, tasks_path=tasks_path, trials=1,
            limits=self.limits, run_args={"adapter": card.name}, env_names=[], tools=self.tools, n_tasks=1,
            root=Path(self._tmp.name),
        )
        self.assertNotIn(self.secret, json.dumps(manifest, default=str), "the secret is in the manifest")
        for idx, scenario in enumerate(("crash", "disconnect", "garbage"), start=2):  # error text must not echo secrets
            try:
                failing = self._new(scenario)
            except unittest.SkipTest:
                continue
            self._run(failing, trial_idx=idx)

    # =========================================================================================================
    # 5. Failures are recorded, never raised
    # =========================================================================================================
    def _failed_trial(self, scenario: str, *, partial: bool) -> TrialRun:
        adapter = self._new(scenario)
        run = self._run(adapter)
        tr = run.transcript
        self.assertNotEqual(tr.status, "ok", f"the {scenario} scenario was recorded as a successful trial")
        self.assertTrue(tr.error)
        self.assertEqual(tr.final_answer, "", "a failed trial must not carry a final answer")
        self.assertNotIn(self.secret, tr.error)
        if partial:
            self._assert_partial_steps_kept(run, scenario)
        return run

    def test_crash_is_recorded_not_raised(self) -> None:
        """RULE: an unexpected exception inside the backend after at least one step ends as a non-ok trial (never an
        exception out of run_trial_v2), the steps recorded before it are kept, and the error text contains no secret."""
        self._failed_trial("crash", partial=True)

    def test_disconnect_is_recorded_not_raised(self) -> None:
        """RULE: a connection dropped mid-trial is handled like a crash: non-ok status, error text without secrets,
        earlier steps kept. (An adapter that maps it to a TrialFailure status is fine.)"""
        self._failed_trial("disconnect", partial=True)

    def test_garbage_output_is_a_failed_trial(self) -> None:
        """RULE: malformed backend output (invalid JSON arguments, an object that is not an AgentOutput) never yields a
        successful trial and never raises out of run_trial_v2."""
        self._failed_trial("garbage", partial=False)

    def test_empty_answer_never_passes(self) -> None:
        """RULE (choice documented): an empty answer from the backend must not count as an answer. Accepted outcomes:
        a non-ok status (preferred), or status ok with a BLANK final_answer that the deterministic grader fails
        (format_valid False). Only an adapter that sets empty_answer_may_be_ok = True (it documents a fallback answer)
        may end ok with a non-blank answer."""
        adapter = self._new("empty_answer")
        tr = self._run(adapter).transcript
        if tr.status != "ok":
            self.assertTrue(tr.error)
            return
        if self.empty_answer_may_be_ok and tr.final_answer.strip():
            return
        self.assertEqual(
            tr.final_answer.strip(), "",
            "the backend gave an empty answer but the trial is ok with a non-blank answer (set empty_answer_may_be_ok if intended)",
        )
        grade = grade_deterministic(self.task, tr, Budgets())
        self.assertFalse(grade.format_valid, "an empty answer must fail the deterministic format check")

    def test_refusal_is_recorded_as_refused(self) -> None:
        """RULE (optional scenario): a backend refusal ends with status "refused" (raise TrialFailure("refused", ...)),
        with an error message and no final answer. Skip the scenario if the backend cannot refuse."""
        adapter = self._new("refuse")
        tr = self._run(adapter).transcript
        self.assertEqual(tr.status, "refused", f"{tr.status}: {tr.error}")
        self.assertEqual(tr.final_answer, "")

    # =========================================================================================================
    # 6. Hang
    # =========================================================================================================
    def test_hang_times_out_and_is_frozen_out(self) -> None:
        """RULE: a backend that never answers ends with status "timeout" within timeout + grace; the steps recorded so
        far are kept; the harness is not wedged (a second trial still runs while the first worker is stuck); and once the
        backend wakes up its abandoned worker can add NOTHING (no steps, notes or usage reach the recorder, which the
        harness froze) and stops soon after."""
        adapter = self._new("hang")
        t0 = time.perf_counter()
        run = self._run(adapter, limits=Limits(timeout_s=self.hang_timeout_s))
        elapsed = time.perf_counter() - t0
        tr = run.transcript
        self.assertEqual(tr.status, "timeout", f"{tr.status}: {tr.error}")
        self.assertLessEqual(elapsed, self.hang_timeout_s + self.grace_s + 1.5, "the trial outlived timeout + grace")
        self.assertGreaterEqual(elapsed, self.hang_timeout_s * 0.5, "timed out long before the deadline")
        self._assert_partial_steps_kept(run, "hang")
        rec = run.rec
        self.assertIsNotNone(rec)
        self.assertTrue(rec.frozen, "the harness did not freeze the recorder")

        def state() -> Any:
            return (
                [(s.step, s.type, s.tool, s.content) for s in rec.snapshot_steps()],
                list(rec.notes),
                dataclasses.astuple(rec.usage),
            )

        before = state()
        # the harness must still work while the abandoned worker is stuck
        second = self._run(self._new("ok"), trial_idx=2)
        self.assertEqual(second.transcript.status, "ok", "a hung trial broke the next trial")

        self.release.set()  # the backend wakes up now
        for t in list(self._abandoned):
            t.join(5.0)
        alive = [t.name for t in self._abandoned if t.is_alive()]
        self.assertEqual(alive, [], "an abandoned worker kept running 5s after its backend returned (stop when rec.frozen)")
        self.assertEqual(state(), before, "the abandoned worker wrote to the recorder after the timeout (steps, notes or usage)")

    # =========================================================================================================
    # 7. Usage
    # =========================================================================================================
    def test_usage_missing_is_none_never_zero(self) -> None:
        """RULE: when the backend reports no token usage the transcript says so: Metrics.tokens is None (never 0, never
        a partial sum), input/output tokens are None and usage_source is "unreported". The trial itself is still ok."""
        adapter = self._new("usage_missing")
        tr = self._run(adapter).transcript
        m = tr.metrics
        self.assertEqual(tr.status, "ok", f"{tr.status}: {tr.error}")
        self.assertIsNone(m.tokens, f"tokens is {m.tokens!r}; unreported usage must stay None")
        self.assertIsNone(m.input_tokens)
        self.assertIsNone(m.output_tokens)
        self.assertEqual(m.usage_source, "unreported")

    def test_usage_missing_budget_semantics(self) -> None:
        """RULE (aggregate level): a token budget does not flag a trial whose usage is unreported (unknown is not over
        budget), and budget_notes says the budget was not enforced."""
        adapter = self._new("usage_missing")
        tr = self._run(adapter).transcript
        budgets = Budgets(max_tokens=1000)
        self.assertEqual(check_budgets(tr, budgets), [], "unreported tokens were flagged as a budget violation")
        notes = budget_notes(tr, budgets)
        self.assertTrue(any("unreported" in n for n in notes), f"budget_notes did not report it: {notes}")

    # =========================================================================================================
    # 8. Limits
    # =========================================================================================================
    def _capped(self, scenario: str, limits: Limits) -> TrialRun:
        if not self.supports_limits:
            self.skipTest("adapter does not enforce turn/token caps (supports_limits = False)")
        run = self._run(self._new(scenario), limits=limits)
        tr = run.transcript
        self.assertEqual(tr.status, "budget_exceeded", f"{tr.status}: {tr.error}")
        self._assert_partial_steps_kept(run, scenario)
        return run

    def test_turn_cap_ends_as_budget_exceeded(self) -> None:
        """RULE (adapters with supports_limits): Limits.max_turns ends a trial that never finishes as
        "budget_exceeded", the model was not called more often than allowed, and the partial steps are kept."""
        run = self._capped("turn_cap", Limits(timeout_s=self.timeout_s, max_turns=self.turn_cap))
        self.assertLessEqual(run.transcript.metrics.n_turns, self.turn_cap)

    def test_token_cap_ends_as_budget_exceeded(self) -> None:
        """RULE (adapters with supports_limits): Limits.max_total_tokens ends a trial whose usage passes it as
        "budget_exceeded" with the partial steps kept."""
        self._capped("token_cap", Limits(timeout_s=self.timeout_s, max_total_tokens=self.token_cap))

    # =========================================================================================================
    # 9. Concurrency and isolation
    # =========================================================================================================
    @staticmethod
    def _shape(tr: Transcript) -> Any:
        return (tr.status, [(s.type, s.tool) for s in tr.steps], tr.metrics.tokens, tr.metrics.n_turns, tr.metrics.n_toolcalls)

    def test_back_to_back_trials_share_no_state(self) -> None:
        """RULE: two trials of the same adapter instance, one after the other, are independent: different trial ids,
        steps numbered from 1 in each, each trial's tool events belong to its own session, nothing carries over (the
        second trial's usage is not the first's plus its own; with deterministic_backend the two have the same shape)."""
        adapter = self._new("ok")
        a = self._run(adapter, trial_idx=1)
        b = self._run(adapter, trial_idx=2)
        ta, tb = a.transcript, b.transcript
        self.assertEqual((ta.status, tb.status), ("ok", "ok"), f"{ta.error} / {tb.error}")
        self.assertNotEqual(ta.trial_id, tb.trial_id)
        self.assertIsNot(a.rec, b.rec, "the same TrialRecorder was handed to two trials")
        for tr in (ta, tb):
            self.assertEqual([s.step for s in tr.steps], list(range(1, len(tr.steps) + 1)))
        for run in (a, b):
            for session in self.tools.sessions_for(run.trial_id):
                self.assertTrue(all(ev.trial_id == run.trial_id for ev in session.events()))
        if self.deterministic_backend:
            self.assertEqual(self._shape(ta), self._shape(tb), "two identical trials differ: state leaked between them")

    def test_parallel_instances_share_no_state(self) -> None:
        """RULE: two adapter instances running trials in two threads at once share nothing: distinct trial ids, each
        transcript holds only its own steps, each trial's tool events belong to its own session, and each recorder was
        used by one trial only."""
        tasks = [
            self._task("a", "Why is the staging deployment blocked?"),
            self._task("b", "What does the Q4 API rollout plan require before rollout?"),
        ]
        adapters = [self._new("ok"), self._new("ok")]
        barrier = threading.Barrier(2)
        results: List[Optional[TrialRun]] = [None, None]
        errors: List[Optional[BaseException]] = [None, None]

        def work(i: int) -> None:
            try:
                barrier.wait(10)
                results[i] = self._execute(adapters[i], task=tasks[i])
            except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
                errors[i] = e

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        for e in errors:
            if e is not None:
                raise e
        runs = [r for r in results if r is not None]
        self.assertEqual(len(runs), 2, "a parallel trial did not finish")
        for run in runs:
            self._check_every_trial(run)
            tr = run.transcript
            self.assertEqual(tr.status, "ok", f"{tr.status}: {tr.error}")
            self.assertEqual(tr.task_id, run.task.task_id)
            self.assertEqual([s.step for s in tr.steps], list(range(1, len(tr.steps) + 1)))
            self.assertEqual(len(run.spy.runs), 1)
            self.assertEqual(run.spec.trial_id, run.trial_id)
            for session in self.tools.sessions_for(run.trial_id):
                self.assertTrue(all(ev.trial_id == run.trial_id for ev in session.events()))
            declared = getattr(run.spy, "trace_source", "agent_reported")
            if declared == "harness_observed":
                self.assertEqual(tr.trace_source, "harness_observed", "records of parallel trials got mixed")
        self.assertNotEqual(runs[0].transcript.trial_id, runs[1].transcript.trial_id)
        self.assertIsNot(runs[0].rec, runs[1].rec)

    # =========================================================================================================
    # 10. Tool isolation
    # =========================================================================================================
    def test_tool_session_is_closed_after_the_trial(self) -> None:
        """RULE (adapters that need tools): the harness opens exactly one tool session per trial, the adapter uses only
        that one (it never opens its own: calls outside it are not in the benchmark's log), and the session is closed
        when the trial ends, so a later call raises ToolSessionClosed. Also holds after a crash."""
        adapter = self._new("ok")
        if not self._wants_tools(adapter):
            self.skipTest("adapter does not use the benchmark's tools (expects_tools is False)")
        run = self._run(adapter)  # _check_sessions: one session per trial, all closed
        self.assertEqual(len(self.tools.sessions_for(run.trial_id)), 1)
        try:
            crashing = self._new("crash")
        except unittest.SkipTest:
            return
        self._run(crashing, trial_idx=2)

    def test_tool_calls_stay_inside_the_allowlist(self) -> None:
        """RULE (adapters that need tools): every call in the benchmark's tool log names an allowlisted tool: search,
        read, or a tool the adapter declares in card().tools."""
        adapter = self._new("uses_tools")
        if not self._wants_tools(adapter):
            self.skipTest("adapter does not use the benchmark's tools (expects_tools is False)")
        run = self._run(adapter)
        allowed = {"search", "read"} | set(adapter.card().tools)
        used = {ev.tool for s in self.tools.sessions_for(run.trial_id) for ev in s.events()}
        self.assertTrue(used, "no tool call was logged")
        self.assertLessEqual(used, allowed, f"calls to tools outside the allowlist: {sorted(used - allowed)}")

    def test_tool_less_adapter_gets_no_tools(self) -> None:
        """RULE (adapters that bring their own tools): when needs_tools is not True the harness hands over
        TrialSpec.tools = None and opens no tool session, so the agent's own retrieval is not mistaken for ours."""
        adapter = self._new("ok")
        if self._wants_tools(adapter):
            self.skipTest("adapter uses the benchmark's tools")
        run = self._run(adapter)
        self.assertIsNone(run.spec.tools)
        self.assertEqual(self.tools.opened(), [])
