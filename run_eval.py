#!/usr/bin/env python3
"""Evaluation Harness CLI (adapter contract v2).

    python run_eval.py run   --adapter crew --suite v1 --trials 3 --output-dir results/crew_v1   # agent phase only
    python run_eval.py grade --run-dir results/crew_v1 --judge llm                                # grading phase only
    python run_eval.py both  --adapter crew --suite v1 --trials 3 --judge llm                     # run, then grade

The first argument may be left out: ``python run_eval.py --target crew --suite v1 --judge llm`` means ``both``, as before.

* ``run`` feeds each task to the system under test k times through the trial runner (timeouts, crashes and refusals are
  recorded as a status, never dropped), saves each trial as it ends, and finishes with ONE file, ``run.json`` (the manifest
  and every trial). It never reads judge credentials. For ``--model <provider>:<model>`` the model client's credentials come ONLY from ``.env.agent``.
* ``grade`` reads a run directory (``run.json``; also old ones with per-trial ``transcripts/`` and no manifest), runs the
  graders and writes ``scores.jsonl`` and ``summary.json`` beside it (grades are never inside ``run.json``). Judge credentials are read only here, from ``.env`` through an allowlist.
* ``both`` runs, then grades the transcripts it just wrote; judge credentials are read after the run has finished.
  A timed-out trial's worker thread cannot be killed. If one is still alive when the run ends and ``--judge llm`` was
  asked for, ``both`` does NOT read judge credentials in this process: it keeps the transcripts and manifest, prints the
  exact ``grade`` command to run in a fresh process and exits 5.

Use ``--validate-only`` to lint the data files without running anything. Exit codes: 0 ok, 2 bad data / arguments /
credentials, 3 an adapter that is not implemented or cannot be set up, 4 every trial failed, 5 ``both`` stopped before
grading because an abandoned worker thread is still alive (grade in a fresh process).

The corpus an adapter sees is a private copy (``corpus.jsonl`` alone in a temp directory, same bytes), never the data
directory, so an in-process adapter has no tasks file (the gold answers) next to the path it is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from adapters import registry
from adapters.contract import Limits, RunContext, TrialFailure
from corpus_tools.budget import DEFAULT_MAX_TOOL_CALLS, normalize_cap
from grading.deterministic import Budgets, grade_deterministic
from grading import selftest
from grading.gold_check import check_gold, format_report
from grading.outcome import (  # noqa: F401 (FACT_COVERAGE_PASS re-exported)
    DEFAULT_GROUNDING_GATE, FACT_COVERAGE_PASS, GROUNDING_GATES, decide_outcome, decide_pass, score_of,
)
from grading.llm_judge import (
    ABSTENTION_HEADLINE_SHA256,
    DEFAULT_ANTHROPIC_JUDGE_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_SONNET_JUDGE_MODEL,
    JUDGE_PROMPTS_SHA256,
    JUDGE_SPEC_VERSION,
    JudgeClient,
    build_judge_client,
    grade_llm,
)
from harness.envfile import AGENT_HTTP_VARS, AGENT_MODEL_VARS, JUDGE_VARS, EnvFileError, read_allowlisted
from harness.formats import sanitize_obj
from harness import pricing, runfile
from harness.manifest import build_manifest, sha256_file, write_manifest
from harness.runner import failed_transcript, redact_text, run_trial_v2
from schemas import (
    DeterministicGrade,
    LLMGrade,
    CorpusDocument,
    Task,
    Transcript,
    TrialScore,
    load_jsonl,
)

ROOT = Path(__file__).resolve().parent
SUBCOMMANDS = ("run", "grade", "both", "judge-selftest", "check-gold", "compare")
DEFAULT_TIMEOUT_S = 900.0
TURNS_BEYOND_TOOL_CAP = 10  # model turns allowed beyond the tool-call cap when --max-turns is not given
EXIT_ABANDONED_WORKER = 5
EXIT_SELFTEST_MARKS_NOT_MET = 6
EXIT_GOLD_CHECK_FAILED = 7
MAX_CONCURRENCY = 32  # threads are cheap, but beyond this a provider's rate limit is the only thing you would learn
# The error of a trial for which `grade` found no transcript although the manifest says it should exist.
MISSING_TRIAL_ERROR = "no transcript for this trial (run incomplete)"

GRADER_SPEC = "grading_spec v1"
GRADER_STAGE = "2: code-decided correctness, outcomes and scores, judge v1 (Sonnet) with a 20% gpt-5-mini audit"
DEFAULT_JUDGE_PROVIDER = "azure-anthropic"
DEFAULT_AUDIT_FRACTION = 0.2
DEFAULT_AUDIT_PROVIDER = "azure"
_DEFAULT_MODEL = {"azure": DEFAULT_JUDGE_MODEL, "azure-anthropic": DEFAULT_SONNET_JUDGE_MODEL, "anthropic": DEFAULT_ANTHROPIC_JUDGE_MODEL}


class UsageError(Exception):
    """Bad data, arguments or credentials: exit code 2."""


class SetupError(Exception):
    """The system under test cannot run (not implemented, cannot be set up): exit code 3."""


# --------------------------------------------------------------------------- #
# Data loading / validation
# --------------------------------------------------------------------------- #
def load_data(data_dir: Path, tasks_path: Optional[Path] = None) -> tuple[Path, List[CorpusDocument], List[Task]]:
    """The documents are ``data_dir/corpus.jsonl``; the tasks are ``tasks_path`` (``--tasks``) or, by default, ``data_dir/tasks.jsonl``."""
    corpus_path = data_dir / "corpus.jsonl"
    corpus = load_jsonl(corpus_path, CorpusDocument)
    tasks = load_jsonl(tasks_path or data_dir / "tasks.jsonl", Task)
    return corpus_path, corpus, tasks


def lint_data(corpus: List[CorpusDocument], tasks: List[Task]) -> List[str]:
    """Cross-file checks the per-row schemas can't do."""
    problems: List[str] = []
    ids = [d.doc_id for d in corpus]
    for dup in {i for i in ids if ids.count(i) > 1}:
        problems.append(f"duplicate doc_id {dup!r} in corpus")
    task_ids = [t.task_id for t in tasks]
    for dup in {i for i in task_ids if task_ids.count(i) > 1}:
        problems.append(f"duplicate task_id {dup!r}")
    known = set(ids)
    for t in tasks:
        for d in t.gold_doc_ids:
            if d not in known:
                problems.append(f"{t.task_id}: gold_doc_id {d!r} not in corpus")
        for d in t.hidden_doc_ids:
            if d not in known:
                problems.append(f"{t.task_id}: hidden_doc_id {d!r} not in corpus")
    return problems


def check_hiding_supported(adapter: Any, tasks: List[Task]) -> None:
    """Tasks with ``hidden_doc_ids`` can only be run by a system that reads the corpus through the benchmark's own tools (where the
    hiding is enforced) or that reads nothing (closed book). A system with its own copy of the corpus (Crew's mock Atlas, an HTTP
    agent run with --no-bench-tools) would see the hidden documents, and its result would mean nothing: refuse, never run silently."""
    twins = [t.task_id for t in tasks if t.hidden_doc_ids]
    if not twins:
        return
    if getattr(adapter, "needs_tools", False) or getattr(adapter, "use_tools", True) is False or getattr(adapter, "supports_hiding", False):
        return
    raise UsageError(f"{len(twins)} task(s) hide documents from the agent's tools (for example {twins[0]}), but this system reads the "
                     "corpus on its own, so the hiding cannot be enforced. Run it on the tasks without hidden documents, or use a "
                     "system that works through the benchmark's search/read tools (--model, or --http-agent without --no-bench-tools) or "
                     "that supports hiding (Crew)")


def _load_checked(data_dir: Path, tasks_path: Optional[Path] = None) -> tuple[Path, List[CorpusDocument], List[Task]]:
    try:
        corpus_path, corpus, tasks = load_data(data_dir, tasks_path)
    except (OSError, ValueError) as e:
        raise UsageError(f"Cannot load data from {data_dir}: {e}") from e
    problems = lint_data(corpus, tasks)
    if problems:
        raise UsageError("Data problems:\n  " + "\n  ".join(problems))
    return corpus_path, corpus, tasks


# --------------------------------------------------------------------------- #
# Scoring + aggregation
# --------------------------------------------------------------------------- #
def audit_selected(trial_id: str, fraction: float) -> bool:
    """Is this trial in the audit sample? Fixed by a hash of the trial id, so a re-grade audits the same trials."""
    if fraction <= 0:
        return False
    return int(hashlib.sha256(f"audit-v1|{trial_id}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def _run_audit(audit: JudgeClient, task: Task, transcript: Transcript, corpus_by_id: Dict[str, CorpusDocument],
               det: DeterministicGrade, outcome: Optional[str], llm: LLMGrade, value_only: bool = False,
               abstention_headline: bool = False) -> Dict[str, Any]:
    """Re-judge with the audit judge and compare. Never changes the score; an audit failure is recorded, not raised."""
    model = getattr(audit, "model", None)
    try:
        alt = grade_llm(audit, task, transcript, corpus_by_id, det, value_only, abstention_headline)
    except Exception as e:  # noqa: BLE001
        return {"model": model, "error": type(e).__name__}
    alt_outcome = decide_outcome(task, det, alt)
    both_grounded = llm.grounded is not None and alt.grounded is not None
    return {"model": model, "outcome": alt_outcome, "grounded": alt.grounded, "agree_outcome": alt_outcome == outcome,
            "agree_grounded": (alt.grounded == llm.grounded) if both_grounded else None, "usage": alt.judge_usage}


def score_trial(
    task: Task,
    transcript: Transcript,
    corpus_by_id: Dict[str, CorpusDocument],
    budgets: Budgets,
    judge: Optional[JudgeClient],
    price: Optional[pricing.ModelPrice] = None,
    audit: Optional[JudgeClient] = None,
    audit_fraction: float = 0.0,
    grounding_gate: str = DEFAULT_GROUNDING_GATE,
    value_only: bool = False,
    abstention_headline: bool = False,
) -> TrialScore:
    cost = pricing.trial_cost(price, transcript.metrics)  # what the trial used, whatever its outcome; None = unknown
    # A trial that did not run to a normal end (timeout, crash, refusal, budget, setup) is a failed trial, never dropped.
    if transcript.status != "ok" or transcript.error:
        return TrialScore(
            cost_inr=cost,
            trial_id=transcript.trial_id,
            task_id=task.task_id,
            category=task.category,
            passed=False,
            passed_strict=False,
            outcome="budget_exceeded" if transcript.status == "budget_exceeded" else "error",   # its own outcome, never an 'error'
            error=transcript.error or f"trial status: {transcript.status}",
            status=transcript.status,
        )

    det = grade_deterministic(task, transcript, budgets)
    llm = None
    err = None
    if judge is not None:
        try:
            llm = grade_llm(judge, task, transcript, corpus_by_id, det, value_only, abstention_headline)
        except Exception as e:
            err = f"judge failed: {type(e).__name__}: {e}"

    # Outcome and pass (grading spec v1, grading/outcome.py): code decides what it can; a judge decides the rest. Without a
    # judge whatever needs one stays undetermined (None): there is no "passed" number then. A judge failure is never a pass.
    outcome = decide_outcome(task, det, llm)
    passed = decide_pass(task, outcome, det, llm, grounding_gate)
    strict = decide_pass(task, outcome, det, llm, "strict")  # always computed: the strict pass is reported beside the headline one
    if err is not None:
        passed = strict = False
    elif judge is not None:
        passed = False if passed is None else passed  # a judge ran but did not establish the verdict: not a pass
        strict = False if strict is None else strict
    audit_info = None
    if audit is not None and llm is not None and err is None and audit_selected(transcript.trial_id, audit_fraction):
        audit_info = _run_audit(audit, task, transcript, corpus_by_id, det, outcome, llm, value_only, abstention_headline)
    return TrialScore(
        audit=audit_info,
        trial_id=transcript.trial_id,
        task_id=task.task_id,
        category=task.category,
        passed=passed,
        passed_strict=strict,
        outcome=outcome,
        deterministic=det,
        llm=llm,
        error=err,
        status=transcript.status,
        cost_inr=cost,
    )


def _mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def aggregate(
    scores: List[TrialScore], transcripts: Dict[str, Transcript], trials: int, wrong_penalty: float = 1.0
) -> dict:
    """Metrics overall and per category. Every pre-v2 key is kept; v2 adds:

    * ``status_counts``: trials per status (``ok``, ``timeout``, ``crashed`` ...); they sum to ``n_trials``. A trial whose
      transcript is missing from an incomplete run counts as ``crashed`` here and in ``n_missing_trials``;
    * ``n_missing_trials``: how many of the trials have no transcript at all (``grade`` found the run incomplete);
    * ``n_tool_cap_reached``: trials in which a tool call was refused for being over the shared tool-call cap and the system was told
      to answer (corpus_tools/budget.py). Reported beside correctness, never instead of it: the answer is graded like any other;
    * ``n_valid_trials``: trials that ran to completion (status ok) and were graded without error;
    * ``pass@k_valid_only`` / ``pass^k_valid_only``: like ``pass@k`` / ``pass^k`` but over valid trials only; a task with
      no valid trial is left out of the denominator (``None`` if no task has one);
    * ``retrieval_recall``: mean share of gold docs the agent OPENED via ``read`` (harness-observed), over trials that have it;
    * ``surfaced_recall``: the looser companion, mean share of gold docs that merely appeared in any tool result, over
      trials that have it;
    * ``cost_inr_total`` / ``cost_inr_avg_per_trial`` / ``n_cost_known`` / ``n_cost_unknown``: estimated cost from tokens and the
      price table; trials whose cost cannot be worked out are counted in ``n_cost_unknown`` and left out of the sums;
    * ``cost_inr_per_pass``: the cost of the trials with a known cost divided by how many of them passed (the money spent per correct
      answer; failed trials count in the cost, so a system that burns its budget on a failure pays for it); None when no cost is
      known, nothing passed, or a pass is undetermined (no judge). ``cost_inr_share_on_failed``: the share of that cost spent on
      trials that did not pass (0 to 1; None under the same conditions). Both are estimates (price table, uncached rates unless the
      run reported cache reads);
    * ``avg_tokens`` is over the trials that REPORTED tokens (``None`` entries are excluded, never counted as 0);
      ``n_token_reports`` says how many that is;
    * ``outcome_counts`` and the rates built from them (grading spec v1): ``correct_rate``, ``incorrect_rate``,
      ``not_attempted_rate``, ``error_rate`` over answerable trials (errors included, so failing never looks better),
      ``correct_given_attempted``, ``hallucinated_rate`` over unanswerable trials, ``truthfulness`` (mean score: +1 correct or
      valid abstention, 0 not attempted or error, -``wrong_penalty`` incorrect or hallucinated), ``grounded_rate``,
      ``decided_by_code_share`` and ``n_outcome_undetermined`` (needs a judge that did not run);
    * ``pass@k`` / ``pass^k`` are None when some trial's pass is undetermined (no judge): there is no "passed" without one;
    * ``pass_strict@k`` / ``pass_strict^k``: the same with grounding as a strict gate; the headline pass uses ``--grounding-gate``
      (default ``none``: a side remark does not fail a correct answer).
    """
    by_task: Dict[str, List[TrialScore]] = defaultdict(list)
    for s in scores:
        by_task[s.task_id].append(s)

    def block(task_ids: List[str]) -> dict:
        rows = [s for t in task_ids for s in by_task[t]]
        dets = [s.deterministic for s in rows if s.deterministic]
        llms = [s.llm for s in rows if s.llm and s.llm.fact_coverage is not None]
        # Abstention metrics (need the LLM judge; None otherwise):
        #   abstention_valid_rate: of trials on should_abstain tasks, share that correctly abstained
        #     (1 - this = hallucination rate on unanswerable questions).
        #   wrong_abstention_rate: of trials on answerable tasks, share that wrongly declined to answer.
        abst_valid = [float(s.llm.abstention_valid) for s in rows
                      if s.llm and s.llm.abstention_valid is not None]
        wrong_abst = [float(s.llm.abstained) for s in rows
                      if s.llm and s.llm.abstained is not None]
        tr = [transcripts[s.trial_id] for s in rows]
        token_reports = [t.metrics.tokens for t in tr if t.metrics.tokens is not None]
        valid = {
            t: [s for s in by_task[t] if transcripts[s.trial_id].status == "ok" and not s.error] for t in task_ids
        }
        valid_tasks = [t for t in task_ids if valid[t]]
        costs = [s.cost_inr for s in rows if s.cost_inr is not None]
        costed = [s for s in rows if s.cost_inr is not None]
        passes_known = bool(costed) and all(s.passed is not None for s in costed)
        n_passed_costed = sum(1 for s in costed if s.passed)
        # --- outcomes (grading/outcome.py) ---
        ans = [s for s in rows if s.category != "abstention"]
        unans = [s for s in rows if s.category == "abstention"]
        ans_n = Counter(s.outcome for s in ans if s.outcome)
        n_ans = sum(ans_n.values())
        n_unans = sum(1 for s in unans if s.outcome)
        attempted = ans_n["correct"] + ans_n["incorrect"]
        scored = [score_of(s.outcome, wrong_penalty) for s in rows if s.outcome]
        graded_ans = [s for s in ans if s.outcome and s.outcome not in ("error", "budget_exceeded")]
        coded = sum(1 for s in graded_ans if s.deterministic and s.deterministic.answer_check in ("correct", "incorrect"))
        grounded = [float(s.llm.grounded) for s in rows if s.llm and s.llm.grounded is not None]
        # a pass rate exists only when every trial's pass is decided (a judge ran); valid-only: over its own trials
        pass_known = all(s.passed is not None for s in rows)
        strict_known = all(s.passed_strict is not None for s in rows)
        valid_known = all(s.passed is not None for t in valid_tasks for s in valid[t])
        return {
            "n_tasks": len(task_ids),
            "n_trials": len(rows),
            f"pass@{trials}": _mean([float(any(s.passed for s in by_task[t])) for t in task_ids]) if pass_known else None,
            f"pass^{trials}": _mean([float(all(s.passed for s in by_task[t])) for t in task_ids]) if pass_known else None,
            "n_pass_undetermined": sum(1 for s in rows if s.passed is None),
            # the same pass with grounding as a strict gate (an unsupported or contradicted claim fails a correct answer)
            f"pass_strict@{trials}": _mean([float(any(s.passed_strict for s in by_task[t])) for t in task_ids]) if strict_known else None,
            f"pass_strict^{trials}": _mean([float(all(s.passed_strict for s in by_task[t])) for t in task_ids]) if strict_known else None,
            "outcome_counts": dict(sorted(Counter(s.outcome for s in rows if s.outcome).items())),
            "n_outcome_undetermined": sum(1 for s in rows if s.outcome is None),
            "correct_rate": ans_n["correct"] / n_ans if n_ans else None,
            "incorrect_rate": ans_n["incorrect"] / n_ans if n_ans else None,
            "not_attempted_rate": ans_n["not_attempted"] / n_ans if n_ans else None,
            "error_rate": ans_n["error"] / n_ans if n_ans else None,
            # trials that ran into the token or turn limit, over ALL trials (answerable and unanswerable): its own column, never an
            # incorrect, a hallucinated or an error, so a system that searches until it runs out of budget is visible as that
            "n_budget_exceeded": sum(1 for s in rows if s.outcome == "budget_exceeded"),
            "budget_exceeded_rate": (sum(1 for s in rows if s.outcome == "budget_exceeded") / len(rows)) if rows else None,
            "correct_given_attempted": ans_n["correct"] / attempted if attempted else None,
            "hallucinated_rate": (sum(1 for s in unans if s.outcome == "hallucinated") / n_unans) if n_unans else None,
            "truthfulness": _mean(scored),
            "grounded_rate": _mean(grounded),
            "decided_by_code_share": coded / len(graded_ans) if graded_ans else None,
            # Citations are scored on answerable tasks only (n/a for abstention tasks).
            "citation_recall": _mean([d.citation_recall for d in dets if d.citation_recall is not None]),
            "citation_precision": _mean([d.citation_precision for d in dets if d.citation_precision is not None]),
            "retrieval_recall": _mean([d.retrieval_recall for d in dets if d.retrieval_recall is not None]),
            "surfaced_recall": _mean([d.surfaced_recall for d in dets if d.surfaced_recall is not None]),
            "abstention_valid_rate": _mean(abst_valid),
            "wrong_abstention_rate": _mean(wrong_abst),
            "fact_coverage": _mean([l.fact_coverage for l in llms]),
            "avg_tokens": _mean(token_reports),
            "n_token_reports": len(token_reports),
            # Estimated cost (INR) from tokens x the price table. Only trials whose cost could be worked out count; the
            # total is therefore partial when n_cost_unknown > 0, and None when no trial has a known cost (never 0).
            "cost_inr_total": round(sum(costs), 8) if costs else None,
            "cost_inr_avg_per_trial": round(_mean(costs), 8) if costs else None,
            "n_cost_known": len(costs),
            "n_cost_unknown": len(rows) - len(costs),
            "cost_inr_per_pass": round(sum(costs) / n_passed_costed, 8) if passes_known and n_passed_costed else None,
            "cost_inr_share_on_failed": (round(sum(s.cost_inr for s in costed if s.passed is False) / sum(costs), 8)
                                         if passes_known and sum(costs) > 0 else None),
            "avg_latency_ms": _mean([t.metrics.latency_ms for t in tr]),
            "errors": sum(1 for s in rows if s.error),
            "n_missing_trials": sum(1 for s in rows if s.error == MISSING_TRIAL_ERROR),
            "status_counts": dict(sorted(Counter(t.status for t in tr).items())),
            "n_tool_cap_reached": sum(1 for t in tr if t.metrics.tool_cap_reached),
            "n_valid_trials": sum(len(v) for v in valid.values()),
            f"pass@{trials}_valid_only": _mean([float(any(s.passed for s in valid[t])) for t in valid_tasks]) if valid_known else None,
            f"pass^{trials}_valid_only": _mean([float(all(s.passed for s in valid[t])) for t in valid_tasks]) if valid_known else None,
        }

    categories: Dict[str, List[str]] = defaultdict(list)
    for t, rows in by_task.items():
        categories[rows[0].category].append(t)

    return {
        "overall": block(list(by_task)),
        "by_category": {c: block(ts) for c, ts in sorted(categories.items())},
    }


# --------------------------------------------------------------------------- #
# Phase 1: run
# --------------------------------------------------------------------------- #
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "run"


def _label(args: argparse.Namespace) -> str:
    return args.model or args.adapter or ("http-agent" if getattr(args, "http_agent", None) else "crew")


def _default_output_dir(args: argparse.Namespace) -> Path:
    label = _label(args)
    if getattr(args, "no_tools", False):  # a closed-book run must never land in the directory of the same model with tools
        label = f"{label}-closedbook-{getattr(args, 'no_tools_prompt', None) or 'guess'}"
    return ROOT / "results" / f"{_slug(label)}_{args.suite}"


def _open_corpus_tools(corpus_path: Path, actions: bool = False) -> Any:
    """The benchmark's own search/read tools over the corpus (lazy: the package may not be installed yet). ``actions``: also offer
    the ``propose_action`` tool (nothing is executed; see corpus_tools/actions.py)."""
    try:
        from corpus_tools.engine import CorpusEngine
    except ImportError as e:
        raise SetupError(f"this adapter needs the benchmark's corpus tools but corpus_tools is not available: {e}") from e
    return CorpusEngine.from_path(corpus_path, actions=True) if actions else CorpusEngine.from_path(corpus_path)


def _check_output_dir(output_dir: Path, overwrite: bool) -> List[Path]:
    """The earlier run already in ``output_dir``: its ``run.json`` and/or per-trial ``transcripts/*.json``. Refuses
    (UsageError) when there is one and ``overwrite`` is off. Deletes NOTHING: with ``--overwrite`` the caller removes
    them (``_remove_stale``) only when the first trial starts."""
    tdir = output_dir / runfile.JOURNAL_DIR
    stale = sorted(tdir.glob("*.json")) if tdir.is_dir() else []
    if (output_dir / runfile.RUN_FILE).is_file():
        stale.append(output_dir / runfile.RUN_FILE)
    if stale and not overwrite:
        what = f"{len(stale)} files" if len(stale) != 1 else "a run file"
        raise UsageError(
            f"{output_dir} already holds {what} from an earlier run (run.json or transcripts); grading would mix them "
            "with this one. Use a new --output-dir, or pass --overwrite to delete the old run's files first."
        )
    return stale


def _remove_stale(output_dir: Path, stale: List[Path]) -> None:
    """The old run's files, and its scores and summary (they describe a run that is about to go)."""
    for p in [*stale, output_dir / "scores.jsonl", output_dir / "summary.json"]:
        try:
            p.unlink()
        except FileNotFoundError:
            pass


DEFAULT_MAX_OUTPUT_TOKENS = 4096
_MODEL_ONLY_FLAGS = (("temperature", "--temperature"), ("max_output_tokens", "--max-output-tokens"),
                     ("reasoning_effort", "--reasoning-effort"))


def _check_model_flags(args: argparse.Namespace) -> None:
    """The sampling flags belong to ``--model``; with an adapter they would silently do nothing, so refuse them."""
    given = [flag for attr, flag in _MODEL_ONLY_FLAGS if getattr(args, attr, None) is not None]
    if given and not args.model:
        raise UsageError(f"{', '.join(given)} only apply to --model <provider>:<model>, not to an adapter or "
                         f"an HTTP agent ({_label(args)}); those choose their own settings")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        raise UsageError("--max-output-tokens must be at least 1")
    if getattr(args, "no_tools", False) and not args.model:
        raise UsageError("--no-tools only applies to --model <provider>:<model> (the closed-book run of a raw model); an adapter or "
                         "an HTTP agent chooses its own tools")
    if getattr(args, "prompt_caching", False) and not (args.model or "").startswith("anthropic:"):
        raise UsageError("--prompt-caching only applies to --model anthropic:<model> (OpenAI-compatible endpoints cache on their own)")
    if getattr(args, "no_tools_prompt", None) is not None and not getattr(args, "no_tools", False):
        raise UsageError("--no-tools-prompt only applies together with --no-tools")
    if getattr(args, "action_tools", False) and getattr(args, "no_tools", False):
        raise UsageError("--action-tools cannot be combined with --no-tools (a closed-book run has no tools at all)")


_HTTP_ONLY_FLAGS = (("no_bench_tools", "--no-bench-tools"), ("deny_external_corpus_access", "--deny-external-corpus-access"),
                    ("tool_server_host", "--tool-server-host"))


def _check_http_flags(args: argparse.Namespace) -> None:
    """The HTTP options belong to ``--http-agent``; without it they would silently do nothing, so refuse them."""
    given = [flag for attr, flag in _HTTP_ONLY_FLAGS if getattr(args, attr, False)]
    if given and not getattr(args, "http_agent", None):
        raise UsageError(f"{', '.join(given)} only apply to --http-agent URL")


def _announce_corpus_exposure(args: argparse.Namespace) -> None:
    """Never silent: say when corpus text will be served to an agent that is not on this machine."""
    if args.no_bench_tools:
        return
    from corpus_tools.server import is_loopback_host  # lazy

    import httpx

    host = httpx.URL(args.http_agent).host
    if not is_loopback_host(host):
        print(f"Note: corpus text will be served to the agent at {host} through the benchmark's search/read tools.")
        if not args.tool_server_host or is_loopback_host(args.tool_server_host):
            print("Note: the tool server listens on this machine only (127.0.0.1); a remote agent cannot reach it unless you "
                  "tunnel to it or pass --tool-server-host <an address the agent can reach>.")


def _sampling_params(args: argparse.Namespace) -> Any:
    from adapters.model_clients.base import SamplingParams  # lazy: only the --model path needs it

    return SamplingParams(
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens if args.max_output_tokens is not None else DEFAULT_MAX_OUTPUT_TOKENS,
        reasoning_effort=args.reasoning_effort,
    )


def _build_adapter(args: argparse.Namespace, corpus_path: Path) -> Tuple[Any, List[str], List[str]]:
    """(adapter, env variable names read, secret values to scrub from error messages)."""
    if args.model:
        try:
            env = read_allowlisted(args.agent_env_file, AGENT_MODEL_VARS)  # the only place agent credentials are read
        except EnvFileError as e:
            raise UsageError(str(e)) from None
        secrets = list(env.values())
        try:
            if getattr(args, "no_tools", False) and not getattr(args, "no_tools_prompt", None):
                args.no_tools_prompt = "guess"  # record the effective choice in the manifest, not "None"
            extra = ({"no_tools": True, "closed_book_prompt": args.no_tools_prompt}
                     if getattr(args, "no_tools", False) else {})  # the default path calls the builder exactly as before
            if getattr(args, "prompt_caching", False):
                extra["prompt_caching"] = True
            adapter = registry.build_model_adapter(
                args.model, env, corpus_path, max_turns=args.max_turns, params=_sampling_params(args), **extra)
        except (ValueError, RuntimeError, ImportError) as e:
            raise UsageError(f"Cannot build the model adapter for --model {args.model}: {redact_text(str(e), secrets)}") from e
        return adapter, sorted(env), secrets
    if getattr(args, "http_agent", None):
        try:
            env = read_allowlisted(args.agent_env_file, AGENT_HTTP_VARS)  # the only place the agent token is read
        except EnvFileError as e:
            raise UsageError(str(e)) from None
        secrets = list(env.values())
        try:
            adapter = registry.build_http_adapter(
                args.http_agent, env, provide_tools=not args.no_bench_tools,
                # The masked, reviewed corpus may be served to any agent: no flag is needed. --deny closes that door.
                allow_external_corpus_access=not args.deny_external_corpus_access,
                tool_server_host=args.tool_server_host or "127.0.0.1")
        except (ValueError, ImportError) as e:
            raise UsageError(f"Cannot build the HTTP agent adapter: {redact_text(str(e), secrets)}") from e
        _announce_corpus_exposure(args)
        return adapter, sorted(env), secrets
    try:
        return registry.load_adapter(args.adapter or "crew"), [], []
    except (ValueError, TypeError, ImportError) as e:
        raise UsageError(f"Cannot load adapter {args.adapter!r}: {e}") from e


def _jsonish_args(args: argparse.Namespace, keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: getattr(args, k, None) for k in keys}


@dataclass
class RunResult:
    rc: int
    output_dir: Optional[Path] = None
    abandoned_alive: List[threading.Thread] = field(default_factory=list)


def _write_transcript(path: Path, tr: Transcript) -> Transcript:
    """Write ``tr``; if it cannot be serialised, write (and return) a minimal crashed transcript instead."""
    try:
        text = tr.model_dump_json(indent=2)
        text.encode("utf-8")
    except Exception as e:  # noqa: BLE001
        tr = failed_transcript(
            tr.trial_id, tr.task_id, tr.agent_target, tr.model_version,
            f"transcript could not be serialised ({type(e).__name__}); the original was dropped", attempt=tr.attempt,
            latency_ms=tr.metrics.latency_ms, card_ref=tr.card_ref)
        text = tr.model_dump_json(indent=2)
    path.write_text(text, encoding="utf-8")
    return tr


def cmd_run(args: argparse.Namespace) -> int:
    return run_phase(args).rc


def run_phase(args: argparse.Namespace) -> RunResult:
    _check_model_flags(args)
    _check_http_flags(args)
    corpus_path, corpus, tasks = _load_checked(args.data_dir, getattr(args, "tasks", None))
    print(f"Loaded {len(corpus)} corpus docs and {len(tasks)} tasks from {args.data_dir}")
    if args.validate_only:
        print("Data OK.")
        return RunResult(0)

    if args.limit:
        tasks = tasks[: args.limit]
    output_dir = args.output_dir or _default_output_dir(args)
    stale = _check_output_dir(output_dir, args.overwrite)  # refuses, but deletes nothing yet

    if args.max_turns is None and normalize_cap(args.max_tool_calls):
        # the model-turn limit must not bind before the tool-call cap does (one call per turn would stop at 20 turns): leave room for
        # every allowed call plus the turns to answer. The value is recorded in the run's manifest like any other limit.
        args.max_turns = normalize_cap(args.max_tool_calls) + TURNS_BEYOND_TOOL_CAP
    adapter, env_names, secrets = _build_adapter(args, corpus_path)
    check_hiding_supported(adapter, tasks)
    abandoned: List[threading.Thread] = []
    # The adapter gets a private copy of the corpus alone in a temp directory (same bytes, same name), so an in-process
    # adapter never has the tasks file (the gold) next to the corpus path it is handed.
    stage = Path(tempfile.mkdtemp(prefix="oneclarity-corpus-"))
    try:
        staged = stage / "corpus.jsonl"
        shutil.copyfile(corpus_path, staged)
        want_actions = bool(getattr(args, "action_tools", False))
        if want_actions and not getattr(adapter, "needs_tools", False):
            raise UsageError("--action-tools offers the benchmark's propose_action tool, so it only applies to a --model run or an agent "
                             "that uses the benchmark's tools; Crew and other agents with their own tools propose actions their own way")
        tools = (_open_corpus_tools(staged, actions=True) if want_actions else _open_corpus_tools(staged)) \
            if getattr(adapter, "needs_tools", False) else None
        ctx = RunContext(corpus_path=str(staged), corpus_sha256=sha256_file(staged), tools=tools)
        timeout_s = args.timeout_s if args.timeout_s and args.timeout_s > 0 else None
        limits = Limits(timeout_s=timeout_s, max_turns=args.max_turns, max_total_tokens=args.max_total_tokens,
                        max_tool_calls=normalize_cap(args.max_tool_calls))
        try:
            adapter.prepare(ctx)
        except TrialFailure as e:
            raise SetupError(f"adapter setup failed ({e.status}): {redact_text(e.message, secrets)}") from e
        except NotImplementedError:
            raise
        except Exception as e:
            raise SetupError(f"adapter setup failed: {type(e).__name__}: {redact_text(str(e), secrets)}") from e

        card = adapter.card()
        # the cap that is really in force: the benchmark's own tool session enforces the requested one; a product that serves its own
        # tools (Crew's mock Atlas) enforces the one it was started with and reports it; anything else has none
        effective_cap = limits.max_tool_calls if getattr(adapter, "needs_tools", False) else getattr(adapter, "tool_call_cap", None)
        if effective_cap:
            note = "" if effective_cap == limits.max_tool_calls else f" (requested {limits.max_tool_calls}; this system's cap is set where it is started)"
            print(f"tool-call cap: {effective_cap}{note}")
        else:
            print("tool-call cap: none is enforced for this system")
        atlas_layer = getattr(adapter, "atlas_layer", None)
        print(f"atlas-like layer: {atlas_layer['version']} sha256 {atlas_layer['sha256'][:12]}" if atlas_layer else "atlas-like layer: none")
        manifest = build_manifest(
            adapter_name=card.name,
            card=card,
            corpus_path=corpus_path,  # the real data: the manifest records ITS hash (the staged copy has the same bytes)
            tasks_path=getattr(args, "tasks", None) or args.data_dir / "tasks.jsonl",
            trials=args.trials,
            limits=limits,
            run_args={
                **_jsonish_args(args, ("suite", "adapter", "model", "http_agent", "no_tools", "no_tools_prompt", "prompt_caching", "action_tools", "no_bench_tools", "deny_external_corpus_access", "tool_server_host", "concurrency", "limit", "timeout_s",
                                          "max_turns", "max_total_tokens", "max_tool_calls")),
                # the effective sampling settings of a --model run (None for adapters, which choose their own)
                "temperature": args.temperature,
                "max_output_tokens": (args.max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS) if args.model else None,
                "reasoning_effort": args.reasoning_effort,
                "tool_call_cap_effective": effective_cap,
                "atlas_layer": atlas_layer,
                "data_dir": args.data_dir,
                "agent_env_file": args.agent_env_file if (args.model or getattr(args, "http_agent", None)) else None,
            },
            env_names=env_names,
            tools=tools,
            n_tasks=len(tasks),
        )
        # Everything that can fail before the first trial has now been tried. Only now is the old run replaced.
        if stale:
            _remove_stale(output_dir, stale)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "transcripts").mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "manifest.json"
        write_manifest(manifest_path, manifest)

        workers = max(1, int(getattr(args, "concurrency", 1) or 1))
        print(f"Running {len(tasks)} tasks x {args.trials} trials against '{_label(args)}'"
              + (f", {workers} at a time" if workers > 1 else ""))
        counts: Counter = Counter()
        corpus_ids = frozenset(d.doc_id for d in corpus)
        lock = threading.Lock()  # counts, the console and the abort flag are shared by the worker threads
        stop = threading.Event()
        aborted: List[str] = []

        def one_trial(task: Task, i: int) -> None:
            if stop.is_set():  # a setup error elsewhere: the rest of the queue is not run
                return
            tr = run_trial_v2(adapter, task, i, ctx, limits, redact=secrets, corpus_ids=corpus_ids, abandoned=abandoned)
            tr = _write_transcript(output_dir / "transcripts" / f"{tr.trial_id}.json", tr)
            with lock:
                counts[tr.status] += 1
                print(f"  {tr.trial_id}: {tr.status}" + (f"  ({tr.error})" if tr.error else ""), flush=True)
                if tr.status == "setup_error" and not aborted:
                    aborted.append(f"{tr.trial_id}: {tr.error}")
                    stop.set()

        jobs = [(task, i) for task in tasks for i in range(1, args.trials + 1)]
        try:
            if workers == 1:
                for task, i in jobs:
                    one_trial(task, i)
                    if aborted:
                        break
            else:
                ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trial")
                try:
                    for fut in [ex.submit(one_trial, task, i) for task, i in jobs]:
                        fut.result()  # re-raises anything unexpected from a worker
                except BaseException:
                    stop.set()
                    ex.shutdown(wait=False, cancel_futures=True)  # Ctrl-C or a crash: queued trials are dropped
                    raise
                ex.shutdown(wait=True)
            if aborted:
                raise SetupError(aborted[0])
        finally:
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            manifest["status_counts"] = dict(sorted(counts.items()))
            write_manifest(manifest_path, manifest)
    finally:
        try:
            adapter.close()
        except Exception:
            pass
        shutil.rmtree(stage, ignore_errors=True)

    alive = [t for t in abandoned if t.is_alive()]
    total = sum(counts.values())
    record = output_dir / runfile.RUN_FILE
    if total:
        # One file for the whole run. The per-trial files (saved as each trial ended) are removed only after run.json
        # has been read back and found complete; on any problem they stay and are the record.
        try:
            record = runfile.assemble_run_file(output_dir)
        except runfile.RunFileError as e:
            record = output_dir / runfile.JOURNAL_DIR
            print(f"warning: could not assemble {runfile.RUN_FILE} ({e}); the per-trial files in {record} are the record",
                  file=sys.stderr)
    print(f"Trials by status: {dict(sorted(counts.items()))}")
    print(f"Run written to {record}")
    if total and counts["ok"] == 0:
        print(f"All {total} trials failed; see {record}", file=sys.stderr)
        return RunResult(4, output_dir, alive)
    return RunResult(0, output_dir, alive)


# --------------------------------------------------------------------------- #
# Phase 2: grade
# --------------------------------------------------------------------------- #
def _build_judges(args: argparse.Namespace) -> Tuple[Optional[JudgeClient], Optional[JudgeClient]]:
    """``(official judge, audit judge)``; both None without ``--judge llm``. The audit judge is None when the audit fraction is 0
    or when it would be the same model as the official one. The judge credentials are read ONCE, through the allowlist."""
    if args.judge != "llm":
        return None, None
    model = args.judge_model or _DEFAULT_MODEL[args.judge_provider]
    try:  # only the allowlisted judge variables are read, never the whole file
        env = read_allowlisted(args.judge_env_file, JUDGE_VARS)
        official = build_judge_client(args.judge_provider, model, env)
        fraction = getattr(args, "audit_fraction", DEFAULT_AUDIT_FRACTION)
        if fraction <= 0:
            return official, None
        a_provider = getattr(args, "audit_provider", DEFAULT_AUDIT_PROVIDER)
        a_model = getattr(args, "audit_model", None) or _DEFAULT_MODEL[a_provider]
        if (a_provider, a_model) == (args.judge_provider, model):
            print("note: the audit judge would be the same model as the official judge, so the audit is off", file=sys.stderr)
            return official, None
        return official, build_judge_client(a_provider, a_model, env)
    except (RuntimeError, ValueError) as e:
        raise UsageError(f"Cannot start LLM judge: {e}") from e


def _build_judge(args: argparse.Namespace) -> Optional[JudgeClient]:  # kept for callers that want only the official judge
    return _build_judges(args)[0]


def _trial_sort_key(tr: Transcript, order: Dict[str, int]) -> Tuple[int, int, str]:
    m = re.search(r"_trial_(\d+)$", tr.trial_id)
    return order[tr.task_id], int(m.group(1)) if m else 0, tr.trial_id


def _trial_index(trial_id: str) -> Optional[int]:
    m = re.search(r"_trial_(\d+)$", trial_id)
    return int(m.group(1)) if m else None


def _load_transcripts(
    run_dir: Path, tasks: List[Task], allow_empty: bool = False
) -> Tuple[Optional[dict], List[Transcript]]:
    """``(manifest or None, transcripts in task order)`` from ``run.json``, or from the per-trial files of an unfinished or
    older run. ``allow_empty``: a manifest that expects trials makes an empty run gradable (every trial is then missing)."""
    try:
        mf, loaded, _source = runfile.load_run(run_dir)
    except runfile.RunFileError as e:
        raise UsageError(str(e)) from e
    order = {t.task_id: i for i, t in enumerate(tasks)}
    for tr in loaded:
        if tr.task_id not in order:
            raise UsageError(f"{tr.trial_id}: task {tr.task_id!r} is not in the tasks file; wrong --data-dir?")
    if not loaded and not (allow_empty or bool(mf and mf.get("trials"))):
        raise UsageError(f"{run_dir} holds no transcripts")
    return mf, sorted(loaded, key=lambda t: _trial_sort_key(t, order))


def _complete_with_manifest(
    mf: dict, tasks: List[Task], transcripts: List[Transcript]
) -> Tuple[List[Task], List[Transcript], int, int, List[str]]:
    """Expected trials = the manifest's tasks (its ``limit`` honoured) x its trials. Returns (tasks, transcripts including
    a failed placeholder for every missing one, trials per task, n missing, ids of unexpected transcripts)."""
    k = int(mf["trials"])
    limit = (mf.get("run_args") or {}).get("limit")
    selected = tasks[: int(limit)] if limit else list(tasks)
    expected = [(t.task_id, i) for t in selected for i in range(1, k + 1)]
    wanted = set(expected)
    have: Dict[Tuple[str, Optional[int]], Transcript] = {}
    unexpected: List[str] = []
    for tr in transcripts:
        key = (tr.task_id, _trial_index(tr.trial_id))
        if key in wanted and key not in have:
            have[key] = tr
        else:
            unexpected.append(tr.trial_id)
    card = mf.get("system_card") or {}
    real = list(have.values())
    name = real[0].agent_target if real else str(card.get("name") or mf.get("adapter") or "unknown")
    version = real[0].model_version if real else str(card.get("version") or "unknown")
    out: List[Transcript] = []
    missing = 0
    for task_id, i in expected:
        tr = have.get((task_id, i))
        if tr is None:
            missing += 1
            tr = failed_transcript(f"{task_id}_trial_{i}", task_id, name, version, MISSING_TRIAL_ERROR)
        out.append(tr)
    return selected, out, k, missing, unexpected


def _manifest_info(mf: Optional[dict], corpus_path: Path, tasks_path: Path) -> Optional[dict]:
    if mf is None:
        return None
    card = mf.get("system_card") or {}
    return {
        "schema_version": mf.get("schema_version"),
        "created_utc": mf.get("created_utc"),
        "finished_utc": mf.get("finished_utc"),
        "adapter": mf.get("adapter"),
        "trials": mf.get("trials"),
        "system_card_sha256": mf.get("system_card_sha256"),
        "system_card": {k: card.get(k) for k in ("name", "version", "kind", "provider", "model_id", "tool_profile")},
        "tool_spec_sha256": mf.get("tool_spec_sha256"),
        "corpus_sha256": (mf.get("corpus") or {}).get("sha256"),
        "tasks_sha256": (mf.get("tasks") or {}).get("sha256"),
        "limits": mf.get("limits"),
        "data_matches_manifest": (
            (mf.get("corpus") or {}).get("sha256") == sha256_file(corpus_path)
            and (mf.get("tasks") or {}).get("sha256") == sha256_file(tasks_path)
        ),
    }


def _json_text(model: Any) -> str:
    """One JSON document for a pydantic model; text that cannot be encoded (lone surrogates) is replaced, not fatal."""
    try:
        text = model.model_dump_json()
        text.encode("utf-8")
        return text
    except Exception:  # noqa: BLE001
        clean, n = sanitize_obj(model.model_dump())
        print(f"warning: {n or 'some'} text value(s) could not be encoded as UTF-8 and were replaced with U+FFFD",
              file=sys.stderr)
        return json.dumps(clean)


def agent_family(model_id: Optional[str], name: Optional[str] = None) -> str:
    """A coarse family label for the agent under test, to see whether the audit disagrees more on a judge's own family."""
    text = f"{model_id or ''} {name or ''}".lower()
    for family, keys in (("claude", ("claude", "anthropic", "sonnet", "opus", "haiku")), ("openai", ("gpt", "openai", "o1", "o3", "o4")),
                         ("deepseek", ("deepseek",)), ("gemini", ("gemini", "gemma")), ("llama", ("llama",)),
                         ("mistral", ("mistral", "mixtral")), ("qwen", ("qwen",)), ("kimi", ("kimi", "moonshot"))):
        if any(k in text for k in keys):
            return family
    return "other"


def _sum_usage(usages: List[Optional[Dict[str, Any]]]) -> Dict[str, int]:
    total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    for u in usages:
        for k in total:
            total[k] += int((u or {}).get(k, 0))
    return total


def _usage_cost(usage: Dict[str, int], model: Optional[str], table: Optional[List[pricing.ModelPrice]]) -> Optional[float]:
    """INR for these judge tokens, or None when unknown (no price table or price, or no calls)."""
    if table is None or not model or not usage["calls"]:
        return None
    price, _ = pricing.find_price(model, table)
    return pricing.cost_of(price, usage["input_tokens"], usage["output_tokens"], usage["cache_read_tokens"] or None)[0]


def judge_summary(scores: List[TrialScore], judge: Optional[JudgeClient], audit: Optional[JudgeClient], fraction: float,
                  table: Optional[List[pricing.ModelPrice]], family: str) -> Tuple[Optional[dict], Optional[dict]]:
    """``(judge block, audit block)`` for summary.json. The audit never changes a score; it says how far a second model
    family agrees with the official judge on a hash-picked sample."""
    if judge is None:
        return None, None
    j_model = getattr(judge, "model", None)
    j_use = _sum_usage([s.llm.judge_usage for s in scores if s.llm])
    judged = [s for s in scores if s.llm is not None]
    jb = {"model": j_model, "spec": JUDGE_SPEC_VERSION, "prompts_sha256": JUDGE_PROMPTS_SHA256, "trials_judged": len(judged),
          "trials_with_judge_error": sum(1 for s in scores if s.error and s.error.startswith("judge failed")),
          "quote_failures": sum(s.llm.quote_failures for s in judged), "usage": j_use, "cost_inr": _usage_cost(j_use, j_model, table)}
    if audit is None:
        return jb, None
    a_model = getattr(audit, "model", None)
    audited = [s for s in scores if s.audit]
    done = [s.audit for s in audited if "error" not in s.audit]
    a_use = _sum_usage([a.get("usage") for a in done])
    gp = [a for a in done if a.get("agree_grounded") is not None]
    ab = {"model": a_model, "fraction": fraction, "agent_family": family, "judge_family_of_official": agent_family(j_model),
          "trials_audited": len(audited), "audit_errors": len(audited) - len(done),
          "outcome_agreement": (sum(1 for a in done if a["agree_outcome"]) / len(done)) if done else None,
          "grounded_agreement": (sum(1 for a in gp if a["agree_grounded"]) / len(gp)) if gp else None,
          "disagreements": [{"trial_id": s.trial_id, "official_outcome": s.outcome, "audit_outcome": s.audit.get("outcome"),
                             "official_grounded": s.llm.grounded if s.llm else None, "audit_grounded": s.audit.get("grounded")}
                            for s in audited if "error" not in s.audit
                            and (not s.audit["agree_outcome"] or s.audit.get("agree_grounded") is False)][:50],
          "usage": a_use, "cost_inr": _usage_cost(a_use, a_model, table)}
    return jb, ab


def _resolve_price(args: argparse.Namespace, mf: Optional[dict]) -> Tuple[Optional[pricing.ModelPrice], dict]:
    """The price for the run's model: ``--price-model``, else the card's ``model_id``. Returns (price or None, what to record in
    the summary). An unknown price is recorded with its reason, and costs then stay unknown; it never stops the grading."""
    path = Path(getattr(args, "price_file", None) or pricing.DEFAULT_PRICE_FILE)
    asked = getattr(args, "price_model", None)
    name = asked or ((mf or {}).get("system_card") or {}).get("model_id")
    try:
        table = pricing.load_prices(path)
    except pricing.PriceFileError as e:
        if getattr(args, "price_file", None):
            raise UsageError(str(e)) from e
        return None, {"model": name, "price": None, "reason": str(e)}
    price, note = pricing.find_price(name, table)
    try:
        shown = str(path.resolve().relative_to(ROOT))
    except ValueError:
        shown = path.name  # a price file outside the repo: its name only, never a home path
    info = {"model": name, "table": shown, "currency": pricing.CURRENCY, "per_tokens": pricing.PER_TOKENS,
            "price": price.to_dict() if price else None, "note": note or None}
    if price is None:
        info["reason"] = note
        info["note"] = None
        print(f"note: no cost estimate ({note})", file=sys.stderr)
    return price, info


def grade_run(args: argparse.Namespace, run_dir: Path) -> int:
    if not (getattr(args, "wrong_penalty", 1.0) >= 0):
        raise UsageError("--wrong-penalty must be 0 or more (it is subtracted for a wrong answer)")
    corpus_path, corpus, tasks = _load_checked(args.data_dir, getattr(args, "tasks", None))
    gold_report = check_gold(tasks)  # code only; a problem here would make every score below suspect
    print(format_report(gold_report), file=sys.stderr if gold_report["problems"] else sys.stdout)
    output_dir = args.output_dir or run_dir
    mf, transcripts = _load_transcripts(run_dir, tasks)
    info = _manifest_info(mf, corpus_path, getattr(args, "tasks", None) or args.data_dir / "tasks.jsonl")
    if info is not None and not info["data_matches_manifest"]:
        print("warning: the corpus/tasks in --data-dir are not the ones this run used (manifest hashes differ)",
              file=sys.stderr)

    if mf and mf.get("trials"):
        graded_tasks, transcripts, k, n_missing, unexpected = _complete_with_manifest(mf, tasks, transcripts)
        if n_missing:
            print(f"warning: {n_missing} of {len(transcripts)} expected transcripts are missing (the run is incomplete); "
                  "they are scored as failed trials", file=sys.stderr)
        if unexpected:
            print(f"warning: {len(unexpected)} transcripts are not expected by the manifest (task outside its limit, or a "
                  f"trial number above {k}) and were ignored: {', '.join(unexpected[:5])}"
                  + (" ..." if len(unexpected) > 5 else ""), file=sys.stderr)
    else:
        graded_tasks = tasks
        k = max(Counter(t.task_id for t in transcripts).values())
        print(f"warning: no manifest in {run_dir}: the number of trials ({k}) is inferred from the transcripts, so "
              "completeness cannot be checked", file=sys.stderr)

    price, price_info = _resolve_price(args, mf)
    judge, audit = _build_judges(args)  # judge credentials are read here, after any run has finished
    task_by_id = {t.task_id: t for t in graded_tasks}
    corpus_by_id = {d.doc_id: d for d in corpus}
    budgets = Budgets(args.max_tokens, args.max_latency_ms)

    print(f"Grading {len(transcripts)} transcripts from {run_dir}")
    by_trial: Dict[str, Transcript] = {tr.trial_id: tr for tr in transcripts}
    workers = max(1, int(getattr(args, "concurrency", 1) or 1))
    print_lock = threading.Lock()

    def grade_one(tr: Transcript) -> TrialScore:
        score = score_trial(task_by_id[tr.task_id], tr, corpus_by_id, budgets, judge, price, audit,
                            getattr(args, "audit_fraction", DEFAULT_AUDIT_FRACTION), getattr(args, "grounding_gate", DEFAULT_GROUNDING_GATE),
                            bool(getattr(args, "value_only", False)), bool(getattr(args, "abstention_headline", False)))
        verdict = "n/a " if score.passed is None else "PASS" if score.passed else "FAIL"
        with print_lock:
            print(f"  {tr.trial_id}: {verdict}" + (f"  <{score.outcome}>" if score.outcome else "")
                  + (f"  [{tr.status}]" if tr.status != "ok" else "")
                  + (f"  ({score.error})" if score.error else ""), flush=True)
        return score

    if workers == 1:
        scores: List[TrialScore] = [grade_one(tr) for tr in transcripts]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="grade") as ex:
            scores = list(ex.map(grade_one, transcripts))  # results come back in transcript order whatever order they finish in

    real = [t for t in transcripts if t.error != MISSING_TRIAL_ERROR]
    card_model = ((mf or {}).get("system_card") or {}).get("model_id")
    try:
        table = pricing.load_prices(Path(getattr(args, "price_file", None) or pricing.DEFAULT_PRICE_FILE))
    except pricing.PriceFileError:
        table = None
    judge_block, audit_block = judge_summary(scores, judge, audit, getattr(args, "audit_fraction", DEFAULT_AUDIT_FRACTION), table,
                                             agent_family(getattr(args, "price_model", None) or card_model, (real[0].agent_target if real else None)))
    names = sorted({t.agent_target for t in real}) or [str(((mf or {}).get("system_card") or {}).get("name") or "unknown")]
    versions = sorted({t.model_version for t in real}) or [str(((mf or {}).get("system_card") or {}).get("version") or "unknown")]
    summary = {
        "suite": args.suite or (mf or {}).get("run_args", {}).get("suite") or run_dir.name,
        "agent_target": ", ".join(names),
        "model_version": ", ".join(versions),
        "trials_per_task": k,
        "judge": getattr(judge, "model", None) if judge else None,
        "judge_provider": args.judge_provider if judge else None,
        "judge_info": judge_block,
        "audit": audit_block,
        "graded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": info,
        "pricing": price_info,
        "grader": {"spec": GRADER_SPEC, "stage": GRADER_STAGE, "wrong_penalty": getattr(args, "wrong_penalty", 1.0),
                   "grounding_gate": getattr(args, "grounding_gate", DEFAULT_GROUNDING_GATE),
                   "value_only": bool(getattr(args, "value_only", False)),
                   "abstention_headline": bool(getattr(args, "abstention_headline", False)),
                   **({"abstention_headline_prompt_sha256": ABSTENTION_HEADLINE_SHA256} if getattr(args, "abstention_headline", False) else {})},
        **aggregate(scores, by_trial, k, getattr(args, "wrong_penalty", 1.0)),
    }
    summary, _ = sanitize_obj(summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for sc in scores:
            f.write(_json_text(sc) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary["overall"], indent=2))
    print(f"Scores written to {output_dir}")
    overall = summary["overall"]
    if overall["n_trials"] and overall["errors"] == overall["n_trials"]:
        print(f"All {overall['n_trials']} trials errored; see {output_dir}/scores.jsonl", file=sys.stderr)
        return 4
    return 0


def cmd_judge_selftest(args: argparse.Namespace) -> int:
    """Test the judge on answers built from each task's own facts, where the right verdict is known (grading/selftest.py)."""
    _, corpus, tasks = _load_checked(args.data_dir, getattr(args, "tasks", None))
    if args.task_prefix:
        tasks = [t for t in tasks if t.task_id.startswith(args.task_prefix)]
    if args.limit_tasks:
        tasks = tasks[: args.limit_tasks]
    if not tasks:
        raise UsageError("no tasks selected for the self-test")
    corpus_by_id = {d.doc_id: d for d in corpus}
    cases = selftest.build_cases(tasks, corpus_by_id, args.seed)
    counts = Counter(c.kind for c in cases)
    print(f"Self-test: {len(tasks)} tasks, {len(cases)} cases (seed {args.seed}): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if args.dry_run:
        for c in cases[: args.show]:
            print(f"  {c.case_id} [{c.check}]: {c.answer[:110]!r}")
        print("Dry run: no judge was called.")
        return 0
    args.judge = "llm"
    judge, _ = _build_judges(args)
    assert judge is not None
    report = selftest.run_selftest(judge, tasks, corpus_by_id, args.seed, args.max_cases,
                                   progress=(lambda m: print("  " + m)) if args.verbose else None)
    try:
        table = pricing.load_prices(Path(getattr(args, "price_file", None) or pricing.DEFAULT_PRICE_FILE))
    except pricing.PriceFileError:
        table = None
    report["cost_inr"] = _usage_cost(_sum_usage([report["usage"]]), report["model"], table)
    report["judge"] = {"model": report["model"], "spec": JUDGE_SPEC_VERSION, "prompts_sha256": JUDGE_PROMPTS_SHA256}
    report["tasks"] = len(tasks)
    print(f"\nJudge {report['model']}: {report['n_cases']} cases, {report['usage']['calls']} calls, "
          f"cost about {report['cost_inr']:.2f} INR" if report["cost_inr"] is not None else
          f"\nJudge {report['model']}: {report['n_cases']} cases, {report['usage']['calls']} calls, cost unknown")
    print(f"{'kind':<24}{'ok/n':>7}{'rate':>7}  {'95% interval':<14}{'mark':>6}  result")
    for kind, v in report["by_kind"].items():
        lo, hi = v["ci95"]
        print(f"{kind:<24}{v['ok']:>3}/{v['n']:<3}{v['rate']:>7.2f}  {lo:.2f}-{hi:.2f}     {v['mark']:>6.2f}  "
              + ("met" if v["meets_mark"] else f"BELOW MARK ({v['misses_mean']})"))
    for r in report["results"]:
        if not r["ok"]:
            print(f"  miss: {r['case_id']}: judge said {r.get('verdict')}" + (f" [{r['error']}]" if r.get("error") else "") + (f" ({r['note']})" if r["note"] else ""))
    if report["kinds_with_few_cases"]:
        print(f"note: fewer than 20 cases for {', '.join(report['kinds_with_few_cases'])}: the intervals are wide, treat the rates as rough")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(sanitize_obj(report)[0], indent=2), encoding="utf-8")
        print(f"Report written to {args.report}")
    print("All pass marks met." if report["all_marks_met"] else f"Pass marks NOT met for: {', '.join(report['kinds_below_mark'])}")
    return 0 if report["all_marks_met"] else EXIT_SELFTEST_MARKS_NOT_MET


def cmd_check_gold(args: argparse.Namespace) -> int:
    _corpus_path, _corpus, tasks = _load_checked(args.data_dir, getattr(args, "tasks", None))
    report = check_gold(tasks)
    print(format_report(report))
    for label, key in (("needs a value", "needs_value"), ("extra context facts", "context_facts")):
        if args.verbose and report[key]:
            print(f"  {label}: {', '.join(report[key])}")
    return 0 if report["ok"] else EXIT_GOLD_CHECK_FAILED


def cmd_compare(args: argparse.Namespace) -> int:
    from harness import compare as cmp  # lazy: only this command needs it

    try:
        result, text = cmp.run_compare(args.run_a, args.run_b, args.data_dir, tasks_path=getattr(args, "tasks", None), metric=args.metric, n_boot=args.bootstrap, seed=args.seed,
                                       price_model_a=args.price_model_a, price_model_b=args.price_model_b)
    except cmp.CompareError as e:
        raise UsageError(str(e)) from None
    print(text)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    return grade_run(args, args.run_dir)


def _grade_command(args: argparse.Namespace, run_dir: Path) -> str:
    parts = ["python3", "run_eval.py", "grade", "--run-dir", str(run_dir), "--data-dir", str(args.data_dir),
             *(["--tasks", str(args.tasks)] if getattr(args, "tasks", None) else []),
             "--judge", args.judge, "--judge-provider", args.judge_provider]
    if getattr(args, "audit_fraction", DEFAULT_AUDIT_FRACTION) != DEFAULT_AUDIT_FRACTION:
        parts += ["--audit-fraction", str(args.audit_fraction)]
    if getattr(args, "audit_provider", DEFAULT_AUDIT_PROVIDER) != DEFAULT_AUDIT_PROVIDER:
        parts += ["--audit-provider", args.audit_provider]
    if getattr(args, "audit_model", None):
        parts += ["--audit-model", args.audit_model]
    if args.judge_model:
        parts += ["--judge-model", args.judge_model]
    if Path(args.judge_env_file) != ROOT / ".env":
        parts += ["--judge-env-file", str(args.judge_env_file)]
    if getattr(args, "concurrency", 1) != 1:
        parts += ["--concurrency", str(args.concurrency)]
    if getattr(args, "wrong_penalty", 1.0) != 1.0:
        parts += ["--wrong-penalty", str(args.wrong_penalty)]
    if getattr(args, "grounding_gate", DEFAULT_GROUNDING_GATE) != DEFAULT_GROUNDING_GATE:
        parts += ["--grounding-gate", args.grounding_gate]
    if getattr(args, "value_only", False):
        parts += ["--value-only"]
    if getattr(args, "abstention_headline", False):
        parts += ["--abstention-headline"]
    if getattr(args, "price_model", None):
        parts += ["--price-model", args.price_model]
    if getattr(args, "price_file", None):
        parts += ["--price-file", str(args.price_file)]
    if args.max_tokens is not None:
        parts += ["--max-tokens", str(args.max_tokens)]
    if args.max_latency_ms is not None:
        parts += ["--max-latency-ms", str(args.max_latency_ms)]
    return " ".join(shlex.quote(p) for p in parts)


def cmd_both(args: argparse.Namespace) -> int:
    if args.validate_only:
        return cmd_run(args)
    res = run_phase(args)
    if res.rc not in (0, 4):
        return res.rc
    output_dir = res.output_dir or args.output_dir or _default_output_dir(args)
    args.output_dir = output_dir
    if res.abandoned_alive and args.judge == "llm":
        print(f"{len(res.abandoned_alive)} timed-out worker thread(s) of this run are still alive in this process (a thread "
              "cannot be killed), so judge credentials are NOT read here. The transcripts and manifest are in "
              f"{output_dir}. Grade them in a fresh process:\n  {_grade_command(args, output_dir)}", file=sys.stderr)
        return EXIT_ABANDONED_WORKER
    try:
        grade_rc = grade_run(args, output_dir)
    except UsageError:
        print(f"The run finished and its transcripts are in {output_dir}; fix the problem and run "
              f"'python run_eval.py grade --run-dir {output_dir}'.", file=sys.stderr)
        raise
    return 4 if res.rc == 4 else grade_rc


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", type=Path, default=ROOT / "dataset",
                   help="directory with corpus.jsonl (the documents; default: dataset/). The tasks are read from --tasks, or from tasks.jsonl in this directory")
    p.add_argument("--tasks", type=Path, default=None, metavar="TASKS_JSONL",
                   help="the tasks file to use, e.g. tasks/set01_reviewed80/tasks.jsonl (default: tasks.jsonl inside --data-dir)")


def _add_run_args(p: argparse.ArgumentParser) -> None:
    who = p.add_mutually_exclusive_group()
    who.add_argument("--adapter", "--target", dest="adapter", metavar="NAME_OR_SPEC",
                     help="system under test: a builtin name ('crew', the default) or 'package.module:Name' "
                          "(a v2 adapter, or a v1 adapter that is wrapped automatically). --target is an alias")
    who.add_argument("--model", metavar="PROVIDER:MODEL",
                     help="run a raw model through the benchmark's search/read tools, e.g. anthropic:<id> or openai:<id>; "
                          "its credentials are read only from --agent-env-file (default .env.agent), never from .env")
    who.add_argument("--http-agent", metavar="URL", dest="http_agent",
                     help="an agent that runs elsewhere and speaks the oc-bench/1 HTTP contract (adapters/http_agent_contract.md); "
                          "its bearer token is read only from HTTP_AGENT_TOKEN in --agent-env-file")
    p.add_argument("--no-bench-tools", action="store_true",
                   help="--http-agent only: do not serve the benchmark's search/read tools; the agent uses its own tools and "
                        "copy of the corpus (no corpus text leaves this machine; its steps are then agent-reported)")
    p.add_argument("--deny-external-corpus-access", action="store_true",
                   help="--http-agent only: refuse to serve corpus text to an agent that is not on this machine "
                        "(by default any agent may use the benchmark's tools: the corpus is masked and reviewed)")
    p.add_argument("--tool-server-host", metavar="ADDRESS",
                   help="--http-agent only: the address the benchmark's tool server binds to and tells the agent to call "
                        "(default 127.0.0.1, this machine only). For an agent elsewhere give an address it can reach")
    p.add_argument("--no-tools", action="store_true", dest="no_tools",
                   help="--model only: CLOSED-BOOK run. The model gets no search/read tools and no corpus text; it sees only the "
                        "question (so nothing from the corpus leaves this machine). Measures how much of the benchmark can be "
                        "answered without reading anything. Results go to results/<model>-closedbook-<prompt>_<suite> by default")
    p.add_argument("--action-tools", action="store_true", dest="action_tools",
                   help="also offer the benchmark's propose_action tool (prepare a meeting card; nothing is sent or created) to a --model "
                        "run, the counterpart of the cards Crew's website assistant proposes. Off by default; changes the tool list and "
                        "its hash, which the run manifest records")
    p.add_argument("--prompt-caching", action="store_true", dest="prompt_caching",
                   help="--model anthropic:... only: cache the tools, system prompt and conversation so a long tool loop pays about a "
                        "tenth of the input price for what it re-sends. Cost only: the answers and the token budget are unchanged "
                        "(cache reads and writes count as input tokens). Recorded in the system card")
    p.add_argument("--no-tools-prompt", choices=("guess", "neutral"), default=None, dest="no_tools_prompt",
                   help="--no-tools only: 'guess' (default) tells the model to commit to a specific answer even if it must guess "
                        "(the guessability ceiling); 'neutral' keeps the benchmark's own rule (do not guess; say if unavailable)")
    p.add_argument("--temperature", type=float, default=None,
                   help="--model only: sampling temperature (default: not set, so none is sent; reasoning-style models "
                        "never get one)")
    p.add_argument("--max-output-tokens", type=int, default=None,
                   help="--model only: output token limit per model call (default 4096)")
    p.add_argument("--reasoning-effort", default=None,
                   help="--model only: reasoning effort passed to the provider (default: not set)")
    p.add_argument("--agent-env-file", type=Path, default=ROOT / ".env.agent",
                   help="env file for --model (only ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, OPENAI_API_KEY, "
                        "OPENAI_BASE_URL are read) and --http-agent (only HTTP_AGENT_TOKEN); default: .env.agent")
    p.add_argument("--concurrency", type=int, default=1, metavar="N",
                   help="how many trials run at once (threads in this process; default 1 = one after another). Cloud models wait on "
                        "the network, so 4 to 8 is usually fine; a higher number can hit the provider's rate limits (retried, but "
                        "slower). Also used for the judge when this command grades")
    p.add_argument("--suite", default="v1", help="suite label recorded in the manifest and summary")
    p.add_argument("--trials", type=int, default=3, help="repetitions per task (k)")
    p.add_argument("--output-dir", type=Path, help="default: results/<adapter or model>_<suite>")
    p.add_argument("--overwrite", action="store_true",
                   help="delete the run already in --output-dir first (run.json or transcripts/*.json; otherwise it is refused)")
    p.add_argument("--limit", type=int, help="only run the first N tasks")
    p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S,
                   help="per-trial wall-clock timeout in seconds (default %(default)s; 0 = none)")
    p.add_argument("--max-turns", type=int, help="per-trial limit on model turns (honoured by adapters that run a loop)")
    p.add_argument("--max-total-tokens", type=int, help="per-trial limit on total tokens (honoured by adapters that count them)")
    p.add_argument("--max-tool-calls", type=int, default=DEFAULT_MAX_TOOL_CALLS,
                   help="the shared tool-call cap, counted where the documents are served (the benchmark's tools; Crew's mock Atlas is set when the "
                        "stack starts, see integrations/crew/README.md). At the cap a call is refused with a message telling the system to answer; "
                        "the trial is not failed. 0 = no cap (default %(default)s)")
    p.add_argument("--validate-only", action="store_true",
                   help="validate data files and exit without running an agent")


def _add_grade_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--judge", choices=["none", "llm"], default="none",
                   help="'llm' enables the LLM-as-a-judge graders (credentials read from .env via an allowlist)")
    p.add_argument("--judge-provider", choices=["azure-anthropic", "azure", "anthropic"], default=DEFAULT_JUDGE_PROVIDER,
                   help="the official judge: azure-anthropic = Claude on Azure (default), azure = an Azure OpenAI deployment, "
                        "anthropic = a direct Anthropic key")
    p.add_argument("--judge-model", help="default: claude-sonnet-5-5 (azure-anthropic) / gpt-5-mini (azure) / claude-sonnet-5-5 (anthropic)")
    p.add_argument("--audit-fraction", type=float, default=DEFAULT_AUDIT_FRACTION, metavar="F",
                   help="share of judged trials (picked by a hash of the trial id) that a second judge re-judges as a health check "
                        "(default 0.2; 0 turns the audit off). The audit never changes a score")
    p.add_argument("--audit-provider", choices=["azure", "azure-anthropic", "anthropic"], default=DEFAULT_AUDIT_PROVIDER)
    p.add_argument("--audit-model", help="default: gpt-5-mini (azure)")
    p.add_argument("--judge-env-file", type=Path, default=ROOT / ".env",
                   help="env file for the judge (only AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, ANTHROPIC_API_KEY "
                        "are read); default: .env")
    p.add_argument("--price-model", metavar="NAME",
                   help="model name to price the run by (default: the card's model_id). See `python3 -m harness.pricing <text>`")
    p.add_argument("--price-file", type=Path,
                   help="price table CSV (INR per 1M tokens; default pricing/azure_ai_pricing_nov2026.csv)")
    p.add_argument("--grounding-gate", choices=list(GROUNDING_GATES), default=DEFAULT_GROUNDING_GATE,
                   help="how much a side remark may cost a correct answer: none (default: grounding is reported but never fails it), "
                        "contradicted (fails only if a claim is contradicted by the evidence), strict (any unsupported or "
                        "contradicted claim fails it). pass_strict@k always shows the strict number")
    p.add_argument("--value-only", action="store_true",
                   help="grading spec Amendment 3 (opt-in; the default grading is unchanged): free-text answerable tasks are judged on the "
                        "asked-for value alone, as short-answer tasks already are, instead of every required background fact")
    p.add_argument("--abstention-headline", action="store_true",
                   help="grading spec Amendment 4 (opt-in; the default grading is unchanged): on tasks that expect an abstention, a decline "
                        "that also offers a guess CLEARLY LABELLED as the agent's own reading (not the record's) still counts as a valid "
                        "abstention; an unlabelled guess or a stated answer still fails. Answerable tasks are untouched")
    p.add_argument("--wrong-penalty", type=float, default=1.0, metavar="P",
                   help="score of a wrong or invented answer is -P (default 1); correct and valid abstention are +1, declined 0")
    p.add_argument("--max-tokens", type=int, help="token budget per trial (a graded budget, not a run limit)")
    p.add_argument("--max-latency-ms", type=float, help="latency budget per trial")


def build_parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="run_eval.py",
        description="OneClarity evaluation harness. Subcommands: run (agent phase), grade (grading phase), both.",
        epilog="If the first argument is not a subcommand the arguments are read as 'both' "
               "(old invocation: run_eval.py --target crew --suite x --judge llm). Exit codes: 0 ok, 2 bad data/arguments/"
               "credentials, 3 adapter not implemented or cannot be set up, 4 every trial failed, 5 'both' stopped before "
               "grading because a timed-out worker thread is still alive (run the printed 'grade' command in a fresh process), 6 the judge "
               "self-test missed a pass mark.",
    )
    sub = top.add_subparsers(dest="command", metavar="{run,grade,both,judge-selftest,check-gold,compare}", required=True)

    p_run = sub.add_parser("run", help="run the system under test and write transcripts + manifest (no judge)",
                           description="Run phase: feeds every task to the system under test and writes "
                                       "<output-dir>/run.json (one file: manifest and every trial). Never reads judge credentials.")
    _add_data_args(p_run)
    _add_run_args(p_run)

    p_grade = sub.add_parser("grade", help="grade the transcripts of a run directory",
                             description="Grade phase: reads <run-dir>/run.json (or the per-trial transcripts/ and manifest.json of an older or unfinished run), runs "
                                         "the graders and writes scores.jsonl and summary.json to --output-dir.")
    p_grade.add_argument("--run-dir", type=Path, required=True, help="a run directory (with run.json, or with transcripts/)")
    p_grade.add_argument("--output-dir", type=Path, help="where scores.jsonl and summary.json go (default: the run dir)")
    p_grade.add_argument("--suite", help="suite label for the summary (default: the manifest's, else the run dir name)")
    p_grade.add_argument("--concurrency", type=int, default=1, metavar="N",
                         help="how many trials are judged at once (default 1). The judge is a cloud API: 4 to 8 is usually fine")
    _add_data_args(p_grade)
    _add_grade_args(p_grade)

    p_both = sub.add_parser("both", help="run, then grade (the default when no subcommand is given)",
                            description="Run phase, then grade phase on the transcripts just written. Judge credentials "
                                        "are read only after the run has finished.")
    _add_data_args(p_both)
    _add_run_args(p_both)
    _add_grade_args(p_both)
    p_gold = sub.add_parser("check-gold", help="check that the grader accepts each short-answer task's bare gold value (no judge, no cost)",
                            description="For every yes/no, number and person task whose value can be derived: the bare value must "
                                        "grade correct and a changed value incorrect. Lists the tasks the judge must decide. "
                                        "Runs automatically at the start of `grade`. Exit 7 if a task fails.")
    _add_data_args(p_gold)
    p_gold.add_argument("--verbose", action="store_true", help="list the task ids behind each count")
    p_cmp = sub.add_parser("compare", help="compare two graded runs on the same tasks, with intervals and a test (no model call, no cost)",
                           description="Reads scores.jsonl of two graded run directories and reports each pass rate with an interval "
                                       "that treats tasks sharing a gold document as one cluster, the paired difference with its "
                                       "interval, the exact McNemar test, and a rough smallest detectable difference. With only "
                                       "--run-a it gives that run's interval. Nothing is written unless --json is given.")
    p_cmp.add_argument("--run-a", type=Path, required=True, help="a graded run directory (or its scores.jsonl)")
    p_cmp.add_argument("--run-b", type=Path, help="a second graded run directory to compare with")
    p_cmp.add_argument("--metric", choices=["pass", "strict"], default="pass",
                       help="pass = the headline pass; strict = pass that also needs every claim grounded (default: pass)")
    p_cmp.add_argument("--bootstrap", type=int, default=10000, metavar="N", help="resamples for the intervals (default 10000)")
    p_cmp.add_argument("--seed", type=int, default=1, help="seed for the resampling (default 1; the same seed gives the same numbers)")
    p_cmp.add_argument("--price-model-a", metavar="NAME", help="price run A from the tokens its transcripts recorded with this price-file row "
                       "(for a run graded before its model had a price); no file is changed. Default: the cost saved with the scores")
    p_cmp.add_argument("--price-model-b", metavar="NAME", help="the same for run B")
    p_cmp.add_argument("--json", type=Path, help="also write the numbers as JSON to this file")
    _add_data_args(p_cmp)
    p_self = sub.add_parser("judge-selftest", help="test the judge on planted errors with known answers (no human labels)",
                            description="Builds answers from each task's own facts where the right verdict is known (a fact left "
                                        "out, a value swapped, an invented claim, a harmless remark, refusals and guesses), asks "
                                        "the judge, and reports detection and false-alarm rates against the pass marks in "
                                        "grading/grading_spec.md. Sends masked task and document text to the judge provider: "
                                        "--dry-run builds and shows the cases without calling anything. Exit 6 if a mark is missed.")
    _add_data_args(p_self)
    p_self.add_argument("--judge-provider", choices=["azure-anthropic", "azure", "anthropic"], default=DEFAULT_JUDGE_PROVIDER)
    p_self.add_argument("--judge-model", help="default: claude-sonnet-5-5 (azure-anthropic) / gpt-5-mini (azure)")
    p_self.add_argument("--judge-env-file", type=Path, default=ROOT / ".env",
                        help="env file for the judge (only the judge variables are read); default: .env")
    p_self.add_argument("--price-file", type=Path, help="price table CSV for the cost line")
    p_self.add_argument("--task-prefix", help="only tasks whose id starts with this (for example pilot_v2_)")
    p_self.add_argument("--limit-tasks", type=int, help="only the first N tasks (after --task-prefix)")
    p_self.add_argument("--max-cases", type=int, help="stop after N cases (a cost cap)")
    p_self.add_argument("--seed", type=int, default=1, help="which planted errors and remarks (default 1)")
    p_self.add_argument("--dry-run", action="store_true", help="build and count the cases, call no judge")
    p_self.add_argument("--show", type=int, default=12, help="with --dry-run: how many cases to print (default 12)")
    p_self.add_argument("--verbose", action="store_true", help="print each case as it is judged")
    p_self.add_argument("--report", type=Path, help="write the full report (every case) as JSON")
    return top


def normalize_argv(argv: List[str]) -> List[str]:
    """No subcommand means ``both`` (old invocations); ``-h/--help`` alone shows the subcommand overview."""
    if not argv:
        return ["both"]
    if argv[0] in SUBCOMMANDS or argv[0] in ("-h", "--help"):
        return list(argv)
    return ["both", *argv]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    args = build_parser().parse_args(normalize_argv(list(sys.argv[1:] if argv is None else argv)))
    if args.command in ("run", "both") and args.trials < 1:
        build_parser().error("--trials must be at least 1")
    if args.command in ("run", "both", "grade") and not 1 <= args.concurrency <= MAX_CONCURRENCY:
        build_parser().error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return {"run": cmd_run, "grade": cmd_grade, "both": cmd_both, "judge-selftest": cmd_judge_selftest, "check-gold": cmd_check_gold, "compare": cmd_compare}[args.command](args)
    except UsageError as e:
        print(str(e), file=sys.stderr)
        return 2
    except SetupError as e:
        print(f"Cannot run: {e}", file=sys.stderr)
        return 3
    except NotImplementedError as e:
        print(f"Cannot run: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
