"""Compare two graded runs (or interval one): ``python run_eval.py compare --run-a DIR [--run-b DIR]``.

Reads each run's ``scores.jsonl`` (written by ``grade``) and the tasks file. No model call, no cost.

What it reports, and why:
* both runs are scored on the SAME tasks (paired), because the systems tend to find the same tasks hard;
* intervals resample whole clusters of tasks that share a gold document (``harness.stats.task_clusters``), since such
  tasks are not independent and a plain interval would be too narrow; the optimistic Wilson interval is shown beside it;
* the exact McNemar test on the tasks only one system passes (only when both runs have one trial per task);
* a rough smallest detectable difference, so "no difference found" is not read as "no difference";
* what each run cost the system under test (``cost_inr`` in ``scores.jsonl``: an estimate from tokens and the price file): per trial, in
  total and per correct answer, because a pass rate alone hides how much money it took to get it.
A task's value is its pass rate over the trials that have a verdict (so 1 trial gives 0 or 1).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from harness import pricing, stats

METRICS = {"pass": "passed", "strict": "passed_strict"}


class CompareError(Exception):
    """A problem with the inputs (missing file, no graded trials, different tasks)."""


def scores_path(run: Path) -> Path:
    p = Path(run)
    path = p / "scores.jsonl" if p.is_dir() else p
    if not path.is_file():
        raise CompareError(f"{run}: no scores.jsonl (grade the run first: python3 run_eval.py grade --run-dir {run} --judge llm)")
    return path


def load_task_values(run: Path, metric: str, price_model: Optional[str] = None) -> Dict[str, Any]:
    """``{values: {task_id: mean pass}, trials: {task_id: n}, categories: {task_id: str}, n_undetermined, n_trials}``.

    A trial whose verdict is None (no judge, or a failed judge call) has no verdict and is left out of the mean; a task
    with no verdict at all is left out of the comparison and counted.
    """
    key = METRICS[metric]
    per_task: Dict[str, List[float]] = defaultdict(list)
    cost: Dict[str, float] = defaultdict(float)  # per task: the estimated cost of its trials with a known cost
    cost_trials: Dict[str, int] = defaultdict(int)
    unknown_cost: Dict[str, int] = defaultdict(int)
    cats: Dict[str, str] = {}
    undetermined_tasks = set()
    n_trials = 0
    with open(scores_path(run), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_trials += 1
            tid = rec["task_id"]
            cats[tid] = rec.get("category") or ""
            if rec.get("cost_inr") is None:
                unknown_cost[tid] += 1
            else:
                cost[tid] += float(rec["cost_inr"])
                cost_trials[tid] += 1
            verdict = rec.get(key)
            if verdict is None:
                undetermined_tasks.add(tid)
                continue
            per_task[tid].append(1.0 if verdict else 0.0)
    values = {t: sum(v) / len(v) for t, v in per_task.items()}
    priced_with = None
    if price_model:  # price the run from the tokens its transcripts recorded, instead of the cost saved with the scores (no file is changed)
        cost, cost_trials, unknown_cost, priced_with = _price_from_transcripts(run, price_model)
    return {"values": values, "trials": {t: len(v) for t, v in per_task.items()}, "categories": cats,
            "n_undetermined_tasks": len(undetermined_tasks - set(values)), "n_trials": n_trials,
            "cost": dict(cost), "cost_trials": dict(cost_trials), "cost_unknown_trials": dict(unknown_cost), "priced_with": priced_with}


def _price_from_transcripts(run: Path, price_model: str):
    """Per-task cost from a run's own token records and one named price row. A model with no price row is an error (never a silent 0)."""
    from harness.runfile import load_run

    try:
        table = pricing.load_prices()
    except pricing.PriceFileError as e:
        raise CompareError(f"cannot read the price file: {e}") from None
    price, note = pricing.find_price(price_model, table)
    if price is None:
        raise CompareError(f"no price for {price_model!r}: {note}")
    _manifest, transcripts, _source = load_run(Path(run) if Path(run).is_dir() else Path(run).parent)
    cost: Dict[str, float] = defaultdict(float)
    n: Dict[str, int] = defaultdict(int)
    unknown: Dict[str, int] = defaultdict(int)
    for t in transcripts:
        c = pricing.trial_cost(price, t.metrics)
        if c is None:
            unknown[t.task_id] += 1
        else:
            cost[t.task_id] += c
            n[t.task_id] += 1
    return cost, n, unknown, f"{price.model} ({note})" if note else price.model


def load_gold(data_dir: Path, tasks_path: Optional[Path] = None) -> Dict[str, List[str]]:
    gold: Dict[str, List[str]] = {}
    with open(tasks_path or Path(data_dir) / "tasks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                gold[rec["task_id"]] = list(rec.get("gold_doc_ids") or [])
    return gold


def _is_binary(values: Mapping[str, float]) -> bool:
    return all(v in (0.0, 1.0) for v in values.values())


def cost_of_run(run: Mapping[str, Any], tasks: List[str]) -> Dict[str, Any]:
    """What the run cost on ``tasks`` (the system under test, estimated). ``per_pass`` needs every trial's cost and verdict; otherwise None
    and ``n_unknown`` says how many trials have no cost."""
    costs, trials = run.get("cost") or {}, run.get("cost_trials") or {}
    unknown = sum((run.get("cost_unknown_trials") or {}).get(t, 0) for t in tasks)
    total = sum(costs.get(t, 0.0) for t in tasks)
    n_trials = sum(trials.get(t, 0) for t in tasks)
    passes = sum(run["values"][t] * run["trials"][t] for t in tasks)  # a task's value is its pass rate over its trials
    return {"total": total if n_trials else None, "n_trials": n_trials, "n_unknown": unknown,
            "per_trial": total / n_trials if n_trials else None,
            "per_pass": total / passes if n_trials and not unknown and passes > 0 else None}


def summarize_one(values: Mapping[str, float], clusters: Mapping[str, int], n_boot: int, seed: int) -> Dict[str, Any]:
    n = len(values)
    passes = sum(values.values())
    boot = stats.cluster_bootstrap(values, clusters, n_boot=n_boot, seed=seed)
    lo, hi = stats.wilson(passes, n)
    return {"n_tasks": n, "rate": passes / n if n else float("nan"), "passes": passes,
            "cluster_ci": [boot["lo"], boot["hi"]], "naive_wilson_ci": [lo, hi], "n_clusters": int(boot["n_clusters"])}


def compare_runs(
    a: Mapping[str, Any],
    b: Optional[Mapping[str, Any]],
    gold_by_task: Mapping[str, List[str]],
    n_boot: int = 10000,
    seed: int = 1,
) -> Dict[str, Any]:
    """The comparison as a plain dict (see the module docstring). ``b`` None gives the interval of ``a`` alone."""
    notes: List[str] = []
    if b is None:
        tasks = sorted(a["values"])
    else:
        tasks = sorted(set(a["values"]) & set(b["values"]))
        only_a, only_b = sorted(set(a["values"]) - set(b["values"])), sorted(set(b["values"]) - set(a["values"]))
        if only_a or only_b:
            notes.append(f"{len(only_a)} task(s) only in run A and {len(only_b)} only in run B were left out; "
                         "the comparison covers the tasks both runs have a verdict for")
    if not tasks:
        raise CompareError("the two runs have no graded task in common")
    unknown = [t for t in tasks if t not in gold_by_task]
    if unknown:
        notes.append(f"{len(unknown)} task(s) are not in the tasks file; each counts as its own cluster")
    clusters = stats.task_clusters({t: gold_by_task.get(t, []) for t in tasks})

    av = {t: a["values"][t] for t in tasks}
    out: Dict[str, Any] = {"n_tasks": len(tasks), "notes": notes, "a": summarize_one(av, clusters, n_boot, seed)}
    out["a"]["cost"] = cost_of_run(a, tasks)
    out["a"]["priced_with"] = a.get("priced_with")
    out["trials_per_task_a"] = sorted(set(a["trials"][t] for t in tasks))
    if b is None:
        return out

    bv = {t: b["values"][t] for t in tasks}
    out["b"] = summarize_one(bv, clusters, n_boot, seed)
    out["b"]["cost"] = cost_of_run(b, tasks)
    out["b"]["priced_with"] = b.get("priced_with")
    out["trials_per_task_b"] = sorted(set(b["trials"][t] for t in tasks))
    diff = stats.cluster_bootstrap(av, clusters, other=bv, n_boot=n_boot, seed=seed)
    out["difference"] = {"estimate": diff["estimate"], "ci": [diff["lo"], diff["hi"]],
                         "share_above_zero": diff["share_above_zero"], "n_clusters": int(diff["n_clusters"])}
    a_only = sum(1 for t in tasks if av[t] > bv[t])
    b_only = sum(1 for t in tasks if bv[t] > av[t])
    out["a_only"], out["b_only"], out["both"] = a_only, b_only, sum(1 for t in tasks if av[t] == bv[t] == 1.0)
    out["neither"] = sum(1 for t in tasks if av[t] == bv[t] == 0.0)
    if _is_binary(av) and _is_binary(bv):
        out["mcnemar_p"] = stats.mcnemar_exact(a_only, b_only)
    else:
        out["mcnemar_p"] = None
        notes.append("McNemar was skipped: it needs one trial per task in both runs (here a task's value is a pass rate)")
    out["rough_mde"] = stats.rough_mde(len(tasks), a_only + b_only)
    out["interval_includes_zero"] = diff["lo"] <= 0.0 <= diff["hi"]

    cats = {**b["categories"], **a["categories"]}
    table: Dict[str, Dict[str, float]] = {}
    for t in tasks:
        row = table.setdefault(cats.get(t) or "(none)", {"n": 0, "a": 0.0, "b": 0.0, "a_only": 0, "b_only": 0})
        row["n"] += 1
        row["a"] += av[t]
        row["b"] += bv[t]
        row["a_only"] += av[t] > bv[t]
        row["b_only"] += bv[t] > av[t]
    out["by_category"] = table
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def format_report(res: Mapping[str, Any], label_a: str, label_b: Optional[str], metric: str) -> str:
    lines: List[str] = []
    a = res["a"]
    trials_a = "/".join(str(x) for x in res["trials_per_task_a"])
    lines.append(f"Metric: {metric}. Tasks compared: {res['n_tasks']} in {a['n_clusters']} clusters "
                 f"(tasks sharing a gold document count as one cluster). Trials per task in A: {trials_a}.")

    def one(tag: str, label: str, s: Mapping[str, Any]) -> str:
        return (f"  {tag}  {label}: {_pct(s['rate'])} ({s['passes']:g}/{s['n_tasks']})   95% interval "
                f"{_pct(s['cluster_ci'][0])} to {_pct(s['cluster_ci'][1])}  "
                f"(optimistic Wilson: {_pct(s['naive_wilson_ci'][0])} to {_pct(s['naive_wilson_ci'][1])})")

    def money(tag: str, label: str, s: Mapping[str, Any]) -> str:
        c = s["cost"]
        if s.get("priced_with"):
            label = f"{label} (priced as {s['priced_with']})"
        if c["per_trial"] is None:
            return f"  {tag}  {label}: cost unknown (no price for this model, or tokens not reported)"
        text = f"  {tag}  {label}: INR {c['per_trial']:.1f} a trial, INR {c['total']:.0f} in total"
        text += f", INR {c['per_pass']:.1f} per correct answer" if c["per_pass"] is not None else ", per correct answer unknown"
        return text + (f"  ({c['n_unknown']} trial(s) without a cost: totals are partial)" if c["n_unknown"] else "")

    lines.append(one("A", label_a, a))
    if "b" not in res:
        lines += ["", "Cost of the system under test (estimated from tokens and the price file; the grading cost is not included):", money("A", label_a, a)]
        lines += ["", *[f"Note: {n}" for n in res["notes"]]]
        return "\n".join(lines)
    lines.append(one("B", label_b or "B", res["b"]))
    lines.append("")
    lines.append("Cost of the system under test (estimated from tokens and the price file; the grading cost is not included):")
    lines.append(money("A", label_a, a))
    lines.append(money("B", label_b or "B", res["b"]))
    ca, cb = a["cost"]["per_pass"], res["b"]["cost"]["per_pass"]
    if ca and cb:
        lines.append(f"  Per correct answer, A costs {ca / cb:.2f} times what B costs.")
    d = res["difference"]
    lines.append("")
    lines.append(f"A minus B: {100 * d['estimate']:+.1f} points   95% paired interval "
                 f"{100 * d['ci'][0]:+.1f} to {100 * d['ci'][1]:+.1f}")
    lines.append(f"  Only A passes: {res['a_only']}   only B passes: {res['b_only']}   both: {res['both']}   neither: {res['neither']}")
    if res["mcnemar_p"] is not None:
        lines.append(f"  Exact McNemar test on the {res['a_only'] + res['b_only']} tasks where they differ: p = {res['mcnemar_p']:.3f}")
    lines.append(f"  With this many disagreements, a difference smaller than about {100 * res['rough_mde']:.0f} points "
                 "would usually go undetected (rough, optimistic).")
    lines.append("")
    if res["interval_includes_zero"]:
        lines.append("Reading: the interval includes 0, so these runs cannot be told apart on these tasks. "
                     "That is not evidence that they are equal.")
    else:
        direction = "A is ahead of B" if d["estimate"] > 0 else "B is ahead of A"
        lines.append(f"Reading: the interval excludes 0: {direction} on these tasks. "
                     "It says nothing about other tasks, and one trial per task still carries run-to-run luck.")
    cat = res.get("by_category") or {}
    if cat:
        lines.append("")
        lines.append("By category (counts only; each category is too small for a test):")
        lines.append(f"  {'category':<26}{'tasks':>6}{'A':>8}{'B':>8}{'only A':>8}{'only B':>8}")
        for name, r in sorted(cat.items()):
            lines.append(f"  {name:<26}{r['n']:>6}{r['a']:>8.1f}{r['b']:>8.1f}{r['a_only']:>8}{r['b_only']:>8}")
    for n in res["notes"]:
        lines.append(f"Note: {n}")
    return "\n".join(lines)


def run_compare(run_a: Path, run_b: Optional[Path], data_dir: Path, metric: str = "pass", tasks_path: Optional[Path] = None, n_boot: int = 10000,
                seed: int = 1, price_model_a: Optional[str] = None,
                price_model_b: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    """Load, compare, format. Raises ``CompareError`` for unusable inputs."""
    if metric not in METRICS:
        raise CompareError(f"unknown metric {metric!r}: expected one of {sorted(METRICS)}")
    if n_boot < 100:
        raise CompareError("--bootstrap must be at least 100")
    a = load_task_values(run_a, metric, price_model_a)
    b = load_task_values(run_b, metric, price_model_b) if run_b is not None else None
    if not a["values"]:
        raise CompareError(f"{run_a}: no trial has a '{metric}' verdict (was it graded with --judge llm?)")
    if b is not None and not b["values"]:
        raise CompareError(f"{run_b}: no trial has a '{metric}' verdict (was it graded with --judge llm?)")
    try:
        gold = load_gold(data_dir, tasks_path)
    except FileNotFoundError as e:
        raise CompareError(f"cannot read the tasks file: {e}") from None
    res = compare_runs(a, b, gold, n_boot=n_boot, seed=seed)
    for tag, run, loaded in (("A", run_a, a), ("B", run_b, b)):
        if loaded is not None and loaded["n_undetermined_tasks"]:
            res["notes"].append(f"run {tag}: {loaded['n_undetermined_tasks']} task(s) have no verdict and were left out")
    label_a = Path(run_a).name if Path(run_a).is_dir() else Path(run_a).parent.name
    label_b = None if run_b is None else (Path(run_b).name if Path(run_b).is_dir() else Path(run_b).parent.name)
    return res, format_report(res, label_a, label_b, metric)
