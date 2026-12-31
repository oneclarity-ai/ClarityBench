#!/usr/bin/env python3
"""The bench400 composite score (decided 24 Dec 2026, Session 4). A REPORT over an already graded run; the benchmark's grader is not touched.

    python3 grading/composite_score.py --run-dir results/raw_reviewed98/crew_sonnet \\
        --override-dir results/raw_reviewed98/crew_sonnet_headline          # the Amendment 4 verdicts replace the same trials

Per question (trial):
    correct answer, or a correct "not documented" (the trial passed) ........ +1
    not attempted, budget stop, crash ...................................... 0
    a wrong answer (outcome incorrect or hallucinated) ..................... -WRONG_PENALTY
    efficiency, ONLY on a passed trial: the credit is multiplied by (1 - W) + W * e, where e = 1 up to CALLS_FULL tool calls,
    falling in a straight line to 0 at CALLS_ZERO calls. A wrong or empty answer is never changed by efficiency.
The composite is the mean over all trials, times 100. The plain accuracy (share of trials passed) is always printed next to it.
Defaults: penalty 0.5, W = 0.2, 10 to 40 calls. They are written into the output, so a number never travels without its settings.

Printed BESIDE the composite, never inside it (added 26 Dec 2026 at the user's request): cost per correct answer (INR, failed trials count in
the cost), the share of the money spent on trials that did not pass, and the median time and tokens of a passed trial. They are read from
the run (latency, tokens) and from the scores (estimated agent cost); a trial whose cost or time is unknown is left out of that figure and
counted, never treated as 0. Changing them does not change the composite.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

WRONG_PENALTY = 0.5
EFFICIENCY_WEIGHT = 0.2
CALLS_FULL = 10
CALLS_ZERO = 40
WRONG_OUTCOMES = ("incorrect", "hallucinated")


def tool_calls(trial: dict) -> int:
    return sum(1 for s in trial.get("steps") or [] if s.get("type") == "tool_call")


def _median(xs: List[float]) -> Optional[float]:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2.0


def efficiency(calls: int, full: int = CALLS_FULL, zero: int = CALLS_ZERO) -> float:
    """1.0 up to `full` calls, 0.0 from `zero` calls on, a straight line between."""
    if calls <= full:
        return 1.0
    if calls >= zero:
        return 0.0
    return (zero - calls) / float(zero - full)


def trial_score(passed: bool, outcome: str, calls: int, penalty: float = WRONG_PENALTY, weight: float = EFFICIENCY_WEIGHT,
                full: int = CALLS_FULL, zero: int = CALLS_ZERO) -> float:
    if passed:
        return (1.0 - weight) + weight * efficiency(calls, full, zero)
    if outcome in WRONG_OUTCOMES:
        return -penalty
    return 0.0


def _check(penalty: float, weight: float, full: int, zero: int) -> None:
    if penalty < 0:
        raise ValueError("penalty must be 0 or more")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("efficiency weight must be between 0 and 1")
    if not 0 <= full < zero:
        raise ValueError("need 0 <= calls_full < calls_zero")


def load_scores(run_dir: Path, override_dir: Optional[Path] = None) -> Dict[str, dict]:
    sc: Dict[str, dict] = {}
    for d in [run_dir] + ([override_dir] if override_dir else []):
        for line in (d / "scores.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                sc[r["trial_id"]] = r          # a later folder replaces the same trial
    return sc


def composite(run_dir: Path, override_dir: Optional[Path] = None, penalty: float = WRONG_PENALTY, weight: float = EFFICIENCY_WEIGHT,
              full: int = CALLS_FULL, zero: int = CALLS_ZERO) -> dict:
    _check(penalty, weight, full, zero)
    trials = {t["trial_id"]: t for t in json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["trials"]}
    scores = load_scores(run_dir, override_dir)
    rows: List[dict] = []
    for tid, s in scores.items():
        calls = tool_calls(trials[tid]) if tid in trials else 0
        m = (trials.get(tid) or {}).get("metrics") or {}
        rows.append({"trial_id": tid, "passed": bool(s["passed"]), "outcome": s["outcome"], "calls": calls,
                     "cost_inr": s.get("cost_inr"), "latency_ms": m.get("latency_ms"), "tokens": m.get("tokens"),
                     "score": trial_score(bool(s["passed"]), s["outcome"], calls, penalty, weight, full, zero)})
    n = len(rows)
    passed = [r for r in rows if r["passed"]]
    costed = [r for r in rows if r["cost_inr"] is not None]
    cost_total = sum(r["cost_inr"] for r in costed)
    costed_pass = sum(1 for r in costed if r["passed"])
    timed = [r["latency_ms"] for r in passed if r["latency_ms"] is not None]
    toks = [r["tokens"] for r in passed if r["tokens"] is not None]
    beside = {
        "cost_inr_per_correct_answer": (cost_total / costed_pass) if costed and costed_pass else None,
        "cost_share_on_trials_not_passed": (sum(r["cost_inr"] for r in costed if not r["passed"]) / cost_total) if cost_total > 0 else None,
        "median_seconds_on_passed": (_median(timed) / 1000.0) if timed else None,
        "median_tokens_on_passed": _median(toks),
        "n_cost_unknown": n - len(costed), "n_time_unknown_on_passed": len(passed) - len(timed),
        "note": "reported beside the composite, not part of it",
    }
    return {
        "settings": {"wrong_penalty": penalty, "efficiency_weight": weight, "calls_full_credit": full, "calls_zero_credit": zero},
        "n_trials": n,
        "plain_accuracy_pct": 100.0 * len(passed) / n if n else 0.0,
        "composite_pct": 100.0 * sum(r["score"] for r in rows) / n if n else 0.0,
        "n_passed": len(passed),
        "n_wrong": sum(1 for r in rows if r["outcome"] in WRONG_OUTCOMES and not r["passed"]),
        "n_zero": sum(1 for r in rows if not r["passed"] and r["outcome"] not in WRONG_OUTCOMES),
        "mean_efficiency_on_passed": (sum(efficiency(r["calls"], full, zero) for r in passed) / len(passed)) if passed else None,
        "median_calls_on_passed": sorted(r["calls"] for r in passed)[len(passed) // 2] if passed else None,
        "override_used": bool(override_dir),
        "beside_the_composite": beside,
        "trials": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--override-dir", type=Path, help="a folder of scores for some of the same trials (e.g. the Amendment 4 re-judge); they replace the main scores")
    ap.add_argument("--penalty", type=float, default=WRONG_PENALTY)
    ap.add_argument("--efficiency-weight", type=float, default=EFFICIENCY_WEIGHT)
    ap.add_argument("--calls-full", type=int, default=CALLS_FULL)
    ap.add_argument("--calls-zero", type=int, default=CALLS_ZERO)
    ap.add_argument("--json", action="store_true", help="print the full result (with every trial) as JSON")
    a = ap.parse_args(argv)
    try:
        r = composite(a.run_dir, a.override_dir, a.penalty, a.efficiency_weight, a.calls_full, a.calls_zero)
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        s = r["settings"]
        print(f"settings: wrong-answer penalty {s['wrong_penalty']}, efficiency weight {s['efficiency_weight']}, full credit to {s['calls_full_credit']} calls, none at {s['calls_zero_credit']}"
              + ("; Amendment-4 / override scores used" if r["override_used"] else ""))
        print(f"trials {r['n_trials']}: passed {r['n_passed']}, wrong {r['n_wrong']}, zero {r['n_zero']}")
        print(f"plain accuracy {r['plain_accuracy_pct']:.1f}%   composite {r['composite_pct']:.1f}")
        print(f"on the passed trials: median calls {r['median_calls_on_passed']}, mean efficiency factor {r['mean_efficiency_on_passed']:.2f}")
        b = r["beside_the_composite"]
        f = lambda v, fmt: "unknown" if v is None else format(v, fmt)
        print(f"beside it (not in the composite): cost per correct answer INR {f(b['cost_inr_per_correct_answer'], '.1f')}, "
              f"share of the money on trials not passed {f(None if b['cost_share_on_trials_not_passed'] is None else 100 * b['cost_share_on_trials_not_passed'], '.0f')}%, "
              f"median time on passed {f(b['median_seconds_on_passed'], '.1f')} s, median tokens on passed {f(b['median_tokens_on_passed'], ',.0f')}"
              + (f"  [{b['n_cost_unknown']} trials without a cost]" if b["n_cost_unknown"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
