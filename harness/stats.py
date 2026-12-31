"""Small, dependency-free statistics for comparing runs. Pure functions, no I/O, deterministic given a seed.

* ``wilson`` : interval for a proportion (ignores that tasks share documents, so it is the *optimistic* one);
* ``mcnemar_exact`` : exact two-sided test on the tasks where two systems disagree;
* ``task_clusters`` : tasks that share a gold document are not independent, so they form one cluster;
* ``cluster_bootstrap`` : percentile interval that resamples whole clusters (single mean or paired difference);
* ``rough_mde`` : the smallest paired difference a run of this size could detect (a planning number, not a test).
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Z95 = 1.959963984540054


def wilson(k: float, n: int, z: float = Z95) -> Tuple[float, float]:
    """Wilson score interval for ``k`` successes out of ``n``. ``k`` may be fractional (a mean over several trials)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact p-value that two systems pass the same share of tasks, from the tasks only one of them passes."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    low = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def task_clusters(gold_by_task: Mapping[str, Sequence[str]]) -> Dict[str, int]:
    """Cluster id per task: tasks that share any gold document (directly or through a chain) share a cluster.

    A task with no gold documents is its own cluster. Ids are 0..k-1, assigned in order of first appearance.
    """
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for task_id, docs in gold_by_task.items():
        parent.setdefault(f"t:{task_id}", f"t:{task_id}")
        for d in docs:
            parent.setdefault(f"d:{d}", f"d:{d}")
            union(f"t:{task_id}", f"d:{d}")
    ids: Dict[str, int] = {}
    out: Dict[str, int] = {}
    for task_id in gold_by_task:
        root = find(f"t:{task_id}")
        out[task_id] = ids.setdefault(root, len(ids))
    return out


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def cluster_bootstrap(
    values: Mapping[str, float],
    clusters: Mapping[str, int],
    other: Optional[Mapping[str, float]] = None,
    n_boot: int = 10000,
    seed: int = 1,
) -> Dict[str, float]:
    """Percentile interval by resampling clusters with replacement.

    ``values`` is the per-task score (0/1, or a mean over trials). With ``other`` the statistic is the paired difference
    ``values - other`` on the same tasks (both must cover the same task ids); without it, the mean of ``values``.
    Returns ``estimate, lo, hi, n_clusters, n_tasks`` (lo and hi are the 2.5% and 97.5% points) and, for a difference,
    ``share_above_zero`` (the share of resamples with a positive difference).
    """
    ids = sorted(values)
    if other is not None and set(other) != set(values):
        raise ValueError("a paired bootstrap needs the same tasks on both sides")
    by_cluster: Dict[int, List[str]] = {}
    for t in ids:
        by_cluster.setdefault(clusters[t], []).append(t)
    cl = list(by_cluster.values())
    totals = [sum(values[t] - (other[t] if other is not None else 0.0) for t in c) for c in cl]
    sizes = [len(c) for c in cl]
    n_tasks = sum(sizes)
    if n_tasks == 0:
        raise ValueError("no tasks")
    estimate = sum(totals) / n_tasks
    rnd = random.Random(seed)
    k = len(cl)
    draws: List[float] = []
    for _ in range(n_boot):
        picks = [rnd.randrange(k) for _ in range(k)]
        num = sum(totals[i] for i in picks)
        den = sum(sizes[i] for i in picks)
        draws.append(num / den)
    draws.sort()
    out = {"estimate": estimate, "lo": _percentile(draws, 0.025), "hi": _percentile(draws, 0.975),
           "n_clusters": float(k), "n_tasks": float(n_tasks)}
    if other is not None:
        out["share_above_zero"] = sum(1 for d in draws if d > 0) / len(draws)
    return out


def rough_mde(n_tasks: int, n_discordant: int, z_alpha: float = Z95, z_power: float = 0.8416212335729143) -> float:
    """Rough smallest paired difference in pass rate detectable at 5% significance and 80% power, if the systems keep
    disagreeing on ``n_discordant`` of ``n_tasks`` tasks. Treats tasks as independent, so it is optimistic. A planning
    number: halving it needs about four times the tasks."""
    if n_tasks <= 0:
        return float("nan")
    return (z_alpha + z_power) * math.sqrt(n_discordant / n_tasks / n_tasks) if n_discordant else 0.0
