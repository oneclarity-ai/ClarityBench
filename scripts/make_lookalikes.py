#!/usr/bin/env python3
"""Make near-miss lookalike documents by mechanical edits of real gold documents (no model call, no cost).

    python3 scripts/make_lookalikes.py [--base-dir .private/catalog/data_backup_20261222_1237] [--out-dir .private/catalog/synth]
                                       [--max-tasks 20] [--per-task 2] [--seed 20261222]

Reads <base-dir>/corpus.jsonl and tasks.jsonl (default: the 336-document corpus the three baseline runs used, so the "before" results stay
valid) and writes, never into data/:
  <out-dir>/data/corpus.jsonl   the base documents in their order, with each lookalike placed after a seeded-random real document
  <out-dir>/data/tasks.jsonl    the target tasks, unchanged (so the folder can be passed to run_eval as --data-dir)
  <out-dir>/manifest.json       provenance per lookalike: source document, task, date shift, person swaps (never shown to a system)
  <out-dir>/review.md           for each lookalike, the lines that differ from its source, for a person to read
Read harness/lookalikes.py for how a lookalike is made and what its checks can and cannot show. Under .private/ (git-ignored).
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import lookalikes as lk  # noqa: E402
from run_eval import UsageError, _load_checked  # noqa: E402


def _read(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", type=Path, default=ROOT / ".private" / "catalog" / "data_backup_20261222_1237")
    ap.add_argument("--out-dir", type=Path, default=ROOT / ".private" / "catalog" / "synth")
    ap.add_argument("--max-tasks", type=int, default=20, help="target tasks, chosen by a seeded hash (not by who fails them); default 20")
    ap.add_argument("--per-task", type=int, default=2, help="lookalikes per task (default 2)")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--also-avoid-dates-of", type=Path, action="append",
                    help="more task files whose question dates the lookalikes must not hold (repeatable; default: data/tasks.jsonl)")
    a = ap.parse_args(argv)

    docs = _read(a.base_dir / "corpus.jsonl")
    tasks = _read(a.base_dir / "tasks.jsonl")
    avoid = list(tasks)
    for p in (a.also_avoid_dates_of if a.also_avoid_dates_of is not None else [ROOT / "data" / "tasks.jsonl"]):
        if p.exists():
            avoid += _read(p)
    plan = lk.plan_lookalikes(tasks, docs, per_task=a.per_task, seed=a.seed, max_tasks=a.max_tasks, all_tasks_for_dates=avoid)

    corpus = lk.insert_into_corpus(docs, plan["lookalikes"], a.seed)
    by_id = {d["doc_id"]: d for d in docs}
    keep = set(plan["targets"])
    data_out = a.out_dir / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    (data_out / "corpus.jsonl").write_text(lk.corpus_jsonl(corpus), encoding="utf-8")
    (data_out / "tasks.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks if t["task_id"] in keep), encoding="utf-8")
    (a.out_dir / "manifest.json").write_text(json.dumps({
        "base_dir": str(a.base_dir.relative_to(ROOT)) if a.base_dir.is_relative_to(ROOT) else str(a.base_dir),
        "seed": a.seed, "per_task": a.per_task, "targets": plan["targets"], "skipped": plan["skipped"], "lookalikes": plan["manifest"],
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["# Lookalike review (private; masked text)", "",
             f"{len(plan['lookalikes'])} lookalikes for {len(plan['targets'])} tasks. Each block: the question, the gold answer, and the lines that differ from the source.", ""]
    tmap = {t["task_id"]: t for t in tasks}
    for m in plan["manifest"]:
        t = tmap[m["task_id"]]
        src = by_id[m["source_doc_id"]]
        look = next(d for d in plan["lookalikes"] if d["doc_id"] == m["doc_id"])
        diff = [l for l in difflib.unified_diff(src["text"].splitlines(), look["text"].splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        lines += [f"## {m['task_id']}  {m['source_doc_id']} -> {m['doc_id']}", f"- question: {t['question']}", f"- gold answer: {t['ground_truth_answer']}",
                  f"- shift {m['shift_days']:+d} days; person swaps {m['person_swaps']}; also gold for {m['also_gold_for'] or 'no other task'}", "```diff"]
        lines += diff[:24] + ([f"... {len(diff) - 24} more changed lines"] if len(diff) > 24 else [])
        lines += ["```", ""]
    (a.out_dir / "review.md").write_text("\n".join(lines), encoding="utf-8")

    try:  # the folder must load like any data dir
        _load_checked(data_out)
        loads = True
    except UsageError as e:
        loads = f"NO: {e}"
    print(json.dumps({"targets": len(plan["targets"]), "lookalikes": len(plan["lookalikes"]), "skipped": plan["skipped"],
                      "base_documents": len(docs), "documents_now": len(corpus), "loads_as_data_dir": loads}, indent=1))
    return 0 if loads is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
