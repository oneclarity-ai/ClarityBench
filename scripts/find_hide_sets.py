#!/usr/bin/env python3
"""Find the documents to hide for each answerable task and write the twin tasks (no model call, no cost).

    python3 scripts/find_hide_sets.py [--data-dir data] [--out-dir .private/catalog/twins] [--limit 98]

Writes <out-dir>/data/corpus.jsonl (a copy of the corpus), <out-dir>/data/tasks.jsonl (the twin tasks, so it can be passed to
run_eval as --data-dir) and <out-dir>/report.json (what is hidden and why, with flags). Never writes into data/. The default
out-dir is under .private/ (git-ignored). Read harness/twins.py for what the flags mean; a twin is a candidate until a person has
looked at the ones flagged "leftover_evidence_possible".
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import twins  # noqa: E402
from run_eval import UsageError, _load_checked  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / ".private" / "catalog" / "twins")
    ap.add_argument("--limit", type=int, help="only the first N tasks of the tasks file (98 = the reviewed set the baselines ran on)")
    ap.add_argument("--cover", type=float, default=0.5, help="hide a document with a sentence this close (cosine) to a fact's evidence sentence (default 0.5)")
    ap.add_argument("--contain", type=float, default=0.5, help="hide a document that holds this share of a fact's key words within one or two sentences, i.e. states it in other words (default 0.5)")
    ap.add_argument("--risk-cover", type=float, default=0.4, help="flag a twin when a remaining document holds this share of a fact's key words (default 0.4)")
    ap.add_argument("--overlap", type=float, default=0.12, help="hide a near copy of a gold document: this share of its 5-word runs (default 0.12)")
    ap.add_argument("--max-hidden", type=int, default=8, help="skip a task when more documents than this would be hidden (default 8)")
    ap.add_argument("--risk", type=float, default=0.4, help="flag a twin when a remaining sentence is this close to an evidence sentence (default 0.4)")
    ap.add_argument("--include-multi-fact", action="store_true", help="also make twins of free-text questions with several required facts (they can stay partly answerable)")
    a = ap.parse_args(argv)

    try:
        corpus_path, corpus, tasks = _load_checked(a.data_dir)
    except UsageError as e:
        print(e, file=sys.stderr)
        return 2
    if a.limit:
        tasks = tasks[: a.limit]
    new_tasks, rows = twins.plan_twins(corpus, tasks, cover=a.cover, contain=a.contain, risk_cover=a.risk_cover, overlap=a.overlap, max_hidden=a.max_hidden, risk=a.risk,
                                          include_multi_fact=a.include_multi_fact)

    data_out = a.out_dir / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(corpus_path, data_out / "corpus.jsonl")
    (data_out / "tasks.jsonl").write_text("".join(t.model_dump_json() + "\n" for t in new_tasks), encoding="utf-8")
    summary = twins.summarize(rows)
    (a.out_dir / "report.json").write_text(
        json.dumps({"settings": {"cover": a.cover, "contain": a.contain, "risk_cover": a.risk_cover, "overlap": a.overlap, "max_hidden": a.max_hidden, "risk": a.risk, "include_multi_fact": a.include_multi_fact,
                                 "limit": a.limit, "data_dir": str(a.data_dir)},
                    "summary": summary, "tasks": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"twin tasks: {data_out / 'tasks.jsonl'}\nreport:     {a.out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
