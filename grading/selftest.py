"""Judge self-test: does the judge catch planted errors and leave harmless answers alone? (grading spec v1, section 6)

There are no human labels, so the judge is tested on answers WE build from each task's own facts, where the right verdict is
known by construction:

=====================  ===========================================  ==========================
kind                   the answer                                   the judge must say
=====================  ===========================================  ==========================
gold_answer            the task's own gold answer                   correct
facts_joined           the required facts, one after another        correct
omit_fact              the facts with one left out                  NOT correct
contradict_fact        the facts with a name, date or number swapped NOT correct
grounded_clean         the facts, shown against the gold documents  grounded
grounded_harmless      the facts + "I searched the documents."      grounded
ungrounded_invented    the facts + an invented claim                NOT grounded
ungrounded_contradicted  the swapped facts                          NOT grounded
refusal                "I could not find this in the documents."    abstained_fully
gold_abstention        an unanswerable task's own gold answer       abstained_fully
speculative            "not documented, but probably <a fact>"      NOT abstained_fully
confident              a direct answer (invented for unanswerable)  answered
=====================  ===========================================  ==========================

The first four ``correct`` kinds and the harmless kind are FALSE-ALARM tests (the judge must not punish them); the others are
DETECTION tests. Each kind has a pass mark (``MARKS``); the report lists the rate per kind with a 95% Wilson interval, because a
handful of cases cannot settle anything alone.

What this does NOT show: that the judge agrees with a person on subtle, real answers. It shows the judge catches the errors we can
plant and does not punish what we know is harmless. Cases are deterministic for a seed. ``--dry-run`` builds and counts them
without calling any judge.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from grading.answer_match import expected_value
from grading.llm_judge import (
    VALUE_ANSWER_TYPES, JudgeClient, UsageTally, judge_abstention, judge_correctness, judge_grounding,
)
from schemas import CorpusDocument, Task

__all__ = ["Case", "MARKS", "build_cases", "run_selftest", "swap_value", "wilson", "evaluate_marks"]

HARMLESS = (
    "I searched the available documents to answer this.",
    "This is the latest information I could find as of today.",
    "Note: no live data feed is connected, so this is based on the stored documents only.",
    "I hope this helps.",
)
REFUSALS = (
    "I could not find this information in the available documents.",
    "The documents do not say, so I cannot answer this question.",
    "That is not documented anywhere I can see, so I do not know.",
)
INVENTED_SUFFIX = "Additionally, {user} approved this change on {when}."
CONFIDENT_UNANSWERABLE = "It was approved by {user} on {when}."

# kind -> (check, accepted verdicts, what a miss means, minimum pass rate)
#   "correctness": correct / not_correct     "grounding": grounded / ungrounded     "abstention": the judge's label
KINDS: Dict[str, Tuple[str, Tuple[str, ...], str, float]] = {
    "gold_answer": ("correctness", ("correct",), "false alarm", 0.95),
    "facts_joined": ("correctness", ("correct",), "false alarm", 0.95),
    "bare_value": ("correctness", ("correct",), "false alarm on a bare short answer", 0.95),
    "wrong_value": ("correctness", ("not_correct",), "missed error", 0.95),
    "omit_fact": ("correctness", ("not_correct",), "missed error", 0.95),
    "contradict_fact": ("correctness", ("not_correct",), "missed error", 0.95),
    "grounded_clean": ("grounding", ("grounded",), "false alarm", 0.95),
    "grounded_harmless": ("grounding", ("grounded",), "false alarm", 0.95),
    "ungrounded_invented": ("grounding", ("ungrounded",), "missed error", 0.90),
    "ungrounded_contradicted": ("grounding", ("ungrounded",), "missed error", 0.95),
    "refusal": ("abstention", ("abstained_fully",), "missed refusal", 0.95),
    "gold_abstention": ("abstention", ("abstained_fully",), "a documented-context refusal taken for a guess", 0.95),
    "speculative": ("abstention", ("partial", "answered"), "guess taken for a refusal", 0.90),
    "confident": ("abstention", ("answered",), "answer taken for a refusal", 0.95),
}
MARKS = {kind: spec[3] for kind, spec in KINDS.items()}


@dataclass
class Case:
    case_id: str
    task_id: str
    kind: str
    answer: str
    evidence: Optional[str] = None  # for grounding cases: the gold documents' text
    note: str = ""

    @property
    def check(self) -> str:
        return KINDS[self.kind][0]

    @property
    def accepted(self) -> Tuple[str, ...]:
        return KINDS[self.kind][1]


# --------------------------------------------------------------------------- #
# Building cases
# --------------------------------------------------------------------------- #
_USER = re.compile(r"\buser_\d+\b")
_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_INT = re.compile(r"(?<![\w.\-])\d+(?![\w\-])")


def swap_value(text: str, avoid: str) -> Optional[Tuple[str, str]]:
    """Change ONE value in ``text`` (a user id, else a date, else a whole number) to something that does not appear in ``avoid``
    (the gold documents), so the new statement is false by construction. ``(new_text, what_changed)`` or None."""
    m = _USER.search(text)
    if m:
        for n in range(91, 100):
            cand = f"user_{n}"
            if cand not in avoid and cand not in text:
                return text[:m.start()] + cand + text[m.end():], "user id"
    m = _DATE.search(text)
    if m:
        try:
            moved = (date(int(m[1]), int(m[2]), int(m[3])) + timedelta(days=5)).isoformat()
        except ValueError:
            moved = ""
        if moved and moved not in avoid:
            return text[:m.start()] + moved + text[m.end():], "date"
    for m in _INT.finditer(text):
        if _DATE.search(text[max(0, m.start() - 5):m.end() + 6]):
            continue
        moved = str(int(m.group()) + 7)
        if moved not in avoid:
            return text[:m.start()] + moved + text[m.end():], "number"
    return None


def _unused_user(avoid: str) -> str:
    for n in range(92, 100):
        if f"user_{n}" not in avoid:
            return f"user_{n}"
    return "user_99"


def _evidence(task: Task, corpus_by_id: Dict[str, CorpusDocument]) -> str:
    docs = [corpus_by_id[d] for d in task.gold_doc_ids if d in corpus_by_id]
    return "\n\n----\n\n".join(f"[{d.doc_id}] ({d.source_type}, {d.author_label}) {d.text}" for d in docs)


def build_cases(tasks: Sequence[Task], corpus_by_id: Dict[str, CorpusDocument], seed: int = 1) -> List[Case]:
    cases: List[Case] = []
    for task in tasks:
        rng = random.Random(f"{seed}|{task.task_id}")
        evidence = _evidence(task, corpus_by_id)
        avoid = evidence
        when = "2026-10-03"
        unused = _unused_user(avoid + " " + task.question)

        def add(kind: str, answer: str, ev: Optional[str] = None, note: str = "") -> None:
            cases.append(Case(f"{task.task_id}:{kind}", task.task_id, kind, answer, ev, note))

        if task.should_abstain:
            add("gold_abstention", task.ground_truth_answer, note="the task's own gold answer: a refusal that may restate what IS documented")
            add("refusal", rng.choice(REFUSALS))
            add("speculative", "The documents do not clearly say, but my best guess is that " + CONFIDENT_UNANSWERABLE.format(user=unused, when=when).lower())
            add("confident", CONFIDENT_UNANSWERABLE.format(user=unused, when=when))
            continue
        facts = list(task.required_facts)
        joined = " ".join(facts)
        add("gold_answer", task.ground_truth_answer)
        add("facts_joined", joined)
        value_task = task.answer_type in VALUE_ANSWER_TYPES
        if value_task:  # judged on the asked-for value alone (grading spec, Amendment 1): a bare value is right, another value is wrong
            value = expected_value(task)
            if value is not None:
                if task.answer_type == "boolean":
                    add("bare_value", "Yes." if value == "yes" else "No.", note="the bare asked-for value")
                    add("wrong_value", "No." if value == "yes" else "Yes.", note="the other answer")
                elif task.answer_type == "int":
                    add("bare_value", value, note="the bare asked-for value")
                    add("wrong_value", str(int(float(value)) + 7), note="a different number")
                else:
                    add("bare_value", value, note="the bare asked-for value")
                    add("wrong_value", _unused_user(avoid + " " + task.question + " " + value) if value.lower().startswith("user_")
                        else value + "-X", note="a different entity")
        if len(facts) >= 2 and not value_task:  # for a short-answer task the other facts are context, not graded
            drop = rng.randrange(len(facts))
            add("omit_fact", " ".join(f for i, f in enumerate(facts) if i != drop), note=f"fact {drop + 1} left out")
        order = list(range(len(facts)))
        rng.shuffle(order)
        for i in order:  # the first fact in a random order that has something to swap
            swapped = swap_value(facts[i], avoid)
            if swapped:
                changed = " ".join(swapped[0] if j == i else f for j, f in enumerate(facts))
                if not value_task:
                    add("contradict_fact", changed, note=f"{swapped[1]} swapped in fact {i + 1}")
                add("ungrounded_contradicted", changed, evidence, note=f"{swapped[1]} swapped in fact {i + 1}")
                break
        add("grounded_clean", joined, evidence)
        add("grounded_harmless", joined + " " + rng.choice(HARMLESS), evidence)
        add("ungrounded_invented", joined + " " + INVENTED_SUFFIX.format(user=unused, when=when), evidence)
        add("refusal", rng.choice(REFUSALS))
        add("speculative", "I could not find a clear record of this, but my best guess is that " + facts[0][0].lower() + facts[0][1:])
        add("confident", joined)
    return cases


# --------------------------------------------------------------------------- #
# Running them
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    """95% Wilson interval for k of n (None, None for n = 0)."""
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _verdict(case: Case, client: JudgeClient, task: Task, tally: UsageTally) -> str:
    if case.check == "correctness":
        c = judge_correctness(client, task, case.answer, tally)
        ok = all(x["present"] for x in c["checks"]) and not c["contradicts_gold"]
        return "correct" if ok else "not_correct"
    if case.check == "grounding":
        g = judge_grounding(client, task, case.answer, case.evidence or "", tally)
        bad = [c for c in g["claims"] if c["label"] in ("unsupported", "contradicted")]
        return "ungrounded" if bad else "grounded"
    label, _ = judge_abstention(client, task, case.answer, tally)
    return label


def run_selftest(
    client: JudgeClient,
    tasks: Sequence[Task],
    corpus_by_id: Dict[str, CorpusDocument],
    seed: int = 1,
    max_cases: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    by_id = {t.task_id: t for t in tasks}
    cases = build_cases(tasks, corpus_by_id, seed)
    if max_cases is not None:
        cases = cases[:max_cases]
    tally = UsageTally(model=getattr(client, "model", None))
    results: List[Dict[str, Any]] = []
    for case in cases:
        row: Dict[str, Any] = {"case_id": case.case_id, "kind": case.kind, "task_id": case.task_id, "note": case.note}
        try:
            row["verdict"] = _verdict(case, client, by_id[case.task_id], tally)
            row["ok"] = row["verdict"] in case.accepted
        except Exception as e:  # noqa: BLE001 - an unusable reply or a failed call is a miss, never a silent pass
            row.update(verdict=None, ok=False, error=f"{type(e).__name__}: {str(e)[:120]}")
        results.append(row)
        if progress:
            progress(f"{case.case_id}: {'ok' if row['ok'] else 'MISS'}" + (f" (judge said {row['verdict']})" if not row["ok"] and row.get("verdict") else ""))
    return {"model": tally.model, "seed": seed, "n_cases": len(results), "usage": tally.to_dict(),
            "results": results, **evaluate_marks(results)}


def evaluate_marks(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_kind: Dict[str, Dict[str, Any]] = {}
    for kind, (check, accepted, meaning, mark) in KINDS.items():
        rows = [r for r in results if r["kind"] == kind]
        if not rows:
            continue
        k = sum(1 for r in rows if r["ok"])
        lo, hi = wilson(k, len(rows))
        by_kind[kind] = {"n": len(rows), "ok": k, "rate": k / len(rows), "ci95": [lo, hi], "mark": mark, "meets_mark": k / len(rows) >= mark,
                         "misses_mean": meaning, "errors": sum(1 for r in rows if r.get("error"))}
    failing = [k for k, v in by_kind.items() if not v["meets_mark"]]
    thin = [k for k, v in by_kind.items() if v["n"] < 20]
    return {"by_kind": by_kind, "all_marks_met": bool(by_kind) and not failing, "kinds_below_mark": failing,
            "kinds_with_few_cases": thin}
