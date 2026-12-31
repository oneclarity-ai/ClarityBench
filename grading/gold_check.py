"""Preflight for the gold answers: does the grader accept the right answer when it is given bare?

Found on 22 Dec 2026: short-answer tasks (yes/no, number, person, ticket) failed correct answers because ``required_facts`` repeated the
question's own background. This check catches that class of problem BEFORE a run is graded. It is code only (no judge, no cost):

* **hard problem** (``problems``): the task's value can be derived, but the bare value (``Yes``, ``110``, ``user_10``) is not graded
  ``correct``, or a changed bare value (the other yes/no, the number plus one) is not graded ``incorrect``. The grader is wrong or
  the gold is internally inconsistent.
* **needs a value** (``needs_value``): a short-answer task whose value cannot be derived from the gold sentence (a ticket id, a hedged
  number such as "up to 10", several candidates). The judge decides these on the asked-for value; adding ``answer_value`` to the task
  lets code decide them too.
* **context in the facts** (``context_facts``): a short-answer task with more than one required fact. Those facts are context, not the
  asked-for value, and no longer decide the outcome (the judge is asked only for the value); the count is reported so Session 2 can trim them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from grading.answer_match import check_answer, expected_value
from grading.llm_judge import VALUE_ANSWER_TYPES
from schemas import Task


def _bare(task: Task, value: str) -> str:
    return {"yes": "Yes", "no": "No"}.get(value, value) if task.answer_type == "boolean" else value


def _changed(task: Task, value: str) -> str | None:
    if task.answer_type == "boolean":
        return "No" if value == "yes" else "Yes"
    if task.answer_type == "int":
        try:
            return str(int(value) + 1)
        except ValueError:
            return None
    return "user_99" if value.lower().startswith("user_") else None


def check_gold(tasks: Sequence[Task]) -> Dict[str, Any]:
    problems: List[str] = []
    needs_value: List[str] = []
    context_facts: List[str] = []
    n_value_tasks = n_code_decidable = 0
    for t in tasks:
        if t.should_abstain or t.answer_type not in VALUE_ANSWER_TYPES:
            continue
        n_value_tasks += 1
        if len(t.required_facts) > 1:
            context_facts.append(t.task_id)
        value = expected_value(t)
        if value is None:
            needs_value.append(t.task_id)
            continue
        n_code_decidable += 1
        if check_answer(t, _bare(t, value)).status != "correct":
            problems.append(f"{t.task_id}: the bare value is not graded correct")
        wrong = _changed(t, value)
        if wrong is not None and check_answer(t, wrong).status != "incorrect":
            problems.append(f"{t.task_id}: a changed value is not graded incorrect")
    return {"n_tasks": len(tasks), "n_value_tasks": n_value_tasks, "n_code_decidable": n_code_decidable,
            "problems": problems, "needs_value": needs_value, "context_facts": context_facts, "ok": not problems}


def format_report(report: Dict[str, Any]) -> str:
    lines = [f"gold check: {report['n_value_tasks']} short-answer tasks; code can decide {report['n_code_decidable']}, "
             f"the judge decides {len(report['needs_value'])} (no derivable value: add answer_value to settle them in code); "
             f"{len(report['context_facts'])} list extra context facts (not graded for these tasks)"]
    lines += [f"  PROBLEM {p}" for p in report["problems"]]
    return "\n".join(lines)
