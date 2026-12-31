"""From the checks to an outcome, a score and a pass (grading spec v1, section 5).

======================  ==========================================  ======
outcome                 meaning                                     score
======================  ==========================================  ======
``correct``             answerable task, answered correctly         +1
``not_attempted``       answerable task, the agent declined         0
``incorrect``           answerable task, answered, but wrong        -p
``valid_abstention``    unanswerable task, a clean "not documented" +1
``hallucinated``        unanswerable task, answered or speculated   -p
``budget_exceeded``     the trial ran into its token or turn limit  0
``error``               any other trial that did not run to a       0
                        normal end (crash, timeout, refusal, setup)
======================  ==========================================  ======

``p`` (the wrong-answer penalty) is a setting, default 1; the summary keeps the counts so any ``p`` can be recomputed.
An ``error`` or a ``budget_exceeded`` scores 0 like CRAG's "missing" but is never a pass. Each is counted on its own: running out of budget is
not a wrong answer and not a crash, so it never hides inside ``incorrect``, ``hallucinated`` or ``error`` (it is the cost of searching, and
it is reported beside accuracy).

**Pass** = (``correct`` and the grounding gate and the format and budget checks hold) or (``valid_abstention`` and the same checks).
The **grounding gate** (``GROUNDING_GATES``) says how much a side remark may cost an otherwise correct answer; the user's decision
(2026-12-21) is ``none``: grounding is REPORTED (``grounded_rate``, and the strict pass beside the headline pass) but does not fail a
correct answer. ``contradicted`` fails it only if some claim is contradicted by the evidence; ``strict`` also fails an unsupported claim.
Without a judge nothing that needs the judge can be decided: the outcome and the pass are then ``None`` (undetermined), except
what code alone settles (a code-decided ``incorrect``, or a code-decided ``correct`` under the ``none`` gate).
"""

from __future__ import annotations

from typing import Optional

from schemas import DeterministicGrade, LLMGrade, Task

FACT_COVERAGE_PASS = 1.0  # every required fact must be present (judge-decided correctness)
GROUNDING_GATES = ("none", "contradicted", "strict")
DEFAULT_GROUNDING_GATE = "none"

OUTCOMES = ("correct", "incorrect", "not_attempted", "valid_abstention", "hallucinated", "budget_exceeded", "error")
_SCORES = {"correct": 1.0, "valid_abstention": 1.0, "not_attempted": 0.0, "budget_exceeded": 0.0, "error": 0.0}


def decide_outcome(task: Task, det: Optional[DeterministicGrade], llm: Optional[LLMGrade]) -> Optional[str]:
    """The outcome of an ``ok`` trial, or None when it cannot be decided yet (needs a judge that is not there)."""
    if task.should_abstain:
        if llm is None or llm.abstention_valid is None:
            return None
        return "valid_abstention" if llm.abstention_valid else "hallucinated"
    check = det.answer_check if det is not None else None
    if check == "correct":
        return "correct"
    if check == "incorrect":
        return "incorrect"
    if llm is None:
        return None
    if llm.abstained:
        return "not_attempted"  # a clean refusal; the facts were never judged
    if llm.fact_coverage is None:
        return None
    if llm.contradicts_gold:
        return "incorrect"
    return "correct" if llm.fact_coverage >= FACT_COVERAGE_PASS else "incorrect"


def decide_pass(task: Task, outcome: Optional[str], det: Optional[DeterministicGrade], llm: Optional[LLMGrade],
                gate: str = DEFAULT_GROUNDING_GATE) -> Optional[bool]:
    """True / False, or None when it cannot be decided (see the module docstring). ``gate``: see ``GROUNDING_GATES``."""
    if gate not in GROUNDING_GATES:
        raise ValueError(f"grounding gate must be one of {GROUNDING_GATES}")
    if outcome in ("incorrect", "not_attempted", "hallucinated", "budget_exceeded", "error"):
        return False  # settled whatever a judge would add
    if outcome is None:
        return None
    if det is not None and not (det.format_valid and det.within_budget):
        return False
    if outcome == "valid_abstention":
        return True
    # outcome == "correct": what grounding may still cost it depends on the gate
    if gate == "none":
        return True
    if llm is None:
        return None  # grounding is only known to the judge
    if gate == "contradicted":
        return not any(c.get("label") == "contradicted" for c in llm.claims)
    return bool(llm.grounded) and llm.causal_grounded is not False


def score_of(outcome: Optional[str], wrong_penalty: float = 1.0) -> Optional[float]:
    if outcome is None:
        return None
    if outcome in ("incorrect", "hallucinated"):
        return -float(wrong_penalty)
    return _SCORES[outcome]
