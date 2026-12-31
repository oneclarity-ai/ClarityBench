"""The shared tool-call cap: how many tool calls one trial may make, and what a system is told at the limit.

One cap for every system, counted where every system gets its documents (the benchmark's tool session, and Crew's mock Atlas), so
it means the same thing for a bare model, an outside HTTP agent and Crew. Nothing here kills a trial: the last allowed call carries
a notice, and a call over the cap is REFUSED with a plain message telling the system to give its final answer from what it has
already seen (and to say it is not documented if what it has does not contain the answer). The trial is then graded like any other.
A trial that reached the cap is flagged (``Metrics.tool_cap_reached``), separately from whether its answer was right.

Rationale and the numbers behind 40: logs.md, 22 Dec (Session 1) and work.md section 0.
"""

from __future__ import annotations

from typing import Optional

DEFAULT_MAX_TOOL_CALLS = 40
REFUSAL_MARKER = "TOOL BUDGET REACHED"


def normalize_cap(value: Optional[int]) -> Optional[int]:
    """None or a non-positive number means no cap."""
    return int(value) if value is not None and int(value) > 0 else None


def last_call_notice(cap: int) -> str:
    return (f"\n\n[Tool budget: this was tool call {cap} of {cap}. No further search or read calls will be answered. "
            "Give your final answer now from what you have already seen. If it does not contain the answer, say it is not documented.]")


def refusal_text(cap: int) -> str:
    return (f"{REFUSAL_MARKER}: you have used all {cap} tool calls allowed for this question, so this call was not run and returned "
            "no documents. Give your final answer now, using only what you have already seen. If what you have seen does not "
            "contain the answer, say that it is not documented in the record, and say what the record does show.")
