"""Deterministic graders: fast, free, objective (plan section 5.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

from grading.answer_match import check_answer
from schemas import DeterministicGrade, Task, Transcript


@dataclass
class Budgets:
    """Operational budgets; ``None`` disables a check."""

    max_tokens: Optional[int] = None
    max_latency_ms: Optional[float] = None


def citation_recall(cited: Iterable[str], gold: Iterable[str]) -> float:
    """|cited ∩ gold| / |gold|. Vacuously 1.0 when there is no gold evidence."""
    cited_s, gold_s = set(cited), set(gold)
    if not gold_s:
        return 1.0
    return len(cited_s & gold_s) / len(gold_s)


def citation_precision(cited: Iterable[str], gold: Iterable[str]) -> float:
    """|cited ∩ gold| / |cited|. Citing nothing is only 'precise' if nothing was needed."""
    cited_s, gold_s = set(cited), set(gold)
    if not cited_s:
        return 1.0 if not gold_s else 0.0
    return len(cited_s & gold_s) / len(cited_s)


_BOOL_WORDS = {"true", "false", "yes", "no"}
_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"}


def check_format(answer_type: str, final_answer: str) -> Optional[str]:
    """Return None if the answer is structurally valid, else a reason.

    The plan says the final answer is *extracted* from the agent's prose, so the check only asks that the
    answer contains something of the right kind; whether it is the right one is the judge's job.
    """
    answer = final_answer.strip()
    if not answer:
        return "empty final_answer"
    if answer_type in ("free_text", "entity_id"):
        return None
    words = [w.strip(".,;:!?\"'()").lower() for w in re.split(r"\s+", answer)]
    if answer_type == "boolean":
        if not any(w in _BOOL_WORDS for w in words):
            return "boolean answer must contain true/false/yes/no"
        return None
    if answer_type == "int":
        if not (re.search(r"\d", answer) or any(w in _NUMBER_WORDS for w in words)):
            return "int answer must contain a number"
        return None
    return f"unknown answer_type {answer_type!r}"


def retrieval_recall(opened: Iterable[str], gold: Iterable[str]) -> float:
    """|opened ∩ gold| / |gold|: did the agent actually open (read) the gold docs?

    Unlike ``citation_recall`` this reads the observed retrieval record, not what the agent claims it cited.
    Pass ``Transcript.opened_doc_ids()``. Vacuously 1.0 when there is no gold evidence.
    """
    opened_s, gold_s = set(opened), set(gold)
    if not gold_s:
        return 1.0
    return len(opened_s & gold_s) / len(gold_s)


def surfaced_recall(surfaced: Iterable[str], gold: Iterable[str]) -> float:
    """|surfaced ∩ gold| / |gold|: did the gold docs show up in any tool result, search listings included?

    The looser companion of ``retrieval_recall``; pass ``Transcript.retrieved_doc_ids()``. A big gap between
    the two means the agent answered from search snippets without opening the documents.
    Vacuously 1.0 when there is no gold evidence.
    """
    surfaced_s, gold_s = set(surfaced), set(gold)
    if not gold_s:
        return 1.0
    return len(surfaced_s & gold_s) / len(gold_s)


def check_budgets(transcript: Transcript, budgets: Budgets) -> List[str]:
    """Budget violations. A budget that cannot be checked (e.g. tokens unreported) is not a violation;
    see ``budget_notes`` for those."""
    problems: List[str] = []
    m = transcript.metrics
    # tokens is None when the system reported nothing: unknown is neither within nor over budget (never 0).
    if budgets.max_tokens is not None and m.tokens is not None and m.tokens > budgets.max_tokens:
        problems.append(f"tokens {m.tokens} > budget {budgets.max_tokens}")
    if budgets.max_latency_ms is not None and m.latency_ms > budgets.max_latency_ms:
        problems.append(f"latency_ms {m.latency_ms} > budget {budgets.max_latency_ms}")
    return problems


def budget_notes(transcript: Transcript, budgets: Budgets) -> List[str]:
    """Notes for budget checks that could not be enforced. Informational; they never fail a trial."""
    notes: List[str] = []
    if budgets.max_tokens is not None and transcript.metrics.tokens is None:
        notes.append("tokens unreported; token budget not enforced")
    return notes


_OBSERVED_TRACES = ("harness_observed", "server_observed")


def _trace_is_trusted(trace_source: Optional[str]) -> bool:
    """True only when the benchmark itself observed the retrievals. An agent-reported (or absent) record is
    never scored: an empty or self-declared record would otherwise turn into a silent 0.0 or 1.0."""
    return trace_source in _OBSERVED_TRACES


def grade_deterministic(
    task: Task, transcript: Transcript, budgets: Optional[Budgets] = None
) -> DeterministicGrade:
    notes: List[str] = []
    budgets = budgets or Budgets()

    # Abstaining answers are free-form by nature, so structural parsing is skipped.
    format_problem = None if task.should_abstain else check_format(
        task.answer_type, transcript.final_answer
    )
    if format_problem:
        notes.append(format_problem)

    budget_problems = check_budgets(transcript, budgets)
    notes.extend(budget_problems)
    notes.extend(budget_notes(transcript, budgets))

    # Retrieval record (contract v2). Recall is only meaningful when there is gold evidence to find and the
    # benchmark observed the retrievals itself; otherwise it stays None (never a made-up 0 or 1).
    trace_source = transcript.trace_source
    surfaced = transcript.retrieved_doc_ids()  # any tool result, search listings included
    retrieval = surfaced_score = None
    if not task.should_abstain and _trace_is_trusted(trace_source):
        retrieval = retrieval_recall(transcript.opened_doc_ids(), task.gold_doc_ids)  # documents actually opened
        surfaced_score = surfaced_recall(surfaced, task.gold_doc_ids)
    if trace_source == "agent_reported":
        notes.append("retrieval record is agent-reported")
    elif trace_source in _OBSERVED_TRACES:
        # Soft diagnostic only: a citation to a doc the tools never returned is suspicious, but it changes no score.
        surfaced_s = set(surfaced)
        never_retrieved = list(dict.fromkeys(d for d in transcript.cited_doc_ids if d not in surfaced_s))
        if never_retrieved:
            notes.append("cited but never retrieved: " + ", ".join(never_retrieved))

    # Code-decided correctness (boolean / int / entity_id with an unambiguous expected value and answer); else the judge decides.
    answer = check_answer(task, transcript.final_answer)
    if answer.status == "ambiguous" and not format_problem:  # an invalid format already says why
        notes.append(f"answer not decided by code: {answer.reason}")

    return DeterministicGrade(
        answer_check=answer.status,
        extracted_value=answer.extracted,
        # Abstention tasks have no gold evidence, so citations are not scored there (n/a).
        citation_recall=None if task.should_abstain
        else citation_recall(transcript.cited_doc_ids, task.gold_doc_ids),
        citation_precision=None if task.should_abstain
        else citation_precision(transcript.cited_doc_ids, task.gold_doc_ids),
        format_valid=format_problem is None,
        within_budget=not budget_problems,
        notes=notes,
        retrieval_recall=retrieval,
        surfaced_recall=surfaced_score,
    )
