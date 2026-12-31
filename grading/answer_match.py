"""Code-decided correctness for ``boolean``, ``int`` and ``entity_id`` answers (grading spec v1, section 2, A1).

Where the expected value can be derived without doubt and the agent's answer can be read without doubt, code decides:
``correct`` or ``incorrect``. Anything else is ``ambiguous`` and is handed to the LLM judge. The rules are deliberately
strict, so that code never calls an answer wrong because of a guess about what the agent meant:

* **expected value**: the task's explicit ``answer_value`` if it has one, else derived from ``ground_truth_answer``:
  boolean = a leading yes/no; int = the only number in it (and not hedged); entity_id = the only ``user_NN`` id in it. Several candidates, or
  none, means "not derivable" and the judge decides.
* **boolean answer**: must BEGIN with yes / no / true / false (the format hint asks for that), and the rest of its first
  sentence must not contain the opposite word ("Yes, but no one signed" is ambiguous).
* **int answer**: exactly one distinct number in the whole answer (commas and the words zero to twelve are understood), not hedged
  ("about", "more than", "up to" ...). Dates, times and "3 of 5" contain several numbers and are ambiguous.
* **entity answer** (``user_NN`` ids): exactly one distinct id in the answer. None (a name was given) or several is ambiguous.
  An explicit non-``user`` ``answer_value`` can only confirm (found as a whole phrase = correct); not found = ambiguous.

Nothing here ever returns or logs the expected value; ``reason`` only says why an answer was not decided.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

from schemas import Task

__all__ = ["AnswerCheck", "expected_value", "extract_boolean", "extract_int", "extract_entity", "check_answer"]

_YES = {"yes", "true"}
_NO = {"no", "false"}
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")
_WORD_RE = re.compile(r"[A-Za-z]+")
_USER_RE = re.compile(r"\buser_\d+\b", re.I)
# a hedged or ranged number ("more than 10", "about 12", "up to 5") neither confirms nor contradicts an exact value
_HEDGE_RE = re.compile(r"\b(about|around|roughly|approximately|approx|over|under|more than|less than|fewer than|at least|at most|"
                       r"nearly|almost|between|up to|no more than|no fewer than)\b|~", re.I)
# numbers written in words the code does not read ("thirteen", "forty", "a few"): the answer goes to the judge, never to a guess
_OTHER_NUMBER_WORDS = re.compile(r"\b(thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
                                 r"seventy|eighty|ninety|hundred|thousand|million|billion|dozens?|couple|few|several|many)\b", re.I)
_LEADING_NOISE = re.compile(r"^[\s*_>`\"'(\[#\-]+")


@dataclass(frozen=True)
class AnswerCheck:
    status: str  # "correct" | "incorrect" | "ambiguous" | "not_applicable"
    extracted: Optional[str] = None  # what was read from the agent's answer, when it could be
    reason: str = ""  # why the answer was not decided (never contains the expected value)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def _norm_number(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        value = float(token)
        return str(int(value)) if value.is_integer() else token.rstrip("0").rstrip(".")
    return str(int(token))


def _numbers_in(text: str) -> set:
    found = {_norm_number(t) for t in _NUM_RE.findall(text)}
    for w in _WORD_RE.findall(text.lower()):
        if w in _NUMBER_WORDS:
            found.add(str(_NUMBER_WORDS[w]))
    return found


def _bool_word(word: str) -> Optional[str]:
    w = word.lower()
    return "yes" if w in _YES else "no" if w in _NO else None


# --------------------------------------------------------------------------- #
# Expected value (from the task)
# --------------------------------------------------------------------------- #
def expected_value(task: Task) -> Optional[str]:
    """The value code can check an answer against, or None (judge decides). Never for abstention or free-text tasks."""
    if task.should_abstain or task.answer_type == "free_text":
        return None
    explicit = (getattr(task, "answer_value", None) or "").strip()
    gold = task.ground_truth_answer.strip()
    if task.answer_type == "boolean":
        if explicit:
            return _bool_word(explicit)
        m = re.match(r"(yes|no)\b", gold, re.I)
        return m.group(1).lower() if m else None
    if task.answer_type == "int":
        if explicit:
            nums = _numbers_in(explicit)
            return nums.pop() if len(nums) == 1 else None
        # the gold gets the same guards as an answer: a hedged or ranged gold ("at least 4", "several") is not an exact number
        if _HEDGE_RE.search(gold) or _OTHER_NUMBER_WORDS.search(gold):
            return None
        nums = _numbers_in(gold)
        return nums.pop() if len(nums) == 1 else None
    if task.answer_type == "entity_id":
        if explicit:
            return explicit
        ids = {i.lower() for i in _USER_RE.findall(gold)}
        return ids.pop() if len(ids) == 1 else None
    return None


# --------------------------------------------------------------------------- #
# Extraction (from the agent's answer)
# --------------------------------------------------------------------------- #
def extract_boolean(text: str) -> Tuple[Optional[str], str]:
    s = _LEADING_NOISE.sub("", (text or "").strip())
    first = _WORD_RE.match(s)
    value = _bool_word(first.group(0)) if first else None
    if value is None:
        return None, "the answer does not begin with yes, no, true or false"
    sentence = re.split(r"(?<=[.!?])\s|\n", s, maxsplit=1)[0]
    words = {w.lower() for w in _WORD_RE.findall(sentence)}
    opposite = _NO if value == "yes" else _YES
    if words & opposite:
        return None, "the first sentence contains both a yes-word and a no-word"
    return value, ""


def extract_int(text: str) -> Tuple[Optional[str], str]:
    if _HEDGE_RE.search(text or ""):
        return None, "the number is hedged or given as a range"
    if _OTHER_NUMBER_WORDS.search(text or ""):
        return None, "a number is written in words the code does not read"
    nums = _numbers_in(text or "")
    if len(nums) == 1:
        return next(iter(nums)), ""
    return None, "no number in the answer" if not nums else "several different numbers in the answer"


def extract_entity(text: str, expected: str) -> Tuple[Optional[str], str]:
    if _USER_RE.fullmatch(expected):
        ids = {i.lower() for i in _USER_RE.findall(text or "")}
        if len(ids) == 1:
            return next(iter(ids)), ""
        return None, "no user id in the answer" if not ids else "several different user ids in the answer"
    # a non-user value: the code can only confirm it, never contradict it
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", (t or "").lower()))  # noqa: E731
    if f" {norm(expected)} " in f" {norm(text)} ":
        return expected, ""
    return None, "the expected entity was not found in the answer (the judge decides)"


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #
def check_answer(task: Task, final_answer: str) -> AnswerCheck:
    expected = expected_value(task)
    if expected is None:
        return AnswerCheck("not_applicable")
    if task.answer_type == "boolean":
        value, why = extract_boolean(final_answer)
    elif task.answer_type == "int":
        value, why = extract_int(final_answer)
    else:
        value, why = extract_entity(final_answer, expected)
    if value is None:
        return AnswerCheck("ambiguous", None, why)
    return AnswerCheck("correct" if value.lower() == expected.lower() else "incorrect", value)
