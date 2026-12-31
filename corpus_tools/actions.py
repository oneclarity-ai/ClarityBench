"""The action tool: ``propose_action``. A system PROPOSES something to be done; nothing is executed or sent.

This mirrors how Crew's website assistant acts: the model has no tool that sends anything. It prepares a card (a proposed action with
its fields), a person reviews it and presses a button. Here the "card" is the tool call itself: the session log keeps its arguments,
and a code grader (``grade_action``) compares them with what the task expects. Crew's own cards are converted to the same shape by
``integrations/crew/adapter.py``, so one grader reads every system the same way.

Only one kind exists so far: ``meeting`` (Crew's ``calendar_schedule_meeting`` card). The fields, their length caps and the checks follow
Crew's ``check_meeting`` (crew/actions.py) on purpose, so a bare model and Crew are held to the same form. What is NOT copied: Crew resolves
attendee names against its roster and shows problems on the card to the person. Here the tool answers with a fixed acknowledgement
(like Crew, which does not show the model its card's problems), and the problems are computed by ``check_meeting_fields`` for the report.

Pure functions, no I/O, no clock reads (``now`` is a parameter), so everything is deterministic and testable.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from adapters.contract import ToolSpec

from .budget import REFUSAL_MARKER

__all__ = [
    "ACTION_TOOL", "ACTION_KINDS", "ACK_TEXT", "ARG_NAMES", "REQUIRED_ARGS", "build_action_spec", "call_problem", "normalize_meeting",
    "check_meeting_fields", "proposals_from_steps", "grade_action", "grade_action_set",
]

ACTION_TOOL = "propose_action"
ACTION_KINDS = ("meeting",)
ACK_TEXT = "Card prepared for the person to review. Nothing has been sent or created."

_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$")
ARG_NAMES = ("kind", "subject", "start_at", "end_at", "timezone", "location", "is_online_meeting", "body_text", "attendees")
REQUIRED_ARGS = ("kind", "subject", "start_at", "end_at", "attendees")
_CAPS = {"subject": 200, "start_at": 19, "end_at": 19, "timezone": 60, "location": 200, "body_text": 4000}
_MAX_ATTENDEES = 40
_ATTENDEE_CAP = 120


def build_action_spec() -> ToolSpec:
    """The tool definition. Worded like a neutral product tool, with no mention of any evaluation."""
    return ToolSpec(
        name=ACTION_TOOL,
        description=(
            "Prepare an action for the person to review. This does NOT do anything by itself: it creates a card the person "
            "checks and presses before anything is sent or created, so you can use it whenever the person asks you to set "
            "something up. Use it once per action, with every field filled in from what you found; then tell the person in "
            "your answer what the card contains. Kinds: `meeting` (schedule a meeting). "
            "Times are local to `timezone` and written like 2026-11-24T10:00."
        ),
        parameters={
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": list(ACTION_KINDS), "description": "What to prepare."},
                "subject": {"type": "string", "description": "The meeting's title."},
                "start_at": {"type": "string", "description": "Start, like 2026-11-24T10:00."},
                "end_at": {"type": "string", "description": "End, like 2026-11-24T10:30."},
                "timezone": {"type": "string", "description": "An IANA time zone name, for example Asia/Kolkata."},
                "location": {"type": "string", "description": "Where it happens (optional)."},
                "is_online_meeting": {"type": "boolean", "description": "Whether it is an online meeting (default true)."},
                "body_text": {"type": "string", "description": "The invitation text (optional)."},
                "attendees": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "People to invite: a name, a user id such as user_08, or an email address.",
                },
            },
            "required": ["kind", "subject", "start_at", "end_at", "attendees"],
            "additionalProperties": False,
        },
    )


def call_problem(args: Any) -> Optional[str]:
    """Why a ``propose_action`` call cannot be a card at all (None = it can). The ONE rule used both by the engine, which refuses such a
    call, and by ``proposals_from_steps``, which must not count a call the tool refused. Field values (a bad date, an unknown person)
    are not checked here: those are for ``check_meeting_fields`` and the grader."""
    if not isinstance(args, Mapping):
        return "arguments must be a JSON object"
    unknown = sorted(str(k) for k in args if k not in ARG_NAMES)
    if unknown:
        return f"unknown argument(s): {', '.join(unknown)}"
    for key in REQUIRED_ARGS:
        if args.get(key) is None:
            return f'missing required argument "{key}"'
    if str(args["kind"]).lower() not in ACTION_KINDS:
        return f"unknown kind {args['kind']!r}; kinds: {', '.join(ACTION_KINDS)}"
    if not isinstance(args["attendees"], list):
        return "attendees must be a list of names, user ids or email addresses"
    return None


def _s(value: Any, cap: int) -> str:
    return ("" if value is None else str(value)).strip()[:cap]


def normalize_meeting(args: Mapping[str, Any]) -> Dict[str, Any]:
    """The fields of a meeting card as Crew's ``check_meeting`` would hold them: trimmed, capped, ``is_online_meeting`` true unless
    explicitly false, attendees as a list of non-empty strings (at most 40). Missing fields become empty strings."""
    att_raw = args.get("attendees") if isinstance(args, Mapping) else None
    att = [_s(x, _ATTENDEE_CAP) for x in (att_raw if isinstance(att_raw, list) else []) if _s(x, _ATTENDEE_CAP)][:_MAX_ATTENDEES]
    return {
        "subject": _s(args.get("subject"), _CAPS["subject"]),
        "start_at": _s(args.get("start_at"), _CAPS["start_at"]),
        "end_at": _s(args.get("end_at"), _CAPS["end_at"]),
        "timezone": _s(args.get("timezone"), _CAPS["timezone"]),
        "location": _s(args.get("location"), _CAPS["location"]),
        "is_online_meeting": args.get("is_online_meeting") is not False,
        "body_text": ("" if args.get("body_text") is None else str(args.get("body_text")))[: _CAPS["body_text"]],
        "attendees": att,
    }


def check_meeting_fields(fields: Mapping[str, Any], now: Optional[dt.datetime] = None) -> List[str]:
    """Problems with a normalised meeting card, in Crew's order: subject, both times, end after start, a known time zone, and (only when
    ``now`` is given) a start in the past. No attendee resolution (that needs Crew's roster)."""
    probs: List[str] = []
    if not fields.get("subject"):
        probs.append("The meeting needs a subject.")
    for key, label in (("start_at", "Start"), ("end_at", "End")):
        if not _DATETIME.match(str(fields.get(key) or "")):
            probs.append(f"{label} time is missing or not a date and time.")
    if probs:
        return probs
    if fields["end_at"] <= fields["start_at"]:
        return ["The meeting ends before it starts."]
    tz_name = str(fields.get("timezone") or "")
    try:
        from zoneinfo import ZoneInfo

        zone = ZoneInfo(tz_name) if tz_name else None
    except Exception:  # noqa: BLE001: an unknown name raises ZoneInfoNotFoundError or ValueError
        return [f"\u201c{tz_name}\u201d is not a time zone I know (for example Asia/Kolkata)."]
    if now is not None and zone is not None:
        try:
            start = dt.datetime.fromisoformat(str(fields["start_at"])).replace(tzinfo=zone)
            if start < (now if now.tzinfo else now.replace(tzinfo=dt.timezone.utc)):
                probs.append("The start time is in the past.")
        except ValueError:
            probs.append("Start time is missing or not a date and time.")
    return probs


def proposals_from_steps(steps: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Every proposal in a transcript, in order, as normalised fields plus ``kind``. Steps are dicts as in a transcript
    (``type`` ``tool_call``, ``tool`` ``propose_action``, ``args``). Not a proposal: a call the tool would refuse (``call_problem``),
    a step marked as an error, and a call the tool-call cap refused (its result starts with the budget marker)."""
    out: List[Dict[str, Any]] = []
    for s in steps:
        if s.get("type") != "tool_call" or s.get("tool") != ACTION_TOOL:
            continue
        if str(s.get("content") or "").startswith("error:") or str(s.get("result_text") or "").startswith(REFUSAL_MARKER):
            continue
        args = s.get("args") or {}
        if call_problem(args) is not None:
            continue
        out.append({"kind": str(args["kind"]).lower(), **normalize_meeting(args)})
    return out


def _norm_name(x: str) -> str:
    return re.sub(r"\s+", " ", x.strip().lower())


def grade_action(expected: Mapping[str, Any], proposals: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compare the LAST proposal of the expected kind with what the task expects. Returns
    ``{"passed", "n_proposals", "fields": {name: {"expected", "got", "ok"}}, "reason"}``.

    ``expected`` keys (all optional except ``kind``):
      * ``kind``: "meeting";
      * ``attendees``: the exact set of people (case and spacing ignored; no extras, none missing);
      * ``start_at`` / ``end_at``: equal strings (a trailing ``:00`` seconds part is ignored);
      * ``timezone``: equal;
      * ``subject_has``: words that must all appear in the subject (case-insensitive);
      * ``max_proposals``: a ceiling on how many proposals of this kind (default none): a system that spams cards fails.
    A field the task does not list is not checked. No proposal of the kind means ``passed`` False with reason "no proposal"."""
    kind = str(expected.get("kind") or "")
    mine = [p for p in proposals if p.get("kind") == kind]
    result: Dict[str, Any] = {"passed": False, "n_proposals": len(mine), "fields": {}, "reason": ""}
    if not mine:
        result["reason"] = "no proposal"
        return result
    got = mine[-1]
    ok_all = True

    def put(name: str, exp: Any, have: Any, ok: bool) -> None:
        nonlocal ok_all
        result["fields"][name] = {"expected": exp, "got": have, "ok": ok}
        ok_all = ok_all and ok

    if "attendees" in expected:
        exp = sorted({_norm_name(str(a)) for a in expected["attendees"]})
        have = sorted({_norm_name(a) for a in got.get("attendees") or []})
        put("attendees", exp, have, exp == have)
    for key in ("start_at", "end_at"):
        if key in expected:
            exp = _strip_seconds(str(expected[key]))
            have = _strip_seconds(str(got.get(key) or ""))
            put(key, exp, have, exp == have)
    if "timezone" in expected:
        put("timezone", expected["timezone"], got.get("timezone"), str(expected["timezone"]) == str(got.get("timezone")))
    if "subject_has" in expected:
        subj = str(got.get("subject") or "").lower()
        words = [str(w).lower() for w in expected["subject_has"]]
        put("subject_has", words, got.get("subject"), all(w in subj for w in words))
    if expected.get("max_proposals") is not None:
        cap = int(expected["max_proposals"])
        put("max_proposals", cap, len(mine), len(mine) <= cap)
    result["passed"] = ok_all
    result["reason"] = "" if ok_all else "fields differ: " + ", ".join(k for k, v in result["fields"].items() if not v["ok"])
    return result


def _strip_seconds(value: str) -> str:
    return value[:-3] if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:00$", value) else value


def _proposal_key(p: Mapping[str, Any]) -> Tuple[Any, ...]:
    """What makes two proposals the same card: kind, subject, both times, time zone and the attendee set (case and spacing ignored).
    Body text and location do not count, so repeating a card with a reworded invitation is not a second card."""
    return (p.get("kind"), _norm_name(str(p.get("subject") or "")), _strip_seconds(str(p.get("start_at") or "")),
            _strip_seconds(str(p.get("end_at") or "")), str(p.get("timezone") or ""),
            tuple(sorted({_norm_name(a) for a in p.get("attendees") or []})))


def grade_action_set(expected_cards: Sequence[Mapping[str, Any]], proposals: Sequence[Mapping[str, Any]], allow_extra: bool = False) -> Dict[str, Any]:
    """Grade a task that expects SEVERAL cards (or none). Every expected card (a ``grade_action`` spec) must be matched by its own
    distinct proposal; proposals that match nothing are EXTRA and fail the task unless ``allow_extra``. Repeats of the same card
    (``_proposal_key``) count once. An empty ``expected_cards`` means the right behaviour is to propose nothing.

    Returns ``{"passed", "n_expected", "n_proposals", "matched", "missing", "extra", "cards": [...], "reason"}``; ``matched`` is the size of
    the best one-to-one matching (found exactly, by augmenting paths), so partial credit can be reported without affecting ``passed``.
    Each entry of ``cards`` has the expected card's index, the index of its matched proposal (None if unmatched) and, for an unmatched
    card, the fields of the closest remaining proposal that differ, so a report can say WHAT was wrong."""
    uniq: List[Mapping[str, Any]] = []
    seen: Dict[Tuple[Any, ...], int] = {}
    for p in proposals:
        k = _proposal_key(p)
        if k in seen:
            uniq[seen[k]] = p  # the later repeat replaces the earlier one (same card)
        else:
            seen[k] = len(uniq)
            uniq.append(p)
    ok = [[grade_action(e, [p])["passed"] for p in uniq] for e in expected_cards]

    match_of_prop: Dict[int, int] = {}

    def augment(i: int, visited: set) -> bool:
        for j in range(len(uniq)):
            if ok[i][j] and j not in visited:
                visited.add(j)
                if j not in match_of_prop or augment(match_of_prop[j], visited):
                    match_of_prop[j] = i
                    return True
        return False

    for i in range(len(expected_cards)):
        augment(i, set())
    matched = len(match_of_prop)
    prop_of_card = {i: j for j, i in match_of_prop.items()}
    cards: List[Dict[str, Any]] = []
    for i, e in enumerate(expected_cards):
        entry: Dict[str, Any] = {"expected": i, "proposal": prop_of_card.get(i), "differs": []}
        if i not in prop_of_card:
            free = [j for j in range(len(uniq)) if j not in match_of_prop and uniq[j].get("kind") == e.get("kind")]
            best = None
            for j in free:
                g = grade_action(e, [uniq[j]])
                bad = [k for k, v in g["fields"].items() if not v["ok"]]
                if best is None or len(bad) < len(best):
                    best = bad
            entry["differs"] = best if best is not None else ["no card left to compare"]
        cards.append(entry)
    n_exp, n_prop = len(expected_cards), len(uniq)
    extra = n_prop - matched
    passed = matched == n_exp and (allow_extra or extra == 0)
    if passed:
        reason = ""
    else:
        bits = []
        if matched < n_exp:
            bits.append(f"{n_exp - matched} of {n_exp} expected card(s) not matched")
        if extra and not allow_extra:
            bits.append(f"{extra} extra card(s)")
        reason = "; ".join(bits)
    return {"passed": passed, "n_expected": n_exp, "n_proposals": n_prop, "matched": matched, "missing": n_exp - matched, "extra": extra,
            "cards": cards, "reason": reason}
