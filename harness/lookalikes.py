"""Near-miss lookalike documents, made by mechanical edits of real documents (no model writes any text).

A lookalike is a copy of a GOLD document of an answerable task with exactly the things the question pins changed:
* every date in the document is shifted by the same whole number of weeks (so the weekday and the internal timeline stay
  consistent), which moves the question's anchor dates away: the copy reads like the same recurring meeting or storyline on another day;
* the persons the gold answer names (``user_NN``) are replaced, in the text and the attendee list, by other persons.

An agent that takes the lookalike for the real thing gives a wrong answer (the swapped person), not a budget stop. The benchmark's
tools and Crew's mock Atlas see only ordinary corpus rows: nothing in a row says "synthetic". Provenance lives in a sidecar manifest
(``plan_lookalikes`` returns it) that is never shown to a system under test.

Everything is deterministic for a seed. ``plan_lookalikes`` does not write files; ``scripts/make_lookalikes.py`` does.

Limits, stated plainly: the checks are lexical. They prove the copy no longer holds the question's dates or the answer persons, and that
no other task's question dates appear in it; they cannot prove that no other task has become ambiguous (a reader check can).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_CAP = "|".join(sorted({m.capitalize() for m in _MONTHS}, key=len, reverse=True))
DEFAULT_YEAR = 2026

_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
_DMY = re.compile(rf"\b(\d{{1,2}}) ({_CAP})(?: (20\d\d))?\b")
_MDY = re.compile(rf"\b({_CAP}) (\d{{1,2}})(?:,? (20\d\d))?\b")
_USER = re.compile(r"\buser_\d+\b")
_STORY_ID = re.compile(r"\bT(\d{2,})\b")

SUPPORTED_FAMILIES = ("room", "story", "sheet")
ANSWER_TYPES = ("entity_id", "free_text")
SHIFTS = (-7, 7, -14, 14, -21, 21, -28, 28, -35, 35, -42, 42, -49, 49, -56, 56)


def _d(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> List[date]:
    """All calendar dates in ``text`` (ISO, '26 Oct 2026', '26 October', 'Oct 26, 2026'); a missing year means ``DEFAULT_YEAR``."""
    out: List[date] = []
    for m in _ISO.finditer(text):
        x = _d(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if x:
            out.append(x)
    for m in _DMY.finditer(text):
        x = _d(int(m.group(3) or DEFAULT_YEAR), _MONTHS[m.group(2).lower()], int(m.group(1)))
        if x:
            out.append(x)
    for m in _MDY.finditer(text):
        x = _d(int(m.group(3) or DEFAULT_YEAR), _MONTHS[m.group(1).lower()], int(m.group(2)))
        if x:
            out.append(x)
    return out


def _month_text(month: int, like: str) -> str:
    """The month name in the same style (full or short) as ``like``."""
    full = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    name = full[month - 1]
    if len(like) <= 4 and like.lower() != name.lower():
        return name[:3] if name != "September" or like.lower() != "sept" else "Sept"
    return name


def shift_dates(text: str, days: int) -> str:
    """Shift every date in ``text`` by ``days``, keeping each date's own format. The year is shown only where the source showed it."""
    def iso(m: "re.Match[str]") -> str:
        x = _d(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return (x + timedelta(days=days)).isoformat() if x else m.group(0)

    def dmy(m: "re.Match[str]") -> str:
        x = _d(int(m.group(3) or DEFAULT_YEAR), _MONTHS[m.group(2).lower()], int(m.group(1)))
        if not x:
            return m.group(0)
        y = x + timedelta(days=days)
        return f"{y.day} {_month_text(y.month, m.group(2))}" + (f" {y.year}" if m.group(3) else "")

    def mdy(m: "re.Match[str]") -> str:
        x = _d(int(m.group(3) or DEFAULT_YEAR), _MONTHS[m.group(1).lower()], int(m.group(2)))
        if not x:
            return m.group(0)
        y = x + timedelta(days=days)
        sep = ", " if "," in m.group(0) else " "
        return f"{_month_text(y.month, m.group(1))} {y.day}" + (f"{sep}{y.year}" if m.group(3) else "")

    text = _ISO.sub(iso, text)
    text = _DMY.sub(dmy, text)
    return _MDY.sub(mdy, text)


def swap_users(text: str, mapping: Dict[str, str]) -> str:
    """Replace whole ``user_NN`` tokens by the mapped ones in one pass (so a swap of two ids does not undo itself)."""
    return _USER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def users_in(text: str) -> List[str]:
    return list(dict.fromkeys(_USER.findall(text)))


def _is_user(x: str) -> bool:
    return bool(re.fullmatch(r"user_\d+", x))


def _family(doc_id: str) -> str:
    m = re.match(r"[a-z]+", doc_id)
    return m.group(0) if m else ""


def _stable(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:12], 16)


_ALNUM = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _new_room_code(seed: int, task_id: str, variant: int, taken: Set[str]) -> str:
    rng = random.Random(_stable(seed, task_id, variant, "room"))
    for _ in range(50):
        code = "".join(rng.choice(_ALNUM) for _ in range(6))
        if code not in taken:
            return code
    raise RuntimeError("could not find an unused room code")


def _new_id(src_id: str, days: int, user_map: Dict[str, str], seed: int, task_id: str, variant: int,
            existing: Set[str], story_numbers: Set[int]) -> Optional[str]:
    """An id of the same shape as ``src_id`` that no document has: rooms get a new random code, storylines a new number, day
    sheets the mapped person and the shifted date. None if the family is not supported or no free id is found."""
    fam = _family(src_id)
    if fam == "room":
        m = re.fullmatch(r"room_([A-Za-z0-9]+)_(\d{4}-\d\d-\d\d)", src_id)
        if not m:
            return None
        taken = {i.split("_")[1] for i in existing if i.startswith("room_") and len(i.split("_")) > 2}
        code = _new_room_code(seed, task_id, variant, taken)
        new = f"room_{code}_{shift_dates(m.group(2), days)}"
    elif fam == "story":
        m = re.fullmatch(r"(story_[a-z]+_T)(\d+)", src_id)
        if not m:
            return None
        rng = random.Random(_stable(seed, task_id, variant, "story"))
        width = len(m.group(2))
        for _ in range(200):
            n = rng.randrange(10 ** (width - 1), 10 ** width)
            if n not in story_numbers and f"{m.group(1)}{n}" not in existing:
                return f"{m.group(1)}{n}"
        return None
    elif fam == "sheet":
        m = re.fullmatch(r"(sheet_[a-z]+_)(user_\d+)_(\d{4}-\d\d-\d\d)", src_id)
        if not m:
            return None
        new = f"{m.group(1)}{user_map.get(m.group(2), m.group(2))}_{shift_dates(m.group(3), days)}"
    else:
        return None
    return None if new in existing or new == src_id else new


def question_dates(question: str) -> Set[date]:
    return set(find_dates(question))


def _all_text_dates(text: str) -> Set[date]:
    return set(find_dates(text))


def _doc_date_span(docs: Sequence[Dict[str, Any]]) -> Tuple[date, date]:
    ts = [datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).date() for d in docs]
    return min(ts), max(ts)


def eligible_pairs(task: Dict[str, Any], by_id: Dict[str, Dict[str, Any]]) -> List[Tuple[str, List[str], List[date]]]:
    """(gold doc id, answer persons it names, the question's dates it holds) for each gold document of an answerable task that has both.

    The answer persons are the ``user_NN`` in the task's gold answer; the question's dates are those it names. A task with no date in
    the question, or no person in the answer, gives nothing (the copy would not change the answer, or would not move off the question).
    """
    if task.get("should_abstain") or task.get("answer_type") not in ANSWER_TYPES:
        return []
    qd = question_dates(task["question"])
    answer_users = users_in(task.get("ground_truth_answer", ""))
    if not qd or not answer_users:
        return []
    out = []
    for g in task.get("gold_doc_ids", []):
        d = by_id.get(g)
        if not d or _family(g) not in SUPPORTED_FAMILIES:
            continue
        have_users = [u for u in answer_users if u in users_in(d["text"]) or u in _author_list(d)]
        have_dates = sorted(qd & _all_text_dates(d["text"]))
        if have_users and have_dates:
            out.append((g, have_users, have_dates))
    return out


def _author_list(doc: Dict[str, Any]) -> List[str]:
    a = doc["author"]
    return [a] if isinstance(a, str) else list(a)


def _replacement_users(src: Dict[str, Any], targets: Sequence[str], banned: Set[str], corpus_users: Sequence[str],
                       rng: random.Random) -> Optional[Dict[str, str]]:
    """Distinct stand-ins for ``targets``, taken from persons who appear NOWHERE in the document (text or attendees): a stand-in who
    was already there would give lines like "(user_14, user_14)", a tell that the document was edited. None if there are not enough."""
    present = set(users_in(src["text"])) | {u for u in _author_list(src) if _is_user(u)}
    pool = [u for u in corpus_users if u not in banned and u not in targets and u not in present]
    if len(pool) < len(targets):
        return None
    rng.shuffle(pool)
    return {t: pool[i] for i, t in enumerate(targets)}


def make_lookalike(src: Dict[str, Any], *, task: Dict[str, Any], answer_users: Sequence[str], days: int, user_map: Dict[str, str],
                   new_id: str) -> Dict[str, Any]:
    """The edited copy of ``src``: dates shifted, persons swapped everywhere (text, attendee list, timestamp), new id."""
    text = swap_users(shift_dates(src["text"], days), user_map)
    # a storyline names itself in its title line; give the copy its own number
    if _family(src["doc_id"]) == "story":
        old_n = re.search(r"T(\d+)$", src["doc_id"]).group(1)
        new_n = re.search(r"T(\d+)$", new_id).group(1)
        text = re.sub(rf"\bT{old_n}\b", f"T{new_n}", text)
    ts = datetime.fromisoformat(src["timestamp"].replace("Z", "+00:00")) + timedelta(days=days)
    authors = list(dict.fromkeys(user_map.get(a, a) for a in _author_list(src)))
    return {
        "doc_id": new_id,
        "source_type": src["source_type"],
        "timestamp": ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": authors[0] if isinstance(src["author"], str) else authors,
        "channel_or_project": src["channel_or_project"],
        "text": text,
    }


def check_lookalike(look: Dict[str, Any], *, src: Dict[str, Any], task: Dict[str, Any], answer_users: Sequence[str],
                    all_question_dates: Set[date], span: Tuple[date, date]) -> List[str]:
    """Problems with a lookalike (empty list = passes). All lexical; see the module docstring for what they cannot show."""
    bad: List[str] = []
    qd = question_dates(task["question"])
    dates = _all_text_dates(look["text"])
    if look["text"] == src["text"]:
        bad.append("identical_to_source")
    if qd & dates:
        bad.append("still_holds_question_date")
    clash = sorted(dates & (all_question_dates - qd))
    if clash:
        bad.append("holds_another_tasks_question_date:" + ",".join(x.isoformat() for x in clash[:3]))
    leftover = [u for u in answer_users if u in users_in(look["text"]) or u in _author_list(look)]
    if leftover:
        bad.append("still_names_answer_person:" + ",".join(leftover))
    ts = datetime.fromisoformat(look["timestamp"].replace("Z", "+00:00")).date()
    if not (span[0] <= ts <= span[1]):
        bad.append("timestamp_outside_corpus_period")
    return bad


def plan_lookalikes(tasks: Sequence[Dict[str, Any]], docs: Sequence[Dict[str, Any]], *, per_task: int = 2, seed: int = 20261222,
                    max_tasks: Optional[int] = None, task_ids: Optional[Iterable[str]] = None,
                    all_tasks_for_dates: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Choose target tasks (seeded, not by who fails) and build up to ``per_task`` lookalikes for each.

    Returns ``{"lookalikes": [doc rows], "manifest": [per-lookalike provenance], "targets": [task ids], "skipped": {task id: reason}}``.
    ``all_tasks_for_dates`` is every task file the lookalikes must not collide with (their question dates are off limits).
    """
    by_id = {d["doc_id"]: d for d in docs}
    corpus_users = sorted({u for d in docs for u in users_in(d["text"]) + _author_list(d) if _is_user(u)},
                          key=lambda s: int(s.split("_")[1]))
    existing = set(by_id)
    story_numbers = {int(m.group(1)) for i in existing for m in [re.search(r"_T(\d+)$", i)] if m}
    all_q_dates: Set[date] = set()
    for t in list(all_tasks_for_dates or tasks):
        all_q_dates |= question_dates(t["question"])
    span = _doc_date_span(docs)

    cands = [t for t in tasks if eligible_pairs(t, by_id)]
    wanted = set(task_ids) if task_ids is not None else None
    if wanted is not None:
        cands = [t for t in cands if t["task_id"] in wanted]
    rng = random.Random(seed)
    order = sorted(cands, key=lambda t: _stable(seed, t["task_id"]))
    if max_tasks is not None:
        order = order[:max_tasks]

    looks: List[Dict[str, Any]] = []
    manifest: List[Dict[str, Any]] = []
    skipped: Dict[str, str] = {}
    targets: List[str] = []
    used_ids = set(existing)
    for t in order:
        pairs = eligible_pairs(t, by_id)
        made = 0
        reasons: List[str] = []
        seen_texts: Set[str] = set()  # two lookalikes of one task must never be the same text
        for variant in range(per_task * 4):  # a few extra attempts: a shift or stand-in can fail a check
            if made >= per_task:
                break
            gid, a_users, a_dates = pairs[variant % len(pairs)]
            src = by_id[gid]
            banned = set(users_in(t["question"])) | set(a_users)
            r2 = random.Random(_stable(seed, t["task_id"], variant, "users"))
            user_map = _replacement_users(src, a_users, banned, corpus_users, r2)
            if user_map is None:
                reasons.append(f"{gid}:no_stand_in_person")
                continue
            order_shifts = list(SHIFTS[(made % 2):]) + list(SHIFTS[:(made % 2)])
            done = False
            for days in order_shifts:
                new_id = _new_id(gid, days, user_map, seed, t["task_id"], variant, used_ids, story_numbers)
                if new_id is None:
                    reasons.append(f"{gid}:no_free_id_or_family")
                    break
                look = make_lookalike(src, task=t, answer_users=a_users, days=days, user_map=user_map, new_id=new_id)
                problems = check_lookalike(look, src=src, task=t, answer_users=a_users, all_question_dates=all_q_dates, span=span)
                if problems:
                    reasons.append(f"{gid}:shift{days:+d}:{problems[0]}")
                    continue
                if look["text"] in seen_texts:
                    reasons.append(f"{gid}:shift{days:+d}:same_text_as_an_earlier_lookalike")
                    continue
                seen_texts.add(look["text"])
                looks.append(look)
                used_ids.add(new_id)
                sm = re.search(r"_T(\d+)$", new_id)
                if sm:
                    story_numbers.add(int(sm.group(1)))
                manifest.append({
                    "doc_id": new_id,
                    "source_doc_id": gid,
                    "task_id": t["task_id"],
                    "shift_days": days,
                    "person_swaps": user_map,
                    "answer_persons": list(a_users),
                    "question_dates": sorted(d.isoformat() for d in a_dates),
                    "also_gold_for": sorted(x["task_id"] for x in tasks if gid in x.get("gold_doc_ids", []) and x["task_id"] != t["task_id"]),
                })
                made += 1
                done = True
                break
            if not done and not reasons:
                reasons.append(f"{gid}:no_shift_passes")
        if made:
            targets.append(t["task_id"])
        else:
            skipped[t["task_id"]] = "; ".join(reasons[:3]) or "no lookalike passed the checks"
    return {"lookalikes": looks, "manifest": manifest, "targets": targets, "skipped": skipped, "seed": seed, "per_task": per_task}


def insert_into_corpus(docs: Sequence[Dict[str, Any]], looks: Sequence[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """The real documents in their original order, each lookalike placed right after a seeded-random real document."""
    rng = random.Random(_stable(seed, "placement"))
    after: Dict[int, List[Dict[str, Any]]] = {}
    for look in looks:
        after.setdefault(rng.randrange(len(docs)), []).append(look)
    out: List[Dict[str, Any]] = []
    for i, d in enumerate(docs):
        out.append(dict(d))
        out.extend(after.get(i, []))
    return out


def corpus_jsonl(rows: Iterable[Dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
