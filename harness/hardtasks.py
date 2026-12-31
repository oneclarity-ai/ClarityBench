"""Harder task shapes whose gold answer is COMPUTED from the corpus by code, so completeness and correctness do not rest on a person's trace.

All four shapes read the structured meeting records (``room_*`` documents: sections Summary, Decided, Committed, Blocked, Raised):

* ``count``   how many meeting records have a Blocked item that mentions a word (answer type ``int``);
* ``list``    on which dates (free text, one required fact per date: the set);
* ``extreme`` the date a meeting record FIRST / MOST RECENTLY mentions the word in its Blocked section (no date in the question);
* ``pair``    a true/false pair on a Committed item: "Did user_U commit, at the <meeting> on <date>, to <item>?" is true; the same
              question naming another person is false (the record names U). Reported as pair accuracy.

A word is only used when it is unambiguous: the whole-word matches and the prefix matches (plural, hyphenated and inflected forms)
in Blocked sections are the same meeting records, so "mentions the word" has one reading. Everything is deterministic for a seed.
"""

from __future__ import annotations

import hashlib
import random
import re
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

SECTION = re.compile(r"^([A-Za-z][A-Za-z /&-]{2,30}):\s*(.*)$")
OWNERS = re.compile(r"\(((?:user_\d+(?:, )?)+|team)\)\s*$")
USER = re.compile(r"\buser_\d+\b")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def parse_room(text: str) -> Dict[str, List[str]]:
    """Sections of a meeting record -> bullet lines (without the leading '- ')."""
    out: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    for line in text.split("\n"):
        m = SECTION.match(line)
        if m and not line.startswith("- "):
            cur = m.group(1)
            out.setdefault(cur, [])
            if m.group(2):
                out[cur].append(m.group(2))
        elif line.startswith("- ") and cur:
            out[cur].append(line[2:])
    return out


def room_date(doc_id: str) -> Optional[str]:
    m = re.fullmatch(r"room_[A-Za-z0-9]+_(\d{4}-\d\d-\d\d)", doc_id)
    return m.group(1) if m else None


def room_title(text: str) -> str:
    """'Lumina Standup Call' from 'Meeting 2026-11-05 12:20 UTC: Lumina Standup Call (45 min, 17 attendees)'."""
    first = text.split("\n", 1)[0]
    m = re.match(r"^Meeting [\d-]+ [\d:]+ UTC: (.*?)(?: \(\d+ min.*)?$", first)
    return m.group(1).strip() if m else ""


def long_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def blocked_hits(rooms: Sequence[Dict[str, Any]], word: str, *, prefix: bool = False) -> List[str]:
    """doc ids of meeting records whose Blocked section mentions ``word`` (whole word, or a word that starts with it)."""
    rx = re.compile(r"\b" + re.escape(word) + (r"\w*" if prefix else r"\b"), re.I)
    return sorted(d["doc_id"] for d in rooms if any(rx.search(b) for b in parse_room(d["text"]).get("Blocked", [])))


def unambiguous(rooms: Sequence[Dict[str, Any]], word: str) -> bool:
    """True when the whole-word reading and the prefix reading pick the same records (and there is at least one)."""
    a, b = blocked_hits(rooms, word), blocked_hits(rooms, word, prefix=True)
    return bool(a) and a == b


def mention_elsewhere(docs: Sequence[Dict[str, Any]], rooms_hit: Sequence[str], word: str) -> int:
    """How many OTHER documents mention the word (the trap for an agent that counts mentions instead of Blocked items)."""
    rx = re.compile(r"\b" + re.escape(word) + r"\b", re.I)
    hit = set(rooms_hit)
    return sum(1 for d in docs if d["doc_id"] not in hit and rx.search(d["text"]))


def _task(task_id: str, question: str, answer_type: str, truth: str, facts: List[str], gold: List[str],
          category: str = "cross_source_linking", answer_value: Optional[str] = None) -> Dict[str, Any]:
    t: Dict[str, Any] = {"task_id": task_id, "category": category, "question": question, "answer_type": answer_type,
                         "ground_truth_answer": truth, "required_facts": facts, "gold_doc_ids": gold, "should_abstain": False,
                         "scope": "org"}
    if answer_value is not None:
        t["answer_value"] = answer_value
    return t


def count_task(n: int, rooms: Sequence[Dict[str, Any]], word: str) -> Dict[str, Any]:
    hits = blocked_hits(rooms, word)
    dates = [room_date(h) for h in hits]
    return _task(f"h_count_{n:02d}", f"In how many of the meeting records does the Blocked section mention \"{word}\"?", "int",
                 f"{len(hits)}. The meeting records dated {', '.join(dates)} mention \"{word}\" in their Blocked section.",
                 [f"{len(hits)} meeting records mention \"{word}\" in their Blocked section."], hits, answer_value=str(len(hits)))


def list_task(n: int, rooms: Sequence[Dict[str, Any]], word: str) -> Dict[str, Any]:
    hits = blocked_hits(rooms, word)
    dates = [room_date(h) for h in hits]
    return _task(f"h_list_{n:02d}", f"On which dates do meeting records mention \"{word}\" in their Blocked section? List every date.",
                 "free_text", f"{', '.join(dates)}.",
                 [f"A meeting record dated {x} mentions \"{word}\" in its Blocked section." for x in dates], hits)


def extreme_task(n: int, rooms: Sequence[Dict[str, Any]], word: str, which: str) -> Dict[str, Any]:
    hits = sorted(blocked_hits(rooms, word), key=lambda h: (room_date(h), h))
    pick = hits[0] if which == "first" else hits[-1]
    d = room_date(pick)
    when = "first" if which == "first" else "most recently"
    return _task(f"h_{which}_{n:02d}", f"On what date did a meeting record {when} mention \"{word}\" in its Blocked section?",
                 "free_text", f"{d}.", [f"The meeting record {'first' if which == 'first' else 'most recently'} mentioning \"{word}\" in its Blocked section is dated {d}."],
                 hits)


def _stem(s: str) -> str:
    return " ".join(s.lower().split()[:8])


def pair_candidates(rooms: Sequence[Dict[str, Any]], docs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Committed items with ONE owner, short enough to quote, whose first eight words occur in no other document."""
    low = {d["doc_id"]: " ".join(d["text"].lower().split()) for d in docs}
    out = []
    for r in rooms:
        title, rd = room_title(r["text"]), room_date(r["doc_id"])
        attendees = [a for a in (r["author"] if isinstance(r["author"], list) else [r["author"]]) if re.fullmatch(r"user_\d+", a)]
        if not title or not rd:
            continue
        for b in parse_room(r["text"]).get("Committed", []):
            m = OWNERS.search(b)
            if not m or m.group(1) == "team" or "," in m.group(1):
                continue
            item = b[: m.start()].strip()
            if not (25 <= len(item) <= 140) or USER.search(item) or '"' in item:
                continue
            stem = _stem(item)
            if sum(1 for t in low.values() if stem in t) != 1:
                continue
            others = [a for a in attendees if a != m.group(1)]
            if not others:
                continue
            out.append({"doc_id": r["doc_id"], "date": rd, "title": title, "owner": m.group(1), "item": item, "others": others})
    return out


def pair_tasks(n: int, cand: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    u, item, title, ld = cand["owner"], cand["item"], cand["title"], long_date(cand["date"])
    v = rng.choice(cand["others"])
    q = lambda who: f"Did {who} commit at the {title} on {ld} to the following: \"{item}\"?"
    t = _task(f"h_pair_{n:02d}_true", q(u), "boolean", f"Yes. {u} is listed as the owner of that commitment in the {ld} {title}.",
              [f"{u} is listed as the owner of that commitment in the {ld} {title}."], [cand["doc_id"]], "fact_lookup", "yes")
    f = _task(f"h_pair_{n:02d}_false", q(v), "boolean", f"No. The record lists {u}, not {v}, as the owner of that commitment.",
              [f"The {ld} {title} lists {u}, not {v}, as the owner of that commitment."], [cand["doc_id"]], "fact_lookup", "no")
    return t, f


def seeded_order(items: Sequence[Any], seed: int, key) -> List[Any]:
    return sorted(items, key=lambda x: hashlib.sha256(f"{seed}|{key(x)}".encode()).hexdigest())
