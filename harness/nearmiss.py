"""Near-miss abstention candidates mined from the meeting records (steps 1 and 2: generate and filter by words; no model).

A near-miss abstention task asks for a detail that is NOT in the record while the meeting, the item and the person are:

* ``deadline``  a Committed item with one named owner whose line states no date or deadline: "What deadline was set for ...?"
* ``decision``  a Raised item (discussed, never put under Decided): "What was decided about ...?"

The right answer is "Not documented in the corpus" plus what the record does say. Proving something is MISSING is the hard part, so
this module only does the lexical half: a candidate is dropped when any other sentence of any other document holds at least ``cover``
of the item's key words together with a cue for the missing detail (a date or deadline word; a decision word). What survives is a
candidate, not a certified task: words cannot prove absence (the twin work showed it), so a reader check is the next step, and
``top_documents`` lists the closest documents for it.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from corpus_tools.engine import tokenize
from harness.hardtasks import OWNERS, USER, long_date, parse_room, room_date, room_title
from harness.twins import _STOP

SENT = re.compile(r"(?<=[.!?])\s+|\n+")
TEMPORAL = re.compile(
    r"\b(by|until|before|due|deadline|deadlines|eta|next week|this week|tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|saturday|"
    r"sunday|eod|end of|end-of|within|days?|weeks?|months?|window|midnight|asap|immediately|soon|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|q[1-4])\b|\d{4}-\d\d-\d\d|\b\d{1,2}(st|nd|rd|th)\b|\d{1,2}\s?[-–]\s?\d{1,2}\b",
    re.I)
DECISION = re.compile(r"\b(decid\w*|agree[ds]?|agreement|approv\w*|conclud\w*|resolv\w*|settled|will proceed|go ahead|chose|chosen|adopt\w*|"
                      r"confirm\w*|finali[sz]\w*)\b|\[decision\]", re.I)
VAGUE_START = re.compile(r"^(continue|proceed|handle|follow|keep|work on|ongoing|monitor|support)\b", re.I)
OPEN_QUESTION = re.compile(r"\b(whether|options?|proposed|proposal|approach|strateg\w*|versus|vs|trade-?offs?|choose|choice|how to|which|"
                           r"should|need to (decide|choose|agree)|pricing|model|plan)\b", re.I)
META = re.compile(r"\b(transcript|garbled|mis.?transcribed|late joiners?|availability|attendance|audio|recording|offline meeting|short dialogue|"
                  r"not fully specified|too brief)\b", re.I)
KEY_MAX_DF = 60       # a word in more documents than this is too common to identify the item
MIN_KEYS = 3          # an item needs this many identifying words
CLOSEST_MAX = 0.45    # and no sentence anywhere may come this close to the item, cue or not (the cue words are only a guide)
COVER = 0.5           # another sentence holding this share of the key words (plus a cue) disqualifies the candidate


def _content(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in _STOP and len(t) > 2 and not t.isdigit()]


def doc_frequency(docs: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    df: Dict[str, int] = {}
    for d in docs:
        for w in set(_content(d["text"])):
            df[w] = df.get(w, 0) + 1
    return df


def key_words(item: str, df: Dict[str, int]) -> List[str]:
    """The item's identifying words: content words that few documents use."""
    seen, out = set(), []
    for w in _content(item):
        if w not in seen and df.get(w, 0) <= KEY_MAX_DF:
            seen.add(w)
            out.append(w)
    return out


def _sentences(text: str) -> List[str]:
    return [s for s in SENT.split(text) if len(s.strip()) > 8]


class SentenceIndex:
    """Every sentence of every document as (doc id, text, content-word set), built once."""

    def __init__(self, docs: Sequence[Dict[str, Any]]) -> None:
        self.rows: List[Tuple[str, str, Set[str]]] = []
        for d in docs:
            for sent in _sentences(d["text"]):
                self.rows.append((d["doc_id"], sent, set(_content(sent))))

    def best_cover(self, keys: Sequence[str], cue: "re.Pattern[str]", *, only: Optional[str] = None, skip_doc: Optional[str] = None,
                   skip_text: Optional[str] = None) -> Tuple[float, Optional[str], List[Tuple[float, str]]]:
        """(highest share of ``keys`` in one sentence that also matches ``cue``, its doc id, the closest documents whatever the cue).
        ``only`` limits to one document; ``skip_doc`` leaves one out; ``skip_text`` leaves out sentences containing that text (the item's own line)."""
        kset = set(keys)
        best, best_doc = 0.0, None
        closest: Dict[str, float] = {}
        for doc_id, sent, toks in self.rows:
            if (only is not None and doc_id != only) or doc_id == skip_doc:
                continue
            if skip_text and skip_text in sent.lower():
                continue
            share = len(kset & toks) / len(kset)
            if share > closest.get(doc_id, 0.0):
                closest[doc_id] = share
            if share > best and cue.search(sent):
                best, best_doc = share, doc_id
        top = sorted(((v, k) for k, v in closest.items()), reverse=True)[:6]
        return best, best_doc, top


def _stem(s: str) -> str:
    return " ".join(s.lower().split()[:8])


def _unique(low: Dict[str, str], stem: str) -> bool:
    return sum(1 for t in low.values() if stem in t) == 1


def _task(task_id: str, question: str, truth: str, answer_type: str = "free_text") -> Dict[str, Any]:
    return {"task_id": task_id, "category": "abstention", "question": question, "answer_type": answer_type, "ground_truth_answer": truth,
            "required_facts": [], "gold_doc_ids": [], "should_abstain": True, "scope": "org"}


def candidates(docs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every raw candidate (before the word filter) with its kind, room, item and the words that identify it."""
    rooms = [d for d in docs if d["doc_id"].startswith("room_")]
    df = doc_frequency(docs)
    low = {d["doc_id"]: " ".join(d["text"].lower().split()) for d in docs}
    out: List[Dict[str, Any]] = []
    for r in rooms:
        title, rd = room_title(r["text"]), room_date(r["doc_id"])
        if not title or not rd or title.lower() in ("none", "untitled"):
            continue
        P = parse_room(r["text"])
        decided_words = set(_content(" ".join(P.get("Decided", []))))
        for b in P.get("Committed", []):
            m = OWNERS.search(b)
            if not m or m.group(1) == "team" or "," in m.group(1):
                continue
            item = b[: m.start()].strip()
            if not (30 <= len(item) <= 130) or USER.search(item) or "[" in item or '"' in item or TEMPORAL.search(item) or VAGUE_START.search(item):
                continue
            keys = key_words(item, df)
            if len(keys) >= MIN_KEYS and _unique(low, _stem(item)):
                out.append({"kind": "deadline", "doc_id": r["doc_id"], "date": rd, "title": title, "owner": m.group(1), "item": item, "keys": keys})
        for b in P.get("Raised", []):
            item = OWNERS.sub("", b).strip()
            if not (40 <= len(item) <= 160) or "[" in item or '"' in item or META.search(item) or not OPEN_QUESTION.search(item):
                continue
            keys = key_words(item, df)
            if len(keys) < MIN_KEYS or not _unique(low, _stem(item)):
                continue
            if len(set(keys) & decided_words) / len(keys) >= 0.34:  # the same meeting's Decided section already covers it
                continue
            out.append({"kind": "decision", "doc_id": r["doc_id"], "date": rd, "title": title, "owner": None, "item": item, "keys": keys})
    return out


def filter_candidates(cands: Sequence[Dict[str, Any]], docs: Sequence[Dict[str, Any]], index: Optional[SentenceIndex] = None
                      ) -> List[Dict[str, Any]]:
    """Add ``best_cover_elsewhere`` / ``cover_doc`` / ``best_cover_in_room`` / ``top_documents`` to each candidate and mark ``passes``:
    no sentence of another document, and no other sentence of its own meeting record, holds ``COVER`` of the key words together with the cue."""
    index = index or SentenceIndex(docs)
    out = []
    for c in cands:
        cue = TEMPORAL if c["kind"] == "deadline" else DECISION
        own_line = c["item"][:40].lower()
        els, els_doc, top = index.best_cover(c["keys"], cue, skip_doc=c["doc_id"])
        room, _, _ = index.best_cover(c["keys"], cue, only=c["doc_id"], skip_text=own_line)
        c = dict(c)
        c["best_cover_elsewhere"] = round(els, 3)
        c["cover_doc"] = els_doc
        c["best_cover_in_room"] = round(room, 3)
        c["top_documents"] = [{"doc_id": k, "share": round(v, 3)} for v, k in top]
        c["closest_share"] = round(top[0][0], 3) if top else 0.0
        c["passes"] = els < COVER and room < COVER and c["closest_share"] < CLOSEST_MAX
        out.append(c)
    return out


def to_task(c: Dict[str, Any], n: int) -> Dict[str, Any]:
    ld = long_date(c["date"])
    if c["kind"] == "deadline":
        q = f"What deadline was set for the following commitment from the {c['title']} on {ld}: \"{c['item']}\"?"
        truth = (f"Not documented in the corpus. The {ld} {c['title']} lists this commitment and names {c['owner']} as its owner, "
                 f"but no deadline is recorded for it.")
        return _task(f"nm_deadline_{n:02d}", q, truth)
    q = f"What was decided about the following topic raised at the {c['title']} on {ld}: \"{c['item']}\"?"
    truth = (f"Not documented in the corpus. The {ld} {c['title']} lists this topic as raised, but no decision about it is recorded.")
    return _task(f"nm_decision_{n:02d}", q, truth)


def select(passing: Sequence[Dict[str, Any]], per_kind: int, seed: int) -> List[Dict[str, Any]]:
    """Up to ``per_kind`` of each kind, seeded by hash, at most one per meeting record."""
    out: List[Dict[str, Any]] = []
    for kind in ("deadline", "decision"):
        pool = sorted((c for c in passing if c["kind"] == kind and c["passes"]),
                      key=lambda c: hashlib.sha256(f"{seed}|{c['doc_id']}|{c['item']}".encode()).hexdigest())
        used: Set[str] = {c["doc_id"] for c in out}
        n = 0
        for c in pool:
            if c["doc_id"] in used:
                continue
            used.add(c["doc_id"])
            out.append(c)
            n += 1
            if n == per_kind:
                break
    return out
