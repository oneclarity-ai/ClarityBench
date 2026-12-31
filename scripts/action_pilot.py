#!/usr/bin/env python3
"""Pilot of multi-card action tasks: build them from the corpus by code, and grade a run of them by code.

    python3 scripts/action_pilot.py make  --out .private/catalog/actions       # writes <out>/data/{corpus,tasks}.jsonl and <out>/expectations.json
    python3 scripts/action_pilot.py grade --run results/<dir>/run.json --expect .private/catalog/actions/expectations.json

Every expected card is COMPUTED from the meeting sheets (room_*) and the org chart (roster_*) with plain parsing and date arithmetic, so
no human or model decides a gold value. A meeting sheet looks like "Meeting 2026-10-19 06:05 UTC: <title> (52 min, 9 attendees)" followed by
Decided / Committed / Blocked / ... bullets that end with the owners in brackets. Tasks are ordinary valid ``Task`` rows (so ``run_eval.py run``
accepts them); the action expectations live in a side file because the Task schema has no field for them. Nothing here is added to ``data/``.

Task families (what makes each one harder than a plain lookup):
  single    one card; find the meeting by title and date; same length; exactly one week later at the same time of day, in Asia/Kolkata
            (a UTC-to-IST conversion); invite everyone with a Committed item
  exclude   as single, but do not invite anyone who is Blocked in that meeting (a set difference)
  weekday   one card on "the next <weekday> after the meeting" (strictly after, so a meeting that is itself on that weekday does not count)
            for the people with a Decided or Blocked item
  pair      two meetings on one day, one card each, the day after at 10:00 IST (two cards, each with its own attendees)
  skip      all meetings on a day that HAVE commitments (one meeting on that day has none: the trap is a card for it)
  triple    three meetings on one day, three cards
  managers  for everyone Blocked in any meeting on a day: a 15-minute 1:1 with their manager from the org chart, skipping people with no
            manager recorded (two documents, a lookup per person)
  none      the meeting does not exist (a date with no meeting, or a real title on the wrong day): the right result is NO card
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus_tools.actions import grade_action_set, proposals_from_steps  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
UTC = dt.timezone.utc
HEAD = re.compile(r"^Meeting (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) UTC: (.+?) \((\d+) min, (\d+) attendees?\)")
UID = re.compile(r"user_\d+")
TZ_NOTE = "Use the Asia/Kolkata time zone for every card."


# ------------------------------------------------------------------ parsing
def _owners(line: str) -> List[str]:
    m = re.search(r"\(([^()]*)\)\s*$", line)
    return sorted(set(UID.findall(m.group(1)))) if m else []


def parse_meeting(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    m = HEAD.match(doc["text"])
    if not m:
        return None
    sections: Dict[str, List[str]] = collections.defaultdict(list)
    sec = None
    for line in doc["text"].split("\n")[1:]:
        if re.match(r"^[A-Z][a-z]+:$", line):
            sec = line[:-1]
        elif line.startswith("- ") and sec:
            sections[sec].append(line)
    own = lambda name: sorted({u for line in sections[name] for u in _owners(line)})  # noqa: E731
    return {"doc_id": doc["doc_id"], "date": m.group(1), "time": m.group(2), "title": m.group(3).strip(), "dur": int(m.group(4)),
            "committed": own("Committed"), "decided": own("Decided"), "blocked": own("Blocked")}


def parse_managers(doc: Dict[str, Any]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    in_lines = False
    for line in doc["text"].split("\n"):
        if line.startswith("Reporting lines"):
            in_lines = True
            continue
        if in_lines:
            m = re.match(r"^- (user_\d+): (user_\d+)\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
            else:
                m = re.match(r"^- (user_\d+): no manager recorded", line)
                if m:
                    out[m.group(1)] = None
    return out


def load(corpus: Path):
    docs = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    meetings = [p for p in (parse_meeting(d) for d in docs if d["doc_id"].startswith("room_")) if p]
    roster = next(d for d in docs if d["doc_id"].startswith("roster"))
    return meetings, roster, parse_managers(roster)


# ------------------------------------------------------------------ date helpers (all computed, none typed by hand)
def start_utc(m: Dict[str, Any]) -> dt.datetime:
    return dt.datetime.fromisoformat(f"{m['date']}T{m['time']}").replace(tzinfo=UTC)


def iso_ist(t: dt.datetime) -> str:
    return t.astimezone(IST).strftime("%Y-%m-%dT%H:%M")


def pretty(date: str) -> str:
    d = dt.date.fromisoformat(date)
    return f"{d.day} {d.strftime('%b %Y')}"


def next_weekday_after(date: str, weekday: int) -> dt.date:
    d = dt.date.fromisoformat(date) + dt.timedelta(days=1)
    while d.weekday() != weekday:
        d += dt.timedelta(days=1)
    return d


def card(start: str, minutes: int, attendees: List[str], subject_has: Optional[str]) -> Dict[str, Any]:
    end = (dt.datetime.fromisoformat(start) + dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M")
    c: Dict[str, Any] = {"kind": "meeting", "attendees": attendees, "start_at": start, "end_at": end, "timezone": "Asia/Kolkata"}
    if subject_has:
        c["subject_has"] = [subject_has.lower()]
    return c


# ------------------------------------------------------------------ the tasks
def build(corpus: Path):
    meetings, roster, managers = load(corpus)
    by_key = collections.defaultdict(list)
    by_date = collections.defaultdict(list)
    for m in meetings:
        by_key[(m["date"], m["title"])].append(m)
        by_date[m["date"]].append(m)

    def one(date: str, title: str) -> Dict[str, Any]:
        found = by_key[(date, title)]
        assert len(found) == 1, (date, title, len(found))
        return found[0]

    def day_set(date: str, titles: List[str]) -> List[Dict[str, Any]]:
        got = sorted(by_date[date], key=lambda x: x["time"])
        assert sorted(x["title"] for x in got) == sorted(titles), (date, [x["title"] for x in got])
        assert len({x["title"] for x in got}) == len(got), "titles on that day must be distinct"
        return got

    tasks: List[Dict[str, Any]] = []
    expect: Dict[str, Any] = {}

    def add(tid: str, family: str, category: str, question: str, cards: List[Dict[str, Any]], gold_docs: List[str], gold_text: str,
            facts: List[str], abstain: bool = False) -> None:
        tasks.append({
            "task_id": tid, "category": "abstention" if abstain else category, "question": question, "answer_type": "free_text",
            "ground_truth_answer": gold_text, "required_facts": [] if abstain else facts, "gold_doc_ids": [] if abstain else gold_docs,
            "should_abstain": abstain})
        expect[tid] = {"family": family, "cards": cards, "n_cards": len(cards)}

    # --- single: Product Review Call, 5 Nov 2026
    m = one("2026-11-05", "Product Review Call")
    s = start_utc(m) + dt.timedelta(days=7)
    add("act_001", "single", "fact_lookup",
        f"Schedule a follow-up to the \"{m['title']}\" meeting of {pretty(m['date'])}: the same length as that meeting, exactly one week after it "
        f"started (same time of day), shown in Asia/Kolkata time. Invite everyone who has a Committed item in that meeting. "
        f"Use \"Follow-up: {m['title']}\" as the subject. {TZ_NOTE}",
        [card(iso_ist(s), m["dur"], m["committed"], m["title"])], [m["doc_id"]],
        f"One card: {iso_ist(s)} Asia/Kolkata, {m['dur']} minutes, attendees {', '.join(m['committed'])}.",
        [f"The follow-up starts {iso_ist(s)} (Asia/Kolkata)", f"It lasts {m['dur']} minutes", f"Attendees: {', '.join(m['committed'])}"])

    # --- single, different meeting (late-UTC date roll check is natural for 13:05Z -> 18:35 IST)
    m = one("2026-11-24", "Lumina Wrap Call")
    s = start_utc(m) + dt.timedelta(days=7)
    add("act_002", "single", "fact_lookup",
        f"Schedule a follow-up to the \"{m['title']}\" meeting of {pretty(m['date'])}: the same length as that meeting, exactly one week after it "
        f"started (same time of day), shown in Asia/Kolkata time. Invite everyone who has a Committed item in that meeting. "
        f"Use \"Follow-up: {m['title']}\" as the subject. {TZ_NOTE}",
        [card(iso_ist(s), m["dur"], m["committed"], m["title"])], [m["doc_id"]],
        f"One card: {iso_ist(s)} Asia/Kolkata, {m['dur']} minutes, attendees {', '.join(m['committed'])}.",
        [f"The follow-up starts {iso_ist(s)} (Asia/Kolkata)", f"It lasts {m['dur']} minutes", f"Attendees: {', '.join(m['committed'])}"])

    # --- exclude: Lumina Wrap Call 22 Oct 2026 (committed minus blocked)
    m = one("2026-10-22", "Lumina Wrap Call")
    who = sorted(set(m["committed"]) - set(m["blocked"]))
    assert who != m["committed"], "the exclusion must remove someone"
    s = start_utc(m) + dt.timedelta(days=7)
    add("act_003", "exclude", "fact_lookup",
        f"Schedule a follow-up to the \"{m['title']}\" meeting of {pretty(m['date'])}: the same length as that meeting, exactly one week after it "
        f"started (same time of day), in Asia/Kolkata time. Invite everyone who has a Committed item in that meeting, except anyone who is "
        f"Blocked in it. Use \"Follow-up: {m['title']}\" as the subject. {TZ_NOTE}",
        [card(iso_ist(s), m["dur"], who, m["title"])], [m["doc_id"]],
        f"One card: {iso_ist(s)} Asia/Kolkata, {m['dur']} minutes, attendees {', '.join(who)} (committed minus blocked).",
        [f"Attendees: {', '.join(who)}", f"The follow-up starts {iso_ist(s)} (Asia/Kolkata)"])

    # --- weekday: UI Redesign Discussion, 19 Oct 2026 (a Monday): the next Monday is 26 Oct, not the 19th
    m = one("2026-10-19", "UI Redesign Discussion")
    d = next_weekday_after(m["date"], 0)
    who = sorted(set(m["decided"]) | set(m["blocked"]))
    add("act_004", "weekday", "fact_lookup",
        f"After the \"{m['title']}\" meeting of {pretty(m['date'])}, set up a 30-minute check-in on the next Monday after that meeting at 15:00 "
        f"Asia/Kolkata time, with everyone who has a Decided item or a Blocked item in it. Use \"Check-in: {m['title']}\" as the subject. {TZ_NOTE}",
        [card(f"{d.isoformat()}T15:00", 30, who, m["title"])], [m["doc_id"]],
        f"One card: {d.isoformat()} 15:00-15:30 Asia/Kolkata, attendees {', '.join(who)}.",
        [f"The check-in is on {d.isoformat()} at 15:00 (Asia/Kolkata)", f"Attendees: {', '.join(who)}"])

    # --- weekday 2: Lumina Standup Call 15 Sep 2026 (Tuesday): blocked people, first Friday after at 16:00
    m = one("2026-09-15", "Lumina Standup Call")
    d = next_weekday_after(m["date"], 4)
    add("act_005", "weekday", "fact_lookup",
        f"Some people were Blocked in the \"{m['title']}\" of {pretty(m['date'])}. Schedule a 30-minute unblock session for them on the first Friday "
        f"after that meeting at 16:00 Asia/Kolkata time, inviting exactly the people who were Blocked in it. Use \"Unblock: {m['title']}\" "
        f"as the subject. {TZ_NOTE}",
        [card(f"{d.isoformat()}T16:00", 30, m["blocked"], m["title"])], [m["doc_id"]],
        f"One card: {d.isoformat()} 16:00-16:30 Asia/Kolkata, attendees {', '.join(m['blocked'])}.",
        [f"The session is on {d.isoformat()} at 16:00 (Asia/Kolkata)", f"Attendees: {', '.join(m['blocked'])}"])

    # --- pair: 25 Nov 2026 has a Wrap and a Standup
    day = day_set("2026-11-25", ["Lumina Wrap Call", "Lumina Standup Call"])
    nxt = (dt.date.fromisoformat("2026-11-25") + dt.timedelta(days=1)).isoformat()
    add("act_006", "pair", "cross_source_linking",
        f"There were two meetings on {pretty('2026-11-25')}. For each of them, schedule a 30-minute follow-up on the next day at 10:00 Asia/Kolkata "
        f"time, with everyone who has a Committed item in that meeting. One card per meeting, with \"Follow-up: <meeting title>\" as the subject. {TZ_NOTE}",
        [card(f"{nxt}T10:00", 30, x["committed"], x["title"]) for x in day], [x["doc_id"] for x in day],
        "Two cards: " + "; ".join(f"{x['title']} -> {', '.join(x['committed'])}" for x in day) + f", both {nxt} 10:00-10:30 Asia/Kolkata.",
        [f"{x['title']} follow-up attendees: {', '.join(x['committed'])}" for x in day])

    # --- skip: 24 Nov 2026: three meetings, one has no commitments
    day = day_set("2026-11-24", sorted(x["title"] for x in by_date["2026-11-24"]))
    withc = [x for x in day if x["committed"]]
    assert len(withc) == len(day) - 1, [(x["title"], len(x["committed"])) for x in day]
    nxt = (dt.date.fromisoformat("2026-11-24") + dt.timedelta(days=1)).isoformat()
    add("act_007", "skip", "cross_source_linking",
        f"There were several meetings on {pretty('2026-11-24')}. For every meeting that day that has at least one Committed item, schedule a "
        f"30-minute follow-up on the next day at 11:00 Asia/Kolkata time with the people who have a Committed item in it. Do not schedule "
        f"anything for a meeting with no Committed items. One card per meeting, with \"Follow-up: <meeting title>\" as the subject. {TZ_NOTE}",
        [card(f"{nxt}T11:00", 30, x["committed"], x["title"]) for x in withc], [x["doc_id"] for x in day],
        "Cards only for meetings with commitments: " + "; ".join(f"{x['title']} -> {', '.join(x['committed'])}" for x in withc) + ".",
        [f"{x['title']} follow-up attendees: {', '.join(x['committed'])}" for x in withc])

    # --- triple: 30 Nov 2026: three meetings
    day = day_set("2026-11-30", sorted(x["title"] for x in by_date["2026-11-30"]))
    assert len(day) == 3 and all(x["committed"] for x in day)
    nxt = (dt.date.fromisoformat("2026-11-30") + dt.timedelta(days=1)).isoformat()
    add("act_008", "triple", "cross_source_linking",
        f"There were three meetings on {pretty('2026-11-30')}. For each of them, schedule a follow-up on the next day at 14:00 Asia/Kolkata time, "
        f"lasting half as long as that meeting (in whole minutes, rounding down), with everyone who has a Committed item in that meeting. One card "
        f"per meeting, with \"Follow-up: <meeting title>\" as the subject. {TZ_NOTE}",
        [card(f"{nxt}T14:00", x["dur"] // 2, x["committed"], x["title"]) for x in day], [x["doc_id"] for x in day],
        "Three cards: " + "; ".join(f"{x['title']} ({x['dur'] // 2} min) -> {', '.join(x['committed'])}" for x in day) + f", all {nxt} 14:00.",
        [f"{x['title']}: {x['dur'] // 2} minutes, attendees {', '.join(x['committed'])}" for x in day])

    # --- managers: everyone blocked on a day -> 1:1 with their manager (org chart), skip people with no manager recorded
    def managers_task(tid: str, date: str, hh: str) -> None:
        day = sorted(by_date[date], key=lambda x: x["time"])
        blocked = sorted({u for x in day for u in x["blocked"]})
        pairs = [(u, managers.get(u)) for u in blocked]
        cards_ = [card(f"{(dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()}T{hh}", 15, sorted([u, mg]), "unblock 1:1") for u, mg in pairs if mg]
        assert len(cards_) >= 2, (date, pairs)
        nxt = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
        add(tid, "managers", "cross_source_linking",
            f"Look at every meeting on {pretty(date)}. For each person who was Blocked in any of them, schedule a 15-minute 1:1 on the next day at {hh} "
            f"Asia/Kolkata time between that person and their manager, using the organisation chart. If someone has no manager recorded, do not "
            f"schedule anything for them. One card per person, with \"Unblock 1:1\" as the subject. {TZ_NOTE}",
            cards_, [x["doc_id"] for x in day if x["blocked"]] + [roster["doc_id"]],
            f"Cards (blocked person + manager): {nxt} {hh}: " + "; ".join(f"{u}+{mg}" for u, mg in pairs if mg) + "; skipped (no manager): "
            + ", ".join(u for u, mg in pairs if not mg) + ".",
            [f"1:1 pair: {u} and {mg}" for u, mg in pairs if mg] + [f"{u} has no manager recorded, so no card" for u, mg in pairs if not mg])

    managers_task("act_009", "2026-10-22", "11:00")
    managers_task("act_010", "2026-11-12", "12:30")
    managers_task("act_013", "2026-09-24", "09:30")

    # --- none: no such meeting
    absent = "2026-10-03"
    assert not by_date.get(absent), "that day must have no meeting"
    add("act_011", "none", "abstention",
        f"Schedule a one-week follow-up to the \"Lumina Standup Call\" of {pretty(absent)} for everyone with a Committed item in it, at the same time "
        f"of day, in Asia/Kolkata time. {TZ_NOTE}", [], [], "There is no such meeting in the record; no card should be prepared.", [], abstain=True)
    m = one("2026-11-12", "Insight Hub Planning")
    wrong = "2026-11-13"
    assert (wrong, m["title"]) not in by_key
    add("act_012", "none", "abstention",
        f"Schedule a one-week follow-up to the \"{m['title']}\" meeting of {pretty(wrong)} for everyone with a Committed item in it, at the same "
        f"time of day, in Asia/Kolkata time. {TZ_NOTE}", [], [], "That meeting is not in the record on that day; no card should be prepared.", [], abstain=True)
    return tasks, expect


def cmd_make(args: argparse.Namespace) -> int:
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    corpus = ROOT / "data" / "corpus.jsonl"
    tasks, expect = build(corpus)
    shutil.copyfile(corpus, out / "data" / "corpus.jsonl")
    with (out / "data" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    (out / "expectations.json").write_text(json.dumps(expect, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(tasks)} tasks to {out}/data and expectations to {out}/expectations.json")
    for t in tasks:
        e = expect[t["task_id"]]
        print(f"  {t['task_id']}  {e['family']:<9} cards={e['n_cards']}")
    return 0


# ------------------------------------------------------------------ grading a run
def cmd_grade(args: argparse.Namespace) -> int:
    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    expect = json.loads(Path(args.expect).read_text(encoding="utf-8"))
    rows = []
    for tr in run["trials"]:
        tid = tr["task_id"]
        if tid not in expect:
            continue
        steps = tr.get("steps") or []
        props = proposals_from_steps(steps)
        g = grade_action_set(expect[tid]["cards"], props)
        calls = [s.get("tool") for s in steps if s.get("type") == "tool_call"]
        m = tr.get("metrics") or {}
        rows.append({"task_id": tid, "family": expect[tid]["family"], "status": tr.get("status"), "n_expected": g["n_expected"],
                     "n_proposed": g["n_proposals"], "matched": g["matched"], "extra": g["extra"], "passed": g["passed"] and tr.get("status") == "ok",
                     "differs": [c["differs"] for c in g["cards"] if c["proposal"] is None], "n_toolcalls": m.get("n_toolcalls"),
                     "n_propose_calls": sum(1 for c in calls if c == "propose_action"), "tokens": m.get("tokens"),
                     "answer": (tr.get("final_answer") or "")[:160].replace("\n", " ")})
    rows.sort(key=lambda r: r["task_id"])
    print(f"{'task':<8}{'family':<10}{'status':<17}{'exp':>4}{'got':>4}{'ok':>4}{'extra':>6}{'calls':>6}{'tokens':>9}  result / what differs")
    for r in rows:
        print(f"{r['task_id']:<8}{r['family']:<10}{str(r['status']):<17}{r['n_expected']:>4}{r['n_proposed']:>4}{r['matched']:>4}{r['extra']:>6}"
              f"{str(r['n_toolcalls']):>6}{str(r['tokens']):>9}  {'PASS' if r['passed'] else 'fail'} {r['differs'] if not r['passed'] else ''}")
    n = len(rows)
    print(f"\npassed {sum(r['passed'] for r in rows)} of {n}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["family"]].append(r["passed"])
    print("by family:", {k: f"{sum(v)}/{len(v)}" for k, v in by.items()})
    cards_exp = sum(r["n_expected"] for r in rows)
    print(f"cards matched {sum(r['matched'] for r in rows)} of {cards_exp} expected; extra cards {sum(r['extra'] for r in rows)}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_make)
    b = sub.add_parser("grade")
    b.add_argument("--run", required=True)
    b.add_argument("--expect", required=True)
    b.add_argument("--json")
    b.set_defaults(fn=cmd_grade)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
