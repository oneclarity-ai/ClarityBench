#!/usr/bin/env python3
"""Masking audit: does a corpus file still contain a real name, email, address or credential pattern?

    python3 scripts/audit_masking.py --corpus <corpus.jsonl> [--private .private] [--json report.json]

Exit code 0 = zero hits, 1 = at least one hit (so it can gate a run), 2 = bad input.

What it checks, per document (`doc_id`, `author`, `channel_or_project` and `text`):
  * every name variant the private maps know (person names, logins, emails, the display names, the manual aliases) and every organisation /
    product term in the organisation map, as whole words, case-insensitive. A variant shorter than 4 characters is skipped (too many false
    hits); the maps are read from ``--private`` (person_map.json, org_map.json, display_names.json, tools/extra_aliases.json);
  * patterns that must never survive masking: an email address, a web address, an IPv4 address, a long unbroken token (32+ characters),
    a secret-looking assignment (password=, token:, api_key=), known key prefixes (sk-, ghp_, AKIA, eyJ), a private-key header, and a
    phone-like number (10+ digits).
It NEVER prints a matched string, a name, or any text: only the document id, the class of the hit and counts.

Limit, stated plainly: this catches what the maps know. A real name that is in no map (an outside guest, a customer contact) cannot be found
by list matching, so ``0 hits`` means "no known name or pattern survived", not "provably no personal data". The audit also reports how many
distinct person pseudonyms appear, so an unexpected number is visible.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

MIN_VARIANT = 4

PATTERNS: Dict[str, "re.Pattern[str]"] = {
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"),
    "url": re.compile(r"https?://\S+|\bwww\.\S+"),
    "ip": re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    "long_token": re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"),
    "secret_assignment": re.compile(r"(?i)\b(pass(?:word|wd)?|pwd|secret|token|api[_ -]?key|access[_ -]?key|client[_ -]?secret)\b\s*[:=]\s*(?!\[REDACTED\])\S+"),
    "key_prefix": re.compile(r"\b(?:sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{12,}|eyJ[A-Za-z0-9_\-]{10,})"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d[\d\s\-()]{9,}\d)(?!\d)"),
}
PSEUDONYM = re.compile(r"\buser_\d+\b")


def load_variants(private: Path) -> List[Tuple[str, str, bool]]:
    """``[(variant, source, case_sensitive)]``: the strings that must not appear. ``source`` is a map name, never the variant itself in
    any output. An organisation term the masker treats as case-sensitive (third field of its map entry) is matched case-sensitively here
    too: a lowercase common word is not a leak."""
    out: List[Tuple[str, str, bool]] = []

    def add(v: Any, src: str, cs: bool = False) -> None:
        v = " ".join(str(v or "").split())
        if len(v) >= MIN_VARIANT and not PSEUDONYM.fullmatch(v):
            out.append((v, src, cs))

    pm = private / "person_map.json"
    if pm.is_file():
        for p in json.loads(pm.read_text(encoding="utf-8")).values():
            for n in p.get("names") or []:
                add(n, "person_name")
                toks = str(n).split()
                if len(toks) > 1:
                    add(toks[0], "person_name")
                    if len(toks[-1]) >= 5:
                        add(toks[-1], "person_name")
            for k, src in (("logins", "login"), ("emails", "email")):
                for v in p.get(k) or []:
                    add(v, src)
    om = private / "org_map.json"
    if om.is_file():
        for ent in json.loads(om.read_text(encoding="utf-8")):
            add(ent[0], "org_term", len(ent) > 2 and bool(ent[2]))
    dn = private / "display_names.json"
    if dn.is_file():
        d = json.loads(dn.read_text(encoding="utf-8"))
        for v in (d.values() if isinstance(d, dict) else d):
            add(v, "display_name")
    ea = private / "tools" / "extra_aliases.json"
    if ea.is_file():
        for ent in json.loads(ea.read_text(encoding="utf-8")):
            add(ent[0], "alias")
    seen, uniq = set(), []
    for v, src, cs in out:
        key = (v if cs else v.lower(), cs)
        if key not in seen:
            seen.add(key)
            uniq.append((v, src, cs))
    return uniq


def compile_variants(variants: Iterable[Tuple[str, str, bool]]) -> List[Tuple["re.Pattern[str]", str]]:
    return [(re.compile(r"(?<![A-Za-z0-9_])" + re.escape(v).replace(r"\ ", r"\s+") + r"(?![A-Za-z0-9_])", 0 if cs else re.I), src)
            for v, src, cs in variants]


def audit_doc(doc: Dict[str, Any], names: List[Tuple["re.Pattern[str]", str]]) -> List[str]:
    """The hit classes found in one document (a class can appear once per document here; counts of occurrences are not reported)."""
    author = doc.get("author")
    blob = "\n".join([str(doc.get("text") or ""), str(doc.get("channel_or_project") or ""),
                      " ".join([author] if isinstance(author, str) else [str(a) for a in author or []])])
    hits: List[str] = []
    for rx, src in names:
        if rx.search(blob):
            hits.append(f"name:{src}")
    for cls, rx in PATTERNS.items():
        if rx.search(blob):
            hits.append(cls)
    return sorted(set(hits))


def audit_corpus(docs: Iterable[Dict[str, Any]], private: Path) -> Dict[str, Any]:
    names = compile_variants(load_variants(private))
    per_doc: Dict[str, List[str]] = {}
    pseudonyms = set()
    n = 0
    for d in docs:
        n += 1
        h = audit_doc(d, names)
        if h:
            per_doc[str(d.get("doc_id"))] = h
        pseudonyms.update(PSEUDONYM.findall(str(d.get("text") or "")))
    by_class: Dict[str, int] = {}
    for hs in per_doc.values():
        for h in hs:
            by_class[h] = by_class.get(h, 0) + 1
    return {"docs": n, "docs_with_hits": len(per_doc), "hits_by_class": dict(sorted(by_class.items())), "variants_checked": len(names),
            "distinct_pseudonyms": len(pseudonyms), "per_doc": per_doc, "passed": not per_doc}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True)
    p.add_argument("--private", default=str(Path(__file__).resolve().parent.parent / ".private"))
    p.add_argument("--json")
    args = p.parse_args(argv)
    corpus = Path(args.corpus)
    if not corpus.is_file() or not Path(args.private).is_dir():
        print("audit_masking: corpus file or private directory not found", file=sys.stderr)
        return 2
    docs = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = audit_corpus(docs, Path(args.private))
    print(f"docs {rep['docs']} | docs with hits {rep['docs_with_hits']} | name/pattern variants checked {rep['variants_checked']} | "
          f"distinct pseudonyms {rep['distinct_pseudonyms']}")
    for k, v in rep["hits_by_class"].items():
        print(f"  {k}: {v} document(s)")
    print("MASKING AUDIT:", "PASS (0 hits)" if rep["passed"] else "FAIL")
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
