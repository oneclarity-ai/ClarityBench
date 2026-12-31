"""Mask the company and tenant names, infrastructure names, personal emails and business amounts in corpus and task files (28 Dec 2026, Session 4).

This file is generic and publishable: it contains NO real name and no real factor. Everything specific lives in the private file `.private/mask_rules.json`.

    from scripts.mask_corpus import mask_text, load_rules
    python3 scripts/mask_corpus.py --self-test

Rules (applied in this order to every text):
  M1  Brand: any spelling of the company brand (pattern `brand_pattern` in the private rules) becomes the mask word "Lumina", keeping the letter case
      (ExampleCorpBackend -> LuminaCorpBackend, EXAMPLE_API_KEY -> LUMINA_API_KEY, DevExample -> DevLumina). Plain English never contains it in this corpus.
  M2  Tenant: the real tenant / legal name (a pattern in the private rules) becomes "Lumina", case kept.
  M3  Infrastructure names: exact names from the private rules (VM, resource group, MySQL server), longest first.
  M4  Personal emails: `local@domain.tld` and `local%40domain.tld` become `[EMAIL]` unless the local part starts with `user_` or is a role mailbox.
  M5  Business amounts: every currency amount of at least `amount_min_value` (default 100), the amounts in `extra_amount_literals`, and money in millions or billions only when the
      text around it talks about funding, is multiplied by one private factor and written in the same style (grouping, decimals, k/lakh suffix). One factor for every currency, so
      ratios, percentages and the rupee/dollar relation stay consistent. Per-million-token prices (`$2/M`) and small amounts are left alone.
  M7  Generalise: phrases that describe a specific product security flaw (list `generalise` in the private rules, applied in order, case-insensitive) become generic wording,
      so the existence of a finding and its status stay but its mechanics do not.
  M8  IPv6 addresses (at least six groups of hex digits separated by colons, so a time such as 12:30:45 or a code path never matches) become `[IP]`, like the IPv4 addresses
      that were already masked when the documents were exported.
The same function is applied to documents and to task text, so a question and its documents always agree.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES_FILE = ROOT / ".private" / "mask_rules.json"

_SUFV = {"k": 1e3, "K": 1e3, "M": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "cr": 1e7, "L": 1e5, "billion": 1e9, "B": 1e9}
CUR = r"(?:₹|\bINR\s?|\bRs\.?\s?|\bUSD\s?|\$)\s?"
NUM = r"\d[\d,]*(?:\.\d+)?"
SUF = r"(?:\s?(?:k|K|M|lakhs?|crore|cr|L|million|billion|B)\b)?"
PRE_RX = re.compile(r"(" + CUR + r")(" + NUM + r")(?:(\s?[-–]\s?)(" + NUM + r"))?(" + SUF + r")")
POST_RX = re.compile(r"(" + NUM + r")(" + SUF + r")(\s?(?:INR|rupees|Rs\b|USD|dollars)\b)")
AMOUNT_RX = re.compile(r"(?P<pre>" + PRE_RX.pattern + r")|(?P<post>" + POST_RX.pattern + r")")
ROLE_BOXES = {"git", "ssh", "azureuser", "root", "admin", "noreply", "no-reply", "info", "support", "contact", "sales", "hello", "team", "security", "help", "billing", "me"}
IPV6_RX = re.compile(r"(?<![0-9A-Za-z:])(?:[0-9A-Fa-f]{1,4}:){5,7}[0-9A-Fa-f]{1,4}(?![0-9A-Za-z:])")
EMAIL_RX = re.compile(r"(?<![A-Za-z0-9._%+\-])([A-Za-z0-9._\-]{2,})(%40|@)((?:[A-Za-z0-9\-]+\.)+(?:com|net|org|ai|io|in|co|dev|app|cloud|us|uk|edu|gov|tech|onmicrosoft\.com)\b)", re.I)


def load_rules() -> dict:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))


def _case_like(src: str, word: str) -> str:
    if src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word.capitalize()
    return word.lower()


def _fmt(value: float, like: str, decimals_like: str) -> str:
    """Write `value` in the style of `like` (a digit string with optional commas and decimals)."""
    d = len(decimals_like.split(".")[1]) if "." in decimals_like else 0
    v = round(value, d)
    ip = f"{int(v):d}" if d == 0 else f"{v:.{d}f}".split(".")[0]
    frac = "" if d == 0 else "." + f"{v:.{d}f}".split(".")[1]
    if "," not in like:
        return ip + frac
    indian = bool(re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?", like))
    if indian and len(ip) > 3:
        head, tail = ip[:-3], ip[-3:]
        head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
        return head + "," + tail + frac
    return f"{int(ip):,d}" + frac


def _scale_number(num: str, suffix: str | None, f: float) -> str:
    n = float(num.replace(",", ""))
    new = n * f
    if new == n:
        return num
    mult = _SUFV.get((suffix or "").strip(), 1.0)
    if mult == 1.0 or "." in num:
        return _fmt(round(new) if mult == 1.0 else new, num, num)
    r = round(new)
    if r in (0, round(n)) and n < 10:  # "$1M" must not round back to "$1M" (or to 0): keep a decimal
        out = _fmt(new, num, "0.0")
        return out if float(out.replace(",", "")) != n else _fmt(new, num, "0.00")
    return _fmt(new, num, num)


def mask_text(text: str, rules: dict, stats: dict | None = None) -> str:
    def bump(k: str) -> None:
        if stats is not None:
            stats[k] = stats.get(k, 0) + 1

    # M1 brand
    def brand(mo: re.Match) -> str:
        bump("M1")
        return _case_like(mo.group(0), "Lumina")

    if rules.get("brand_pattern"):
        text = re.sub(rules["brand_pattern"], brand, text)
    # M2 tenant
    ten = rules.get("tenant_pattern")
    if ten:
        text = re.sub(ten, lambda mo: (bump("M2"), _case_like(mo.group(0), "Lumina"))[1], text)
    # M3 names, longest first
    names = {a: b for a, b in rules.get("names", [])}
    if names:  # one pass over the original text, longest name first, so a replacement is never replaced again
        name_rx = re.compile(r"(?<![A-Za-z0-9_\-])(?:" + "|".join(re.escape(a) for a in sorted(names, key=len, reverse=True)) + r")(?![A-Za-z0-9_]|-[A-Za-z0-9])")
        text = name_rx.sub(lambda mo: (bump("M3"), names[mo.group(0)])[1], text)
    # M7 generalise product vulnerabilities (before emails/amounts so the patterns see the text as written)
    for pat, rep in rules.get("generalise", []):
        text, n7 = re.subn(pat.replace(" ", r"\s+"), rep, text, flags=re.I)  # a document may break the line inside a phrase
        if n7:
            bump("M7")
    # M4 personal emails
    def email(mo: re.Match) -> str:
        loc = mo.group(1)
        if loc.lower().startswith("user_") or loc.lower() in ROLE_BOXES or re.fullmatch(r"v\d+|\d+", mo.group(3)):
            return mo.group(0)
        bump("M4")
        return "[EMAIL]"

    text = EMAIL_RX.sub(email, text)
    # M8 IPv6 addresses
    text = IPV6_RX.sub(lambda mo: (bump("M8"), "[IP]")[1], text)
    # M5 amounts
    f = rules["amount_factor"]
    lo = rules.get("amount_min_value", 100)
    fw = [w.lower() for w in rules.get("funding_words", rules.get("amount_funding_words", []))]
    near = rules.get("amount_anchor_distance", 60)

    def parts(mo: re.Match):
        """(value in units, is_dollar_sign, suffix, tail) of one amount match."""
        if mo.group("pre") is not None:
            cur, n1, sep, n2, suf = mo.group(2), mo.group(3), mo.group(4), mo.group(5), mo.group(6)
            mult = _SUFV.get((suf or "").strip(), 1.0)
            v1 = float(n1.replace(",", "")) * (mult if (suf or sep) else 1.0)
            v2 = float(n2.replace(",", "")) * mult if n2 else 0
            return max(v1, v2), cur.strip() == "$", (suf or ""), text[mo.end(): mo.end() + 10]
        n, suf = mo.group(8), mo.group(9)
        return float(n.replace(",", "")) * _SUFV.get((suf or "").strip(), 1.0), False, (suf or ""), ""

    def big_ok(v: float, suf: str, ctx: str, tail: str) -> bool:
        if re.match(r"\s?/\s?\d*\s?[Mm]\b|\s?per\s+(?:1M|M|million)", tail):
            return False  # a per-million-token price
        if suf.strip() in ("M", "million", "B", "billion"):
            return any(w in ctx.lower() for w in fw)
        return v >= lo

    matches = list(AMOUNT_RX.finditer(text))
    anchors = []
    for mo in matches:
        v, dollar, suf, tail = parts(mo)
        if big_ok(v, suf, text[max(0, mo.start() - 80): mo.end() + 80], tail):
            anchors.append((mo.start(), mo.end()))

    def eligible(mo: re.Match) -> bool:
        v, dollar, suf, tail = parts(mo)
        if big_ok(v, suf, text[max(0, mo.start() - 80): mo.end() + 80], tail):
            return True
        if re.match(r"\s?/\s?\d*\s?[Mm]\b|\s?per\s+(?:1M|M|million)", tail) or suf.strip() in ("M", "million", "B", "billion"):
            return False
        if v < 10:
            return False
        if not dollar:
            return True  # rupee amounts are never code
        # a small dollar amount is scaled only when it sits next to a bigger amount (so "$110 to $70" keeps its ratio); `$1`, `$10` in code stay
        return any(abs(mo.start() - e) <= near or abs(st - mo.end()) <= near for st, e in anchors)

    def amount(mo: re.Match) -> str:
        if not eligible(mo):
            return mo.group(0)
        bump("M5")
        if mo.group("pre") is not None:
            cur, n1, sep, n2, suf = mo.group(2), mo.group(3), mo.group(4), mo.group(5), mo.group(6)
            out = cur + _scale_number(n1, suf, f)
            if n2:
                out += sep + _scale_number(n2, suf, f)
            return out + (suf or "")
        n, suf, cur = mo.group(8), mo.group(9), mo.group(10)
        return _scale_number(n, suf, f) + (suf or "") + cur

    text = AMOUNT_RX.sub(amount, text)
    # extra literals (plain business figures with no currency sign)
    for lit in sorted(rules.get("extra_amount_literals", []), key=len, reverse=True):
        pat = re.compile(r"(?<![\d,.])" + re.escape(lit) + r"(?![\d,]|\.\d)")
        m = re.match(r"(\d[\d,]*(?:\.\d+)?)([kKM])?$", lit)
        if m:
            new = _scale_number(m.group(1), m.group(2), f) + (m.group(2) or "")
            text, n = pat.subn(new, text)
            if n:
                bump("M5")
    return text


def _self_test() -> None:
    r = {"amount_factor": 0.5, "amount_min_value": 100, "names": [["vm-x", "vm-y"]], "tenant_pattern": r"(?i)acmecorp", "brand_pattern": r"(?i)(?:the)?examplebrand", "extra_amount_literals": ["3,999"]}
    t = "TheExampleBrandCorpBackend THEEXAMPLEBRAND_KEY DevExampleBrand acmecorp vm-x joe%40foo.com user_1@foo.com ₹15,262 ₹6-10k 27K INR $2/M ₹5 3,999 ₹12,34,567 $1.5M"
    o = mask_text(t, r)
    assert "Lumina" in o and "LUMINA_KEY" in o and "DevLumina" in o and "lumina" in o.split()[3].lower() and "vm-y" in o and "[EMAIL]" in o and "user_1@foo.com" in o, o
    assert "₹7,631" in o and "₹3-5k" in o and "14K INR" in o and "$2/M" in o and "₹5 " in o and "2,000 " in o or "2,000" in o, o
    assert "₹6,17,284" in o and "$1.5M" in o, o
    assert mask_text(o, {**r, "amount_factor": 1.0}) == o
    v6 = mask_text("IPv6: 2001:0db8:85a3:0000:0000:8a2e:0370:7334 IPv4: [IP] at 12:30:45 and ::1 and a:b", r)
    assert v6 == "IPv6: [IP] IPv4: [IP] at 12:30:45 and ::1 and a:b", v6
    print("self-test ok:", o)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        sys.exit(__doc__)
