"""Scrub secrets and identifying strings out of a corpus.jsonl before release (28 Dec 2026, Session 4).

    python3 scripts/scrub_corpus.py --check  FILE...     # dry run: what would change (counts and document ids only)
    python3 scripts/scrub_corpus.py --apply  FILE...     # rewrite FILE in place; the original is saved once under .private/corpus_originals/<sha12>/
    python3 scripts/scrub_corpus.py --verify FILE...     # fail if a known real value is still present

Rules (each one finds its target by PATTERN, so this file never contains a real secret):
  R1  Azure Storage account keys (`AccountKey=<88-char base64>`) are replaced by a random 88-character base64 string. The same real key always maps to the same
      fake one. The real->fake map lives in `.private/scrub_map.json` (git-ignored; never published) so a later run is repeatable and --verify can look for the real values.
  R2  Storage account names that contain the company name (pattern in the private rules, `storage_account_pattern`) are renamed `examplestorage...` everywhere in the text.
  R3  Secret assignments in pasted env files and JSON: `NAME_(PASSWORD|SECRET|API_KEY|TOKEN|CLIENT_SECRET|...)=value` and `"password": "value"`.
  R4  `Bearer <token>` values.
  R5  Header values such as `x-api-key: value`, `X-Internal-Token: value`.
  R6  `Key: value` / `key generated: value` lines (value must mix letters and digits).
  R7  SQL passwords: `IDENTIFIED BY '...'`, `PASSWORD '...'`.
  R8  Command-line flags: `--client-secret value`, `--api-key value`, `--password value`, ...
  R9  Fragments: any piece (10+ characters) of a secret value learned by R1 to R8 that is still present anywhere in the corpus (an earlier masking pass split some pasted
      env files, leaving halves of keys behind) is replaced. Needs two passes over the corpus, which `process` does.
  R11 Test-account credentials: the token after `[EMAIL]` or `password`/`pass` that looks like a password (8-40 characters, a lowercase letter and a digit, no `/`, `.` or `(`).
  R10 Generated-key look-alikes: a token of 24+ characters with 4+ special characters (`!@#$%^&*+~`), letters and digits, and no URL/path/code characters
      (this is the shape of a Django secret key); the value after `NAME=` if there is one.
Document ids, order, authors and timestamps are never touched; only the `text` field changes, and only where a rule matches.
More rules (tokens, tenant names, hostnames, company-name forms) go in RULES below; each needs a decision first (see .private/audit/confidentiality_audit.md).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIV = ROOT / ".private"
MAP_FILE = PRIV / "scrub_map.json"
ORIG_DIR = PRIV / "corpus_originals"

KEY_RX = re.compile(r"(AccountKey=)([A-Za-z0-9+/]{40,}={0,2})")
try:
    _PR = json.loads((PRIV / "mask_rules.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    _PR = {}
ACCT_RX = re.compile(_PR["storage_account_pattern"]) if _PR.get("storage_account_pattern") else None  # the real name lives only in the private rules


SECRET_NAMES = (r"PASSWORD|PASSWD|PWD|SECRET|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|TOKEN|CONNECTION_?STRING|CLIENT_?SECRET|CREDENTIAL|APP_?PASSWORD|AUTH_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY")
ENV_RX = re.compile(r"(?<![A-Za-z0-9])([A-Z][A-Z0-9_]*(?:" + SECRET_NAMES + r")S?[A-Z0-9_]*)(\s*[=:]\s*[\"']?)([^\s\"']{6,})")
JSON_RX = re.compile(r'("(?:[A-Za-z_]*)(?:password|passwd|secret|api_?key|access_?key|private_?key|token|credential)[A-Za-z_]*"\s*:\s*")([^"]{6,})(")', re.I)
BEARER_RX = re.compile(r"(Bearer\s+)([A-Za-z0-9\-_\.=~]{12,})", re.I)
HEADER_RX = re.compile(r"(x-[a-z\-]*(?:key|token|secret)[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9\-_\.=~]{16,})", re.I)
KEYCOLON_RX = re.compile(r"(?i)(\b(?:api[ _-]?)?(?:key|secret|token|password|passwd|pwd)(?: generated| is)?\s*[:=]\s*)([A-Za-z0-9+/_\-\.~!@#$%^&*()=]{16,})")
SQLPW_RX = re.compile(r"(?i)((?:IDENTIFIED BY|PASSWORD)\s+['\"])([^'\"\s]{6,})(['\"])")
CLI_RX = re.compile(r"(--(?:client-secret|api-key|access-key|password|passwd|token|secret|key)[ =])([^\s\\]{8,})")
MASK_WORDS = {"lumina", "veridan"}
PLACE_RX = re.compile(r"^(?:\[|<|\$|\{|%|x{3,}|\*{3,}|\.{3}|your|example|changeme|dummy|test|none|null|true|false|todo|undefined|string|process\.|os\.|env\.|config\.|settings\.|secrets\.|vault|redacted|https?:|get[A-Z_]|read)", re.I)


def _is_placeholder(v: str) -> bool:
    v = v.rstrip(",;)")
    if len(v) < 6 or PLACE_RX.match(v) or re.search(r"\s", v) or v.lower() in MASK_WORDS:
        return True
    if re.fullmatch(r"[A-Z][A-Za-z]*(?:-[A-Z][A-Za-z]*)+", v) or re.fullmatch(r"[a-z]+:[A-Za-z_]+", v):
        return True  # an HTTP header NAME (X-Internal-Token) or a `vault:NAME` pointer, not a value
    if re.match(r"^[A-Z][A-Z0-9_]{3,}=", v) or re.search(r"=[^=]", v):
        return True  # the next variable's name (`NAME= NEXT_NAME=`) or a compound string such as a connection string: handled elsewhere
    if re.fullmatch(r"[A-Z][A-Z_]*[A-Z]", v) or re.fullmatch(r"[A-Z0-9_]+(?:\(\))?", v) and not re.search(r"\d{3}", v):
        return True  # ALL_CAPS_NAME style: a variable name, not a value
    if re.fullmatch(r"[a-z_.\-]+", v) and len(v) < 32:
        return True  # plain lowercase words/dotted names: code or a name
    return False


def _shape_fake(real: str) -> str:
    out = []
    for ch in real:
        if ch.isdigit():
            out.append(secrets.choice("0123456789"))
        elif ch.islower() and ch.isascii():
            out.append(secrets.choice("abcdefghijklmnopqrstuvwxyz"))
        elif ch.isupper() and ch.isascii():
            out.append(secrets.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        else:
            out.append(ch)
    fake = "".join(out)
    return fake if fake != real else _shape_fake(real)


def _value_fake(real: str, m: dict) -> str:
    h = hashlib.sha256(real.encode()).hexdigest()[:16]
    ent = m.setdefault("values", {})
    if h not in ent:
        ent[h] = {"real": real, "fake": _shape_fake(real)}
    return ent[h]["fake"]


def _frag_fake(seg: str, m: dict) -> str:
    ent = m.setdefault("frag_fakes", {})
    if seg not in ent:
        ent[seg] = _shape_fake(seg)
    return ent[seg]


def _known_fake(v: str, m: dict) -> bool:
    fakes = [e["fake"] for e in m.get("values", {}).values()] + [e["fake"] for e in m["keys"].values()] + list(m.get("frag_fakes", {}).values())
    return any(v == f or (len(v) >= 8 and v in f) for f in fakes)  # a piece of a fake is still a fake (keeps the script idempotent)


FRAG_N = 10
CRED_PAIR_RX = re.compile(r"(\[EMAIL\]\s+|\b(?:password|passwd|pwd|pass)\b\s*[:=\-]?\s*)([^\s\[\]<>\"'`(]{8,40})", re.I)


def _cred_pair(mo: re.Match, m: dict, changes: list | None) -> str:
    v = mo.group(2)
    core = v.rstrip(".,;)")
    if (_known_fake(core, m) or _is_placeholder(core) or not re.search(r"[a-z]", core) or not re.search(r"\d", core)
            or re.search(r"[/.*(]", core)):
        return mo.group(0)
    if changes is not None:
        changes.append("R11")
    return mo.group(1) + _value_fake(core, m) + v[len(core):]


def _generated_key(mo: re.Match, m: dict, changes: list | None) -> str:
    t = mo.group(0)
    nm = re.match(r"^([A-Z][A-Z0-9_]*=)(.+)$", t)
    pre, v = ("", t) if not nm else (nm.group(1), nm.group(2))
    core = v.rstrip(".,;)")
    if (len(core) < 24 or _known_fake(core, m) or not re.search(r"\d", core) or not re.search(r"[A-Za-z]", core)
            or sum(ch in "!@#$%^&*+~" for ch in core) < 4 or re.search(r"://|[?/`\[\]{}\"'\\]", core) or re.search(r"\.[A-Za-z]", core)):
        return t
    if changes is not None:
        changes.append("R10")
    return pre + _value_fake(core, m) + v[len(core):]


def _frag_index(m: dict) -> set:
    """All FRAG_N-character windows of every learned real value that mixes at least three kinds of characters (so ordinary words never match)."""
    out = set()
    for e in list(m["keys"].values()) + list(m.get("values", {}).values()):
        r = e["real"]
        if "[" in r:
            continue  # already partly masked by an earlier pass (`...~[REDACTED]`): the marker would match everywhere
        if len(r) >= FRAG_N and sum(bool(re.search(q, r)) for q in (r"\d", r"[a-z]", r"[A-Z]", r"[^A-Za-z0-9]")) >= 3:
            out.update(r[i:i + FRAG_N] for i in range(len(r) - FRAG_N + 1))
    return out


def _scrub_fragments(text: str, m: dict, frag: set, changes: list | None) -> str:
    n = len(text)
    hit = [False] * n
    for i in range(n - FRAG_N + 1):
        if text[i:i + FRAG_N] in frag:
            for k in range(i, i + FRAG_N):
                hit[k] = True
    if not any(hit):
        return text
    out, i = [], 0
    while i < n:
        if hit[i]:
            j = i
            while j < n and hit[j]:
                j += 1
            seg = text[i:j]
            out.append(seg if _known_fake(seg, m) else _frag_fake(seg, m))
            if changes is not None:
                changes.append("R9")
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _load_map() -> dict:
    if MAP_FILE.exists():
        return json.loads(MAP_FILE.read_text(encoding="utf-8"))
    return {"keys": {}}


def _save_map(m: dict) -> None:
    PRIV.mkdir(exist_ok=True)
    MAP_FILE.write_text(json.dumps(m, indent=1), encoding="utf-8")
    os.chmod(MAP_FILE, 0o600)


def _fake_key(real: str) -> str:
    """Random, same shape as an Azure storage key: 64 random bytes in standard base64 = 88 characters ending '=='."""
    n = len(real.rstrip("="))
    raw = secrets.token_bytes(64)
    out = base64.b64encode(raw).decode()
    return out if len(out) == len(real) else out[: len(real) - 2] + "=="  # fallback for unusual lengths


def scrub_text(text: str, m: dict, changes: list | None = None, frag: set | None = None) -> str:
    def key_sub(mo: re.Match) -> str:
        real = mo.group(2)
        if _known_fake(real, m):
            return mo.group(0)
        h = hashlib.sha256(real.encode()).hexdigest()[:16]
        if h not in m["keys"]:
            m["keys"][h] = {"real": real, "fake": _fake_key(real)}
        if changes is not None:
            changes.append("R1")
        return mo.group(1) + m["keys"][h]["fake"]

    text = KEY_RX.sub(key_sub, text)

    def acct_sub(mo: re.Match) -> str:
        if changes is not None:
            changes.append("R2")
        return "examplestorage" + mo.group(1)

    if ACCT_RX is not None:
        text = ACCT_RX.sub(acct_sub, text)

    def val_sub(rule: str, vg: int, mixed: bool = False):
        def f(mo: re.Match) -> str:
            v = mo.group(vg)
            vv = v.rstrip(",;)")
            if _is_placeholder(vv) or _known_fake(vv, m):
                return mo.group(0)
            if mixed and not (re.search(r"\d", vv) and re.search(r"[A-Za-z]", vv)):
                return mo.group(0)
            fake = _value_fake(vv, m)
            if changes is not None:
                changes.append(rule)
            g = mo.group(0)
            lo = mo.start(vg) - mo.start(0)
            return g[:lo] + fake + g[lo + len(vv):]
        return f

    text = ENV_RX.sub(val_sub("R3", 3), text)
    text = JSON_RX.sub(val_sub("R3", 2), text)
    text = BEARER_RX.sub(val_sub("R4", 2), text)
    text = HEADER_RX.sub(val_sub("R5", 2), text)
    text = KEYCOLON_RX.sub(val_sub("R6", 2, mixed=True), text)
    text = SQLPW_RX.sub(val_sub("R7", 2), text)
    text = CLI_RX.sub(val_sub("R8", 2), text)
    text = re.sub(r"\S{24,}", lambda mo: _generated_key(mo, m, changes), text)
    text = CRED_PAIR_RX.sub(lambda mo: _cred_pair(mo, m, changes), text)
    if frag:
        text = _scrub_fragments(text, m, frag, changes)
    return text


def process(path: Path, apply: bool) -> dict:
    m = _load_map()
    before = path.read_bytes()
    sha12 = hashlib.sha256(before).hexdigest()[:12]
    out_lines, per_doc = [], {}
    n = 0
    lines = before.decode("utf-8").split("\n")
    for line in lines:  # pass 1: learn every secret value (R1 to R8); nothing is written
        if line.strip():
            scrub_text(json.loads(line)["text"], m)
    frag = _frag_index(m)
    for line in lines:
        if not line.strip():
            out_lines.append(line)
            continue
        d = json.loads(line)
        n += 1
        ch: list = []
        t2 = scrub_text(d["text"], m, ch, frag)
        if ch:
            per_doc[d["doc_id"]] = {r: ch.count(r) for r in set(ch)}
            d["text"] = t2
            line = json.dumps(d, ensure_ascii=False)
        out_lines.append(line)
    after = "\n".join(out_lines).encode("utf-8")
    res = {"file": str(path.relative_to(ROOT)), "docs": n, "docs_changed": len(per_doc), "replacements": sum(sum(v.values()) for v in per_doc.values()),
           "by_rule": {r: sum(v.get(r, 0) for v in per_doc.values()) for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11")}, "sha_before": sha12, "ids": sorted(per_doc)}
    if apply and per_doc:
        keep = ORIG_DIR / sha12
        if not (keep / "corpus.jsonl").exists():
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, keep / "corpus.jsonl")
        _save_map(m)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(after)
        os.replace(tmp, path)
        res["sha_after"] = hashlib.sha256(after).hexdigest()[:12]
    elif apply:
        _save_map(m)
    return res


def verify(path: Path) -> list:
    m = _load_map()
    t = path.read_text(encoding="utf-8")
    bad = [h for h, v in m["keys"].items() if v["real"] in t]
    bad += [h for h, v in m.get("values", {}).items() if v["real"] in t]
    frag = _frag_index(m)
    n = len(t)
    if any(t[i:i + FRAG_N] in frag for i in range(n - FRAG_N + 1)):
        bad.append("fragment")
    bad += ["account-name"] if ACCT_RX is not None and ACCT_RX.search(t) else []
    return bad


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    files = [Path(p).resolve() for p in sys.argv[2:]]
    if mode not in ("--check", "--apply", "--verify") or not files:
        sys.exit(__doc__)
    for f in files:
        if mode == "--verify":
            bad = verify(f)
            print(("FAIL " if bad else "ok   ") + str(f.relative_to(ROOT)), bad if bad else "")
        else:
            r = process(f, apply=(mode == "--apply"))
            print({k: v for k, v in r.items() if k != "ids"}, "ids:", r["ids"][:30], "..." if len(r["ids"]) > 30 else "")
