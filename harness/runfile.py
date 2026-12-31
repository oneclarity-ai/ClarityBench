"""One structured file per run: ``<run-dir>/run.json``.

While a run is going each trial is saved the moment it ends, as ``transcripts/<trial_id>.json`` next to ``manifest.json``
(a journal: a crash at trial 80 of 100 loses nothing). When the run ends the harness assembles ONE file from it::

    {
      "format": "oc-bench-run/1",
      "agent": {"agent_target": ..., "model_version": ..., "card_ref": ...},   # said once, not on every trial
      "manifest": { ... the run manifest: system card, hashes of corpus, tools and code, limits, run arguments ... },
      "trials": [ {trial record}, ... ]        # in task order, then trial number
    }

and removes the journal only after reading ``run.json`` back and finding every trial in it. Grades are NOT in this file:
``grade`` writes ``scores.jsonl`` and ``summary.json`` beside it, so a run can be re-graded (a better judge, a changed pass
rule) without touching what the agent did.

A trial record is the transcript without what the run says once (``agent_target``, ``model_version``, ``card_ref``,
``schema_version``) and without ``attempt`` when it is 1; steps leave out fields that are empty. Reading puts them back, so
code that works on ``Transcript`` objects does not change.

Reading falls back, in this order, to the journal of an unfinished or crashed run (``transcripts/`` + ``manifest.json``),
which is also the layout older runs (run 1) use. Both are loaded into the same ``Transcript`` objects.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from schemas import Transcript

RUN_FILE = "run.json"
FORMAT = "oc-bench-run/1"
JOURNAL_DIR = "transcripts"
MANIFEST_FILE = "manifest.json"
_RUN_LEVEL = ("agent_target", "model_version", "card_ref", "schema_version")


class RunFileError(ValueError):
    """A run file or journal could not be read or is not what it claims to be. The message names the file, not content."""


# --------------------------------------------------------------------------- #
# Building and reading the document
# --------------------------------------------------------------------------- #
def _agent_block(manifest: Optional[dict], transcripts: Sequence[Transcript]) -> Dict[str, Any]:
    first = next(iter(transcripts), None)
    card = (manifest or {}).get("system_card") or {}
    return {
        "agent_target": first.agent_target if first else str(card.get("name") or (manifest or {}).get("adapter") or "unknown"),
        "model_version": first.model_version if first else str(card.get("version") or "unknown"),
        "card_ref": (first.card_ref if first and first.card_ref else (manifest or {}).get("system_card_sha256")),
        "schema_version": first.schema_version if first else 2,
    }


def trial_record(tr: Transcript, agent: Dict[str, Any]) -> Dict[str, Any]:
    """The transcript as stored in ``trials``: run-level fields left out when they equal the run's, empty step fields left out."""
    d = tr.model_dump(mode="json")
    d["steps"] = [s.model_dump(mode="json", exclude_none=True) for s in tr.steps]
    for key in _RUN_LEVEL:
        if d.get(key) == agent.get(key):
            d.pop(key, None)
    if d.get("attempt") == 1:
        d.pop("attempt", None)
    return d


def build_run_document(manifest: Optional[dict], transcripts: Sequence[Transcript]) -> Dict[str, Any]:
    agent = _agent_block(manifest, transcripts)
    return {
        "format": FORMAT,
        "agent": agent,
        "manifest": manifest,
        "trials": [trial_record(t, agent) for t in transcripts],
    }


def transcripts_from_document(doc: Any, where: str = RUN_FILE) -> Tuple[Optional[dict], List[Transcript]]:
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise RunFileError(f"{where} is not an {FORMAT} run file")
    agent = doc.get("agent") or {}
    trials = doc.get("trials")
    if not isinstance(trials, list):
        raise RunFileError(f"{where} has no 'trials' list")
    out: List[Transcript] = []
    for i, raw in enumerate(trials):
        if not isinstance(raw, dict):
            raise RunFileError(f"{where}: trial {i} is not an object")
        rec = dict(raw)
        for key in _RUN_LEVEL:
            if key not in rec and agent.get(key) is not None:
                rec[key] = agent[key]
        try:
            out.append(Transcript.model_validate(rec))
        except ValueError as e:
            raise RunFileError(f"{where}: trial {i} ({raw.get('trial_id', '?')}) is not valid: {e}") from None
    return doc.get("manifest"), out


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def write_run_file(path: Path, manifest: Optional[dict], transcripts: Sequence[Transcript]) -> None:
    """Write ``path`` atomically (temp file, then rename), so a reader never sees half a file."""
    doc = build_run_document(manifest, transcripts)
    text = json.dumps(doc, indent=1, ensure_ascii=False)
    text.encode("utf-8")  # a lone surrogate raises here, before anything is written
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_run_file(path: Path) -> Tuple[Optional[dict], List[Transcript]]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise RunFileError(f"cannot read {path}: {type(e).__name__}") from None
    except ValueError:
        raise RunFileError(f"{path} is not valid JSON") from None
    return transcripts_from_document(doc, str(path))


def read_journal(run_dir: Path) -> Tuple[Optional[dict], List[Transcript]]:
    """``(manifest or None, transcripts)`` from ``transcripts/*.json`` and ``manifest.json`` (the layout while a run is going,
    after a crash, and for runs made before ``run.json`` existed)."""
    tdir = Path(run_dir) / JOURNAL_DIR
    if not tdir.is_dir():
        raise RunFileError(f"{run_dir} has no {RUN_FILE} and no {JOURNAL_DIR}/ directory")
    out: List[Transcript] = []
    for p in sorted(tdir.glob("*.json")):
        try:
            out.append(Transcript.model_validate_json(p.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise RunFileError(f"Cannot read transcript {p}: {e}") from None
    manifest = None
    mpath = Path(run_dir) / MANIFEST_FILE
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
    return manifest, out


def load_run(run_dir: Path) -> Tuple[Optional[dict], List[Transcript], str]:
    """``(manifest, transcripts, source)`` where source is ``"run.json"`` or ``"journal"``. ``run.json`` wins when both exist."""
    run_dir = Path(run_dir)
    rf = run_dir / RUN_FILE
    if rf.is_file():
        manifest, trs = read_run_file(rf)
        return manifest, trs, RUN_FILE
    manifest, trs = read_journal(run_dir)
    return manifest, trs, "journal"


def assemble_run_file(run_dir: Path) -> Path:
    """Assemble ``run.json`` from the journal, check it by reading it back, then remove the journal. Returns the path.
    On any problem nothing is removed and ``RunFileError`` is raised: the journal stays the record of the run."""
    run_dir = Path(run_dir)
    manifest, trs = read_journal(run_dir)
    if not trs:
        raise RunFileError(f"{run_dir} has no transcripts to assemble")
    path = run_dir / RUN_FILE
    try:
        write_run_file(path, manifest, trs)
    except (OSError, ValueError) as e:
        raise RunFileError(f"cannot write {path}: {type(e).__name__}") from None
    _, back = read_run_file(path)
    want = sorted(t.model_dump_json() for t in trs)
    if sorted(t.model_dump_json() for t in back) != want:
        path.unlink(missing_ok=True)
        raise RunFileError(f"{path} did not read back identical to the journal; the journal was kept")
    remove_journal(run_dir)
    return path


def remove_journal(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    tdir = run_dir / JOURNAL_DIR
    if tdir.is_dir():
        for p in tdir.glob("*.json"):
            p.unlink(missing_ok=True)
        try:
            tdir.rmdir()
        except OSError:
            pass  # something else is in there: leave it
    (run_dir / MANIFEST_FILE).unlink(missing_ok=True)
