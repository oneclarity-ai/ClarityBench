"""``manifest.json``: what a run was, so results can be compared and reproduced. No git needed, no secret values.

Contents: manifest schema version, creation time, Python and platform, SHA-256 of the corpus and tasks files, SHA-256 of
the harness source files that decide what a score means, the system card (what was evaluated) and its hash, the tool
definitions' hash when the benchmark's tools were used, the run arguments, trials, limits and the adapter name.

Paths: stored relative to the repo when the file is under it, otherwise as the bare file name (no home directories).

Secrets: the manifest stores environment variable NAMES only. ``run_args`` is additionally scrubbed of any key that looks
like a credential, as a defence in depth; callers should not pass credentials in the first place.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from harness.formats import sanitize_obj

MANIFEST_SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent

# Source files (relative to the repo root; globs allowed) whose hashes are recorded. Missing ones are skipped.
HARNESS_FILE_PATTERNS = (
    "run_eval.py",
    "schemas.py",
    "adapters/contract.py",
    "adapters/legacy.py",
    "adapters/registry.py",
    "adapters/tool_loop.py",
    "adapters/http_agent.py",
    "adapters/prompts.py",
    "adapters/model_clients/*.py",
    "corpus_tools/*.py",
    "integrations/**/*.py",  # system-specific integrations (Crew adapter, env guard, stack launcher, mock Atlas)
    "grading/*.py",
    "harness/*.py",
)

_SECRET_KEY = re.compile(r"(api[_-]?key|secret|password|passwd|authorization|bearer|credential)", re.IGNORECASE)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def harness_file_hashes(root: Path | str = ROOT) -> Dict[str, str]:
    root = Path(root)
    out: Dict[str, str] = {}
    for pattern in HARNESS_FILE_PATTERNS:
        for p in sorted(root.glob(pattern)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def display_path(path: Path | str, root: Path | str = ROOT) -> str:
    """How a path is recorded: relative to the repo when it is under it, otherwise just the file name, so a manifest
    never carries an absolute (home-directory) path."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return p.name


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return display_path(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items() if not _SECRET_KEY.search(str(k))}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [_jsonable(v) for v in items]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def build_manifest(
    *,
    adapter_name: str,
    card: Any,  # adapters.contract.SystemCard (anything with to_dict() and sha256())
    corpus_path: Path | str,
    tasks_path: Path | str,
    trials: int,
    limits: Any,  # adapters.contract.Limits
    run_args: Optional[Mapping[str, Any]] = None,
    env_names: Optional[Iterable[str]] = None,  # NAMES of the variables that were read, never values
    tools: Any = None,  # a CorpusTools (corpus_sha256, spec_sha256) when the benchmark's tools were used
    n_tasks: Optional[int] = None,
    root: Path | str = ROOT,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "adapter": adapter_name,
        "corpus": {"path": display_path(corpus_path, root), "sha256": sha256_file(corpus_path)},
        "tasks": {"path": display_path(tasks_path, root), "sha256": sha256_file(tasks_path), "n_tasks": n_tasks},
        "harness_files": harness_file_hashes(root),
        "system_card": _jsonable(card.to_dict()),
        "system_card_sha256": card.sha256(),
        "trials": trials,
        "limits": _jsonable(limits),
        "run_args": _jsonable(dict(run_args or {})),
        "env_var_names": sorted(set(env_names or [])),
    }
    if tools is not None:
        manifest["tool_spec_sha256"] = getattr(tools, "spec_sha256", None)
        manifest["tool_corpus_sha256"] = getattr(tools, "corpus_sha256", None)
    elif getattr(card, "tool_spec_sha256", None):
        manifest["tool_spec_sha256"] = card.tool_spec_sha256
    return manifest


def write_manifest(path: Path | str, manifest: Mapping[str, Any]) -> None:
    clean, _ = sanitize_obj(dict(manifest))  # a lone surrogate in any string must not abort the run
    Path(path).write_text(json.dumps(clean, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path | str) -> Optional[Dict[str, Any]]:
    """The manifest at ``path`` or None if there is none (runs from before contract v2 have no manifest)."""
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
