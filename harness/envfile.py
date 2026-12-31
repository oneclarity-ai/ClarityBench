"""Read ONLY named variables from an env file.

The harness never sources or loads an env file wholesale: ``.env`` may hold credentials for real services, and each
phase of a run may see only its own variables. The agent phase reads ``AGENT_MODEL_VARS`` from ``.env.agent``; the
grading phase reads ``JUDGE_VARS`` from ``.env``. Values are never printed or returned for names that were not asked for.

This is the one reader in the repo: ``integrations.crew.env`` re-exports it rather than keeping a copy (a test checks that).
Semantics: blank lines and ``#`` comments are skipped, lines without ``=`` are skipped, an
``export `` prefix is accepted, the value is stripped and then stripped of surrounding quote characters, and an empty
value counts as absent. One deliberate difference: the file is read as ``utf-8-sig``, so a byte-order mark (Notepad and
some editors add one) does not silently turn the first variable's name into ``\\ufeffNAME``. A file that cannot be read or
decoded raises ``EnvFileError`` naming the file only, never any of its content.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

# For the LLM judge only (the grading phase).
JUDGE_VARS = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")
# For the model clients of ``--model <provider>:<model>`` only (the run phase, from ``.env.agent``).
AGENT_MODEL_VARS = frozenset({"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_AUTH",
                              "OPENAI_API_VERSION"})  # the last two: Azure OpenAI (api-key header, ?api-version=)
# For ``--http-agent URL`` only (the run phase, from ``.env.agent``): the bearer token the agent's owner gave us.
AGENT_HTTP_VARS = frozenset({"HTTP_AGENT_TOKEN"})


class EnvFileError(ValueError):
    """An env file could not be read or decoded. The message names the file and the kind of problem, never content."""


def read_allowlisted(path: Path | str, names: Iterable[str]) -> Dict[str, str]:
    """Only the named, non-empty variables from an env file. Everything else in the file is ignored and not kept."""
    allowed = set(names)
    out: Dict[str, str] = {}
    p = Path(path)
    if not allowed or not p.is_file():
        return out
    try:
        text = p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise EnvFileError(f"cannot read env file {p}: it is not valid UTF-8") from None
    except OSError as e:
        raise EnvFileError(f"cannot read env file {p}: {type(e).__name__}") from None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export "):].strip()
        if name not in allowed:
            continue
        value = value.strip().strip("'\"")
        if value:
            out[name] = value
    return out
