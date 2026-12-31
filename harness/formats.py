"""Answer-format hints derived from ``Task.answer_type``.

The hint is a short, neutral instruction that adapters may append to the question. It never reveals the answer, the
category, the scope or whether the task is answerable. ``free_text`` gets none.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

_HINTS = {
    "entity_id": "State the single identifier or name that answers the question.",
    "boolean": "Begin your answer with Yes or No.",
    "int": "State the final answer as a single whole number.",
}


def format_hint(answer_type: str) -> Optional[str]:
    """The format instruction for ``answer_type``, or None (``free_text`` and anything unknown)."""
    return _HINTS.get(answer_type)


# --------------------------------------------------------------------------- #
# Text safety: a lone surrogate (from a model or a tool) cannot be written as UTF-8 and would abort a run
# --------------------------------------------------------------------------- #
REPLACEMENT = "\ufffd"


def sanitize_text(text: str) -> str:
    """``text`` with every lone surrogate replaced by U+FFFD (the only thing that cannot be encoded as UTF-8)."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return "".join(REPLACEMENT if "\ud800" <= c <= "\udfff" else c for c in text)


def sanitize_obj(obj: Any) -> Tuple[Any, int]:
    """``(clean_copy, n_strings_changed)`` for nested dicts, lists, tuples and strings (dict keys included)."""
    if isinstance(obj, str):
        clean = sanitize_text(obj)
        return clean, int(clean != obj)
    if isinstance(obj, dict):
        out, n = {}, 0
        for k, v in obj.items():
            ck, nk = sanitize_obj(k)
            cv, nv = sanitize_obj(v)
            out[ck] = cv
            n += nk + nv
        return out, n
    if isinstance(obj, (list, tuple)):
        items = [sanitize_obj(v) for v in obj]
        return type(obj)(c for c, _ in items) if isinstance(obj, tuple) else [c for c, _ in items], sum(n for _, n in items)
    return obj, 0
