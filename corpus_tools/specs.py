"""Tool definitions for the corpus tools (``search`` and ``read``), their hash, and provider format converters.

The descriptions are written for an LLM and are deliberately neutral: they describe a searchable collection of
documents and say nothing about any evaluation. The numbers quoted in them come from the constants below, so the
behaviour (engine.py) and what the model is told can never drift apart; changing a constant changes ``spec_sha256``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List, Sequence

from adapters.contract import ToolSpec

__all__ = [
    "SEARCH_TOOL", "READ_TOOL", "SEARCH_DEFAULT_LIMIT", "SEARCH_MAX_LIMIT", "READ_MAX_CHARS", "SNIPPET_MAX_CHARS",
    "build_specs", "canonical_json", "spec_sha256", "to_anthropic_tools", "to_openai_tools",
]

SEARCH_TOOL = "search"
READ_TOOL = "read"
SEARCH_DEFAULT_LIMIT = 10
SEARCH_MAX_LIMIT = 20
READ_MAX_CHARS = 20000
SNIPPET_MAX_CHARS = 240


def build_specs() -> List[ToolSpec]:
    """A fresh list of the two tool definitions (callers may mutate it without affecting anyone else)."""
    search = ToolSpec(
        name=SEARCH_TOOL,
        description=(
            "Search the document collection by keywords and return the best-matching documents. "
            "Matching is lexical and case-insensitive: each word of the query matches document words that start "
            "with it (\"deploy\" also finds \"deployment\"; words shorter than 3 characters must match a whole word). "
            "Identifiers such as T991 or user_08 are single words, so search for them exactly as written. "
            "Documents that match more of the query words rank higher; the author, channel/project and document id "
            "also count. "
            f"Returns at most `limit` results (default {SEARCH_DEFAULT_LIMIT}, maximum {SEARCH_MAX_LIMIT}), one per line as: "
            "[doc_id] date source_type | author | channel_or_project | snippet. "
            "The snippet is only a short excerpt, so call `read` with a doc_id to see a whole document before relying "
            "on its details. Prefer a few specific keywords over a full sentence, and try different wording or an "
            "identifier if nothing matches."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords to look for, for example \"schema review sign-off\" or \"T991\".",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Maximum number of results to return, 1 to {SEARCH_MAX_LIMIT}.",
                    "minimum": 1,
                    "maximum": SEARCH_MAX_LIMIT,
                    "default": SEARCH_DEFAULT_LIMIT,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    read = ToolSpec(
        name=READ_TOOL,
        description=(
            "Read one document in full, using the doc_id shown in search results. "
            "Returns the document's metadata (doc_id, timestamp, source_type, author, channel_or_project) followed by "
            f"its complete text (text longer than {READ_MAX_CHARS} characters is cut off, with a notice). "
            "Returns an error if the doc_id does not exist."
        ),
        parameters={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "The document id exactly as shown in a search result, for example \"msg_00482\".",
                },
            },
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    )
    return [search, read]


def canonical_json(obj: Any) -> str:
    """Stable JSON used for hashing: sorted keys, no whitespace, non-ASCII kept as is."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def spec_sha256(specs: Sequence[ToolSpec]) -> str:
    """sha256 of the canonical JSON of the specs (name, description, parameters; order matters)."""
    payload = [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in specs]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def to_anthropic_tools(specs: Sequence[ToolSpec]) -> List[Dict[str, Any]]:
    """Anthropic Messages API ``tools`` list."""
    return [
        {"name": s.name, "description": s.description, "input_schema": copy.deepcopy(s.parameters)} for s in specs
    ]


def to_openai_tools(specs: Sequence[ToolSpec]) -> List[Dict[str, Any]]:
    """OpenAI chat-completions ``tools`` list."""
    return [
        {
            "type": "function",
            "function": {"name": s.name, "description": s.description, "parameters": copy.deepcopy(s.parameters)},
        }
        for s in specs
    ]
