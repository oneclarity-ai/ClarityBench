"""Benchmark-owned corpus tools: ``search`` and ``read`` over a frozen corpus, with a logged per-trial session."""

from .engine import CorpusEngine, clamp_limit, tokenize
from .session import CorpusToolSession, ToolSessionClosed, text_sha256
from .specs import (
    READ_MAX_CHARS, READ_TOOL, SEARCH_DEFAULT_LIMIT, SEARCH_MAX_LIMIT, SEARCH_TOOL, SNIPPET_MAX_CHARS, build_specs,
    canonical_json, spec_sha256, to_anthropic_tools, to_openai_tools,
)

__all__ = [
    "CorpusEngine", "CorpusToolSession", "ToolSessionClosed",
    "build_specs", "spec_sha256", "canonical_json", "to_anthropic_tools", "to_openai_tools",
    "clamp_limit", "tokenize", "text_sha256",
    "SEARCH_TOOL", "READ_TOOL", "SEARCH_DEFAULT_LIMIT", "SEARCH_MAX_LIMIT", "READ_MAX_CHARS", "SNIPPET_MAX_CHARS",
]
