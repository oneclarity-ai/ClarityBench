"""The corpus engine: deterministic lexical ``search`` and ``read`` over one frozen corpus.

Pure Python, no network, no file writes after construction. Everything is computed in ``__init__`` and never mutated
afterwards, so one engine can be shared by any number of threads and concurrent trials. All state that belongs to one
trial lives in the session (``corpus_tools.session``), not here.

Search model (kept simple on purpose, so results are easy to reason about and reproduce):
  * tokens are lowercase runs of letters, digits and underscore, so ``T991`` and ``user_08`` are single tokens; a token
    with underscores (``story_oc_t534``) is additionally indexed by its parts (``story``, ``oc``, ``t534``);
  * a query token matches a document token that STARTS with it (``deploy`` -> ``deployment``); query tokens shorter than
    3 characters must match a whole token (the same rule as the Atlas record search the Crew mock ports);
  * a document's score is the number of distinct query tokens it matches in its text, author, channel/project or
    doc_id; ties are broken by how many of them matched author/channel/doc_id, then by doc_id, so the order is total.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from adapters.contract import ToolResult, ToolSession, ToolSpec
from schemas import CorpusDocument

from .actions import ACK_TEXT, ACTION_TOOL, ARG_NAMES, REQUIRED_ARGS, build_action_spec, call_problem, normalize_meeting
from .session import CorpusToolSession
from .specs import (
    READ_MAX_CHARS, READ_TOOL, SEARCH_DEFAULT_LIMIT, SEARCH_MAX_LIMIT, SEARCH_TOOL, SNIPPET_MAX_CHARS, build_specs,
    spec_sha256,
)

__all__ = ["CorpusEngine", "tokenize", "clamp_limit"]

_TOKEN_RE = re.compile(r"\w+")
_MIN_PREFIX_LEN = 3  # query tokens shorter than this match whole tokens only
_SNIPPET_LEAD = 60  # characters of context kept before the first match
_ELLIPSIS = "..."
_MAX_QUERY_ECHO = 200
_TOOL_NAMES = (SEARCH_TOOL, READ_TOOL)


# --------------------------------------------------------------------------- #
# Tokens
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> List[str]:
    """Lowercase whole tokens in order of appearance (duplicates kept)."""
    return [m.group().lower() for m in _TOKEN_RE.finditer(text)]


def _variants(token: str) -> List[str]:
    """The token itself plus, for ``a_b_c``, its non-empty parts ``a``, ``b``, ``c``."""
    parts = [p for p in token.split("_") if p]
    if len(parts) > 1 or (parts and parts[0] != token):
        return [token] + [p for p in parts if p != token]
    return [token]


def _token_matches(query_token: str, doc_token: str) -> bool:
    if len(query_token) < _MIN_PREFIX_LEN:
        return doc_token == query_token
    return doc_token.startswith(query_token)


def clamp_limit(value: Any, default: int = SEARCH_DEFAULT_LIMIT, maximum: int = SEARCH_MAX_LIMIT) -> int:
    """Coerce a ``limit`` argument to an int in ``1..maximum``. Missing/invalid values give ``default``."""
    if value is None or isinstance(value, bool):
        return default
    try:
        if isinstance(value, str):
            text = value.strip()
            try:
                n = int(text)
            except ValueError:
                n = int(float(text))
        elif isinstance(value, (int, float)):
            n = int(value)
        else:
            return default
    except (ValueError, OverflowError):  # "abc", "nan", "inf", 1e999
        return default
    return max(1, min(maximum, n))


# --------------------------------------------------------------------------- #
# Internal records and index
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Entry:
    doc_id: str
    timestamp: str
    source_type: str
    author_label: str
    channel: str
    text: str


def _one_line(s: str) -> str:
    return " ".join(s.split())


class _Index:
    """Token -> document positions, with a sorted vocabulary for prefix lookups."""

    def __init__(self, token_sets: Iterable[Iterable[str]]) -> None:
        postings: Dict[str, Set[int]] = {}
        for pos, tokens in enumerate(token_sets):
            for t in tokens:
                postings.setdefault(t, set()).add(pos)
        self._postings: Dict[str, FrozenSet[int]] = {t: frozenset(p) for t, p in postings.items()}
        self._vocab: List[str] = sorted(self._postings)

    def lookup(self, query_token: str) -> Set[int]:
        if len(query_token) < _MIN_PREFIX_LEN:
            return set(self._postings.get(query_token, ()))
        out: Set[int] = set()
        i = bisect.bisect_left(self._vocab, query_token)
        while i < len(self._vocab) and self._vocab[i].startswith(query_token):
            out |= self._postings[self._vocab[i]]
            i += 1
        return out


def _canonical_corpus_sha256(docs: Sequence[CorpusDocument]) -> str:
    """Hash for a corpus built from objects (no file bytes to hash): canonical JSONL of the documents in the given order."""
    h = hashlib.sha256()
    for d in docs:
        line = json.dumps(d.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        h.update(line.encode("utf-8", errors="surrogatepass"))
        h.update(b"\n")
    return h.hexdigest()


def _err(message: str) -> ToolResult:
    return ToolResult(text=message, retrieved_doc_ids=[], is_error=True)


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
class CorpusEngine:
    """Implements ``contract.CorpusTools``. Immutable after construction; share it freely."""

    corpus_sha256: str
    spec_sha256: str

    def __init__(
        self,
        docs: Iterable[Union[CorpusDocument, Mapping[str, Any]]],
        *,
        corpus_sha256: Optional[str] = None,
        actions: bool = False,
    ) -> None:
        """``corpus_sha256`` defaults to a hash of the documents' canonical JSONL; ``from_path`` passes the file-bytes hash.
        ``actions``: also offer the ``propose_action`` tool (corpus_tools/actions.py). Off by default, so the tool list and ``spec_sha256`` of
        every existing run are unchanged."""
        parsed: List[CorpusDocument] = [
            d if isinstance(d, CorpusDocument) else CorpusDocument.model_validate(d) for d in docs
        ]
        entries: List[_Entry] = []
        seen: Set[str] = set()
        for d in parsed:
            if d.doc_id in seen:
                raise ValueError(f"duplicate doc_id in corpus: {d.doc_id!r}")
            seen.add(d.doc_id)
            entries.append(
                _Entry(
                    doc_id=d.doc_id,
                    timestamp=d.timestamp,
                    source_type=d.source_type,
                    author_label=d.author_label,
                    channel=d.channel_or_project,
                    text=d.text,
                )
            )
        self._entries: Tuple[_Entry, ...] = tuple(entries)
        self._by_id: Dict[str, _Entry] = {e.doc_id: e for e in entries}
        self._text_index = _Index(_expand_all(tokenize(e.text) for e in entries))
        self._meta_index = _Index(
            _expand_all(tokenize(" ".join((e.doc_id, e.author_label, e.channel))) for e in entries)
        )
        self._specs: Tuple[ToolSpec, ...] = tuple(build_specs()) + ((build_action_spec(),) if actions else ())
        self._actions = bool(actions)
        self.corpus_sha256 = corpus_sha256 or _canonical_corpus_sha256(parsed)
        self.spec_sha256 = spec_sha256(self._specs)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise AttributeError("CorpusEngine is immutable after construction")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("CorpusEngine is immutable after construction")

    @classmethod
    def from_path(cls, path: Union[str, Path], actions: bool = False) -> "CorpusEngine":
        """Load ``corpus.jsonl``. ``corpus_sha256`` is the sha256 of the file's raw bytes (the same definition the Crew
        adapter and the mock Atlas use)."""
        path = Path(path)
        raw = path.read_bytes()
        docs: List[CorpusDocument] = []
        for lineno, line in enumerate(raw.decode("utf-8").split("\n"), start=1):
            if not line.strip():
                continue
            try:
                docs.append(CorpusDocument.model_validate(json.loads(line)))
            except Exception as e:  # json or pydantic
                raise ValueError(f"{path}:{lineno}: {e}") from e
        return cls(docs, corpus_sha256=hashlib.sha256(raw).hexdigest(), actions=actions)

    # -- CorpusTools protocol ---------------------------------------------------
    def specs(self) -> List[ToolSpec]:
        """The tool definitions (a fresh copy each time)."""
        return [ToolSpec(s.name, s.description, copy.deepcopy(s.parameters)) for s in self._specs]

    def open_session(self, trial_id: str, hidden_doc_ids: Iterable[str] = (), max_calls: Optional[int] = None) -> ToolSession:
        """A new independent session for one trial.

        ``hidden_doc_ids``: documents this session's ``search`` and ``read`` act as if they did not exist (see
        ``execute``). An id that is not in the corpus is an error here, so a typo can never leave a document visible.
        ``max_calls``: the shared tool-call cap (corpus_tools/budget.py); None = no cap.
        """
        hidden = frozenset(hidden_doc_ids)
        unknown = sorted(h for h in hidden if h not in self._by_id)
        if unknown:
            raise ValueError(f"cannot hide documents that are not in the corpus: {unknown[:5]}")
        if not hidden:
            return CorpusToolSession(trial_id, self.execute, max_calls=max_calls)
        return CorpusToolSession(trial_id, lambda name, args: self.execute(name, args, hidden=hidden), max_calls=max_calls)

    # -- conveniences -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._entries)

    @property
    def doc_ids(self) -> Tuple[str, ...]:
        """All document ids, in corpus order."""
        return tuple(e.doc_id for e in self._entries)

    def execute(self, name: str, args: Any, hidden: FrozenSet[str] = frozenset()) -> ToolResult:
        """Run one tool call statelessly and WITHOUT logging (sessions wrap this and log). Never raises.

        ``hidden``: ids of documents to treat as absent. Search leaves them out BEFORE ranking and counting (so neither the
        results nor the "N more" line can reveal them) and read answers for them exactly as for an id that is not in the corpus.
        """
        try:
            if name == SEARCH_TOOL:
                return self._search(args, hidden)
            if name == READ_TOOL:
                return self._read(args, hidden)
            if name == ACTION_TOOL and self._actions:
                return self._propose(args)
            names = _TOOL_NAMES + ((ACTION_TOOL,) if self._actions else ())
            return _err(f"Unknown tool {name!r}. Available tools: {', '.join(names)}.")
        except Exception as e:  # defensive: a bug here must not escape into a trial
            return _err(f"Tool {name!r} failed with an internal error ({type(e).__name__}).")

    # -- argument handling ------------------------------------------------------
    @staticmethod
    def _arguments(tool: str, args: Any, allowed: Sequence[str], required: Sequence[str]) -> Union[Dict[str, Any], ToolResult]:
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            return _err(f"Arguments for {tool} must be a JSON object with {_describe(allowed, required)}.")
        unknown = sorted(str(k) for k in args if k not in allowed)
        if unknown:
            return _err(
                f"Unknown argument(s) for {tool}: {', '.join(unknown)}. "
                f"{tool} takes {_describe(allowed, required)}."
            )
        for key in required:
            if key not in args or args[key] is None:
                return _err(f'Missing required argument "{key}" for {tool}. {tool} takes {_describe(allowed, required)}.')
        return dict(args)

    # -- propose_action ---------------------------------------------------------
    def _propose(self, args: Any) -> ToolResult:
        """Records nothing itself (the session log keeps the arguments) and sends nothing. It only rejects a call that cannot be a
        card at all (wrong argument names, unknown kind), so a typo is visible to the model; field problems are for the grader."""
        got = self._arguments(ACTION_TOOL, args, ARG_NAMES, REQUIRED_ARGS)
        if isinstance(got, ToolResult):
            return got
        problem = call_problem(got)
        if problem:
            return _err(f"Cannot prepare this card: {problem}.")
        normalize_meeting(got)  # must not raise on any accepted input
        return ToolResult(ACK_TEXT, [], False)

    # -- search -----------------------------------------------------------------
    def _search(self, args: Any, hidden: FrozenSet[str] = frozenset()) -> ToolResult:
        got = self._arguments(SEARCH_TOOL, args, ("query", "limit"), ("query",))
        if isinstance(got, ToolResult):
            return got
        query = got["query"]
        if not isinstance(query, str):
            return _err('Argument "query" for search must be a string of keywords.')
        qtokens = list(dict.fromkeys(tokenize(query)))  # distinct, in order
        if not qtokens:
            return _err('Argument "query" for search must contain at least one word (letters or digits).')
        limit = clamp_limit(got.get("limit"))

        matched: Dict[int, int] = {}
        meta_matched: Dict[int, int] = {}
        for qt in qtokens:
            in_text = self._text_index.lookup(qt)
            in_meta = self._meta_index.lookup(qt)
            for pos in in_text | in_meta:
                matched[pos] = matched.get(pos, 0) + 1
            for pos in in_meta:
                meta_matched[pos] = meta_matched.get(pos, 0) + 1

        if hidden:
            matched = {pos: n for pos, n in matched.items() if self._entries[pos].doc_id not in hidden}
        ranked = sorted(
            matched,
            key=lambda pos: (-matched[pos], -meta_matched.get(pos, 0), self._entries[pos].doc_id),
        )
        if not ranked:
            return ToolResult(text="No documents match.", retrieved_doc_ids=[], is_error=False)

        shown = ranked[:limit]
        echo = _one_line(query)
        if len(echo) > _MAX_QUERY_ECHO:
            echo = echo[: _MAX_QUERY_ECHO - len(_ELLIPSIS)] + _ELLIPSIS
        lines = [f'{len(shown)} result(s) for "{echo}"']
        ids: List[str] = []
        for pos in shown:
            e = self._entries[pos]
            ids.append(e.doc_id)
            lines.append(
                f"[{e.doc_id}] {e.timestamp[:10]} {e.source_type} | {_one_line(e.author_label)} | "
                f"{_one_line(e.channel)} | {_snippet(e.text, qtokens)}"
            )
        if len(ranked) > len(shown):
            lines.append(
                f"({len(ranked) - len(shown)} more matching document(s) not shown; "
                f"use a more specific query, or a larger limit up to {SEARCH_MAX_LIMIT}.)"
            )
        return ToolResult(text="\n".join(lines), retrieved_doc_ids=ids, is_error=False)

    # -- read -------------------------------------------------------------------
    def _read(self, args: Any, hidden: FrozenSet[str] = frozenset()) -> ToolResult:
        got = self._arguments(READ_TOOL, args, ("doc_id",), ("doc_id",))
        if isinstance(got, ToolResult):
            return got
        raw_id = got["doc_id"]
        if not isinstance(raw_id, str) or not raw_id.strip():
            return _err('Argument "doc_id" for read must be a non-empty string.')
        doc_id = raw_id.strip()
        e = self._by_id.get(doc_id)
        if e is None or doc_id in hidden:
            return _err(f"No document with doc_id {doc_id!r}. Use search to find document ids.")
        body = e.text
        notice = ""
        if len(body) > READ_MAX_CHARS:
            notice = f"\n[truncated: showing the first {READ_MAX_CHARS} of {len(body)} characters]"
            body = body[:READ_MAX_CHARS]
        text = (
            f"doc_id: {e.doc_id}\n"
            f"timestamp: {e.timestamp}\n"
            f"source_type: {e.source_type}\n"
            f"author: {e.author_label}\n"
            f"channel_or_project: {e.channel}\n"
            f"---\n"
            f"{body}{notice}"
        )
        return ToolResult(text=text, retrieved_doc_ids=[e.doc_id], is_error=False)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _expand_all(token_lists: Iterable[List[str]]) -> Iterable[Set[str]]:
    for tokens in token_lists:
        out: Set[str] = set()
        for t in tokens:
            out.update(_variants(t))
        yield out


def _describe(allowed: Sequence[str], required: Sequence[str]) -> str:
    return ", ".join(f'"{k}"' + ("" if k in required else " (optional)") for k in allowed)


def _snippet(text: str, query_tokens: Sequence[str]) -> str:
    """At most SNIPPET_MAX_CHARS characters of whitespace-collapsed text, around the first matching word."""
    flat = _one_line(text)
    n = len(flat)
    if n <= SNIPPET_MAX_CHARS:
        return flat
    pos = 0
    for m in _TOKEN_RE.finditer(flat):
        if any(_token_matches(q, v) for v in _variants(m.group().lower()) for q in query_tokens):
            pos = m.start()
            break
    start = max(0, pos - _SNIPPET_LEAD)
    end = start + SNIPPET_MAX_CHARS
    if end > n:
        end = n
        start = max(0, end - SNIPPET_MAX_CHARS)
    lead = _ELLIPSIS if start > 0 else ""
    tail = _ELLIPSIS if end < n else ""
    return lead + flat[start + len(lead): end - len(tail)] + tail
