"""Resolve the citation refs an agent gave to corpus doc ids.

Rules (the same policy Crew's adapter has always applied, now shared by every adapter):

* a ref that is a corpus doc id is kept as is, even if the trial never retrieved it (old behaviour; the retrieval
  record is scored separately by ``retrieval_recall``);
* any other ref may be mapped by the adapter's optional ``alias_hook(ref, retrieved)`` which returns candidate doc ids.
  Only candidates that were retrieved in this trial AND exist in the corpus count. Exactly one such candidate maps the
  ref; several make it ambiguous and it stays unmapped;
* everything else is unmapped. An id is never invented, and no credit is given for a record the trial never looked at;
* order of first appearance is kept and duplicates are dropped;
* a ref is first normalised: whitespace, quotes and one pair of surrounding square brackets are stripped;
* every non-exact outcome (normalised, mapped, ambiguous, unmapped, ignored) is described in ``notes`` so nothing an
  agent cited disappears silently.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

AliasHook = Callable[[str, Set[str]], Sequence[str]]


def _strip_quotes(ref: str) -> str:
    return ref.strip().strip("`'\"").strip()


def _normalise(ref: str) -> str:
    """Whitespace and quotes stripped, then ONE pair of surrounding square brackets (``[story_sf_T263]``), then
    whitespace and quotes again. Nothing else is touched."""
    out = _strip_quotes(ref)
    if len(out) >= 2 and out.startswith("[") and out.endswith("]"):
        out = _strip_quotes(out[1:-1])
    return out


def resolve_citations(
    raw_refs: Iterable[Any],
    corpus_ids: Iterable[str],
    retrieved: Iterable[str],
    alias_hook: Optional[AliasHook] = None,
) -> Tuple[List[str], List[str]]:
    """``(resolved_ids, notes)``; see the module docstring for the rules."""
    corpus: Set[str] = set(corpus_ids)
    got: Set[str] = set(retrieved)

    resolved: List[str] = []
    mapped: Dict[str, str] = {}
    ambiguous: Dict[str, List[str]] = {}
    unmapped: List[str] = []
    normalised: Dict[str, str] = {}
    ignored: List[str] = []

    def add(doc_id: str) -> None:
        if doc_id not in resolved:
            resolved.append(doc_id)

    def mark_unmapped(ref: str) -> None:
        if ref not in unmapped:
            unmapped.append(ref)

    for raw in raw_refs:
        if not isinstance(raw, str):
            ignored.append(repr(raw))
            continue
        ref = _normalise(raw)
        if not ref:
            ignored.append(repr(raw))
            continue
        if ref != raw:
            normalised[raw] = ref
        if ref in corpus:
            add(ref)
            continue
        if ref in mapped:  # seen before in this call
            add(mapped[ref])
            continue
        if ref in ambiguous:
            continue
        if alias_hook is None:
            mark_unmapped(ref)
            continue
        try:
            raw_cands = list(alias_hook(ref, set(got)) or [])
        except Exception as e:  # a buggy hook must not fail the trial
            ignored.append(f"{ref!r} (alias hook failed: {type(e).__name__})")
            mark_unmapped(ref)
            continue
        cands: List[str] = []
        for c in raw_cands:
            if isinstance(c, str) and c in got and c in corpus and c not in cands:
                cands.append(c)
        if len(cands) == 1:
            mapped[ref] = cands[0]
            add(cands[0])
        elif cands:
            ambiguous[ref] = sorted(cands)
        else:
            mark_unmapped(ref)

    notes: List[str] = []
    if normalised:
        notes.append(f"citation refs normalised (whitespace, quotes or one pair of square brackets stripped): {normalised}")
    if mapped:
        notes.append(f"citation refs mapped to corpus doc_ids: {mapped}")
    if unmapped:
        notes.append(f"non-corpus citation refs: {unmapped}")
    if ambiguous:
        notes.append(f"ambiguous citation refs, not mapped: {ambiguous}")
    if ignored:
        notes.append(f"citation refs ignored: {ignored}")
    return resolved, notes
