"""Evidence-ablation twins: for an answerable task, the same question with every document that states the answer hidden.

``plan_twins`` decides WHICH documents to hide and says how sure it is. It works from the public corpus and task text only (no
private sidecars), so it is a heuristic: a twin is a *candidate* until the leftover documents have been checked (see
``docs/awesome_evals_review.md``). The twin task is an abstention task whose ``hidden_doc_ids`` the benchmark's tools enforce
(``Task.hidden_doc_ids``).

How it decides, sentence by sentence (matching whole documents on loose word overlap hides far too much):
1. for each required fact (and the gold answer) it finds, in the task's gold documents, the sentence that best covers the fact's
   words: the *evidence sentence*;
2. a document is hidden when it is a gold document, or contains a sentence that is close to an evidence sentence (cosine similarity of
   the two word sets at least ``cover``), or **states the fact in other words** (at least ``contain`` of the fact's weighted key words,
   words the gold documents actually use, occur within one sentence or two neighbouring ones: this catches a long weekly summary that
   mentions the fact in passing, which the cosine rule misses), or is a near copy of a gold document (at least ``overlap`` of its
   5-word runs occur in a gold document).

What the report adds, so a person knows where to look:
* ``residual_sim`` / ``residual_cover``: the closest any REMAINING document sentence comes to an evidence sentence, and the best share of the
  fact's key words any remaining sentence window holds. High means evidence may be left over; ``candidates`` lists the top three
  remaining documents by that share, for a person (or a judge) to read;
* ``facts_unlocated``: facts for which no gold sentence was found (the match is then weaker);
* ``topic_hits``: how many remaining documents still share the question's topic (content words). Fewer than two means the twin is
  trivially empty rather than a near miss.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from corpus_tools.engine import tokenize
from schemas import CorpusDocument, Task

_STOP = frozenset(
    "the a an and or of to in on at for with by from is are was were be been it its this that these those as but not no yes "
    "has have had will would can could should may might do does did into than then so if we you they he she them his her our "
    "their there which who whom what when where why how also about after before over under again only more most some any all "
    "each other such own same too very just per via".split()
)
_NGRAM = 5
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_MIN_SENTENCE_TOKENS = 3
_LOCATE_MIN = 0.4  # a gold sentence must cover at least this share of a fact's words to count as its evidence sentence
VALUE_TYPES = ("boolean", "int", "entity_id")
TWIN_SUFFIX = "_twin"
TWIN_ANSWER = "Not documented: the record does not state this."


def _content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in _STOP and len(t) > 1]


def _ngrams(text: str, n: int = _NGRAM) -> Set[Tuple[str, ...]]:
    toks = tokenize(text)
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _sentences(text: str) -> List[FrozenSet[str]]:
    out: List[FrozenSet[str]] = []
    for part in _SENTENCE_SPLIT.split(text):
        toks = frozenset(_content_tokens(part))
        if len(toks) >= _MIN_SENTENCE_TOKENS:
            out.append(toks)
    return out


def _cosine(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


class _Stats:
    """Per-corpus sentence word sets and 5-word runs."""

    def __init__(self, corpus: Sequence[CorpusDocument]) -> None:
        self.tokens: Dict[str, FrozenSet[str]] = {d.doc_id: frozenset(_content_tokens(d.text)) for d in corpus}
        self.sentences: Dict[str, List[FrozenSet[str]]] = {d.doc_id: _sentences(d.text) for d in corpus}
        self.ngrams: Dict[str, Set[Tuple[str, ...]]] = {d.doc_id: _ngrams(d.text) for d in corpus}
        self.windows: Dict[str, List[FrozenSet[str]]] = {}
        for d in corpus:  # every sentence, and every pair of neighbouring sentences (a fact can span two)
            sents = self.sentences[d.doc_id]
            win: List[FrozenSet[str]] = list(sents)
            win += [sents[i] | sents[i + 1] for i in range(len(sents) - 1)]
            self.windows[d.doc_id] = win
        n = len(self.tokens)
        df: Dict[str, int] = {}
        for toks in self.tokens.values():
            for t in toks:
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

    def key_words(self, fact: str, gold: Sequence[str]) -> FrozenSet[str]:
        """The fact's words that the gold documents themselves use (a writer's paraphrase words that appear nowhere are left out)."""
        in_gold: Set[str] = set().union(*(self.tokens[d] for d in gold)) if gold else set()
        return frozenset(t for t in _content_tokens(fact) if t in in_gold)

    def cover_of(self, doc_id: str, facts: Sequence[FrozenSet[str]]) -> float:
        """Best weighted share of one fact's key words found inside one sentence window of ``doc_id`` (0 to 1)."""
        best = 0.0
        for f in facts:
            total = sum(self._idf.get(t, 0.0) for t in f)
            if total <= 0:
                continue
            for w in self.windows[doc_id]:
                got = sum(self._idf.get(t, 0.0) for t in f & w)
                if got / total > best:
                    best = got / total
        return best

    def evidence_sentence(self, fact: str, gold: Sequence[str]) -> Optional[FrozenSet[str]]:
        """The gold-document sentence that covers the most of the fact's words, if it covers enough of them."""
        ft = frozenset(_content_tokens(fact))
        if len(ft) < 2:
            return None
        best, best_cov = None, 0.0
        for d in gold:
            for sent in self.sentences[d]:
                cov = len(ft & sent) / len(ft)
                if cov > best_cov:
                    best, best_cov = sent, cov
        return best if best_cov >= _LOCATE_MIN else None

    def topic_hits(self, question: str, remaining: Iterable[str]) -> int:
        """How many of ``remaining`` still share the question's topic: they contain at least 40% of its content words (at least one,
        at most three). Stop words do not count, so a question about nothing in the corpus gives 0."""
        q = frozenset(_content_tokens(question))
        if not q:
            return 0
        need = max(1, min(3, math.ceil(0.4 * len(q))))
        return sum(1 for d in remaining if len(q & self.tokens[d]) >= need)

    def closeness(self, doc_id: str, evidence: Sequence[FrozenSet[str]]) -> float:
        """How close the best sentence of ``doc_id`` comes to any evidence sentence (0 to 1)."""
        return max((_cosine(s, e) for s in self.sentences[doc_id] for e in evidence), default=0.0)


def plan_twins(
    corpus: Sequence[CorpusDocument],
    tasks: Iterable[Task],
    *,
    cover: float = 0.5,
    contain: float = 0.5,
    overlap: float = 0.12,
    max_hidden: int = 8,
    risk: float = 0.4,
    risk_cover: float = 0.4,
    min_topic_hits: int = 2,
    include_multi_fact: bool = False,
) -> Tuple[List[Task], List[Dict[str, Any]]]:
    """``(twin tasks, report rows)``. One report row per answerable task (so skipped tasks are explained); twins are made only for
    tasks that are not skipped. Never raises on odd input: a task with nothing to go on is reported as skipped.

    A twin is clean when the question asks for ONE thing: a yes/no, a number or a person (``VALUE_TYPES``), or a free-text question with
    one required fact. A free-text question with several required facts asks for several things, and hiding the evidence of all of
    them is hard to do completely, so a twin could still be partly answerable: those are skipped unless ``include_multi_fact``."""
    corpus = list(corpus)
    stats = _Stats(corpus)
    twins: List[Task] = []
    rows: List[Dict[str, Any]] = []
    for t in tasks:
        if t.should_abstain:
            continue
        facts = [f for f in (list(t.required_facts) + [t.ground_truth_answer]) if f and f.strip()]
        gold = [d for d in t.gold_doc_ids if d in stats.sentences]
        located = [stats.evidence_sentence(f, gold) for f in facts]
        evidence = [e for e in located if e is not None]
        unlocated = sum(1 for e in located if e is None)
        gold_grams: Set[Tuple[str, ...]] = set().union(*(stats.ngrams[d] for d in gold)) if gold else set()
        key_facts = [k for k in (stats.key_words(f, gold) for f in facts) if len(k) >= 2]

        hide: Dict[str, str] = {d: "gold" for d in gold}
        for d in stats.sentences:
            if d in hide:
                continue
            if evidence and stats.closeness(d, evidence) >= cover:
                hide[d] = "states_fact"
            elif key_facts and stats.cover_of(d, key_facts) >= contain:
                hide[d] = "states_fact_reworded"
            elif gold_grams and stats.ngrams[d] and len(stats.ngrams[d] & gold_grams) / len(stats.ngrams[d]) >= overlap:
                hide[d] = "near_copy"

        remaining = [d for d in stats.sentences if d not in hide]
        best_sim, best_doc = 0.0, None
        for d in remaining:
            c = stats.closeness(d, evidence) if evidence else 0.0
            if c > best_sim:
                best_sim, best_doc = c, d
        covers = sorted(((stats.cover_of(d, key_facts) if key_facts else 0.0, d) for d in remaining), reverse=True)[:3]
        best_cover = covers[0][0] if covers else 0.0
        topic_hits = stats.topic_hits(t.question, remaining)

        reasons: List[str] = []
        if not gold:
            reasons.append("no gold document in the corpus")
        if not evidence:
            reasons.append("no evidence sentence found in the gold documents")
        if not include_multi_fact and t.answer_type not in VALUE_TYPES and len(t.required_facts) > 1:
            reasons.append("multi-part question: the twin could still be partly answerable (use include_multi_fact to keep it)")
        if len(hide) > max_hidden:
            reasons.append(f"too broad: {len(hide)} documents would be hidden (limit {max_hidden})")
        row = {
            "task_id": t.task_id, "n_gold": len(gold), "n_hidden": len(hide), "facts": len(facts), "facts_unlocated": unlocated,
            "hidden_by": {k: sorted(d for d, why in hide.items() if why == k)
                          for k in ("gold", "states_fact", "states_fact_reworded", "near_copy")},
            "residual_sim": round(best_sim, 3), "residual_doc": best_doc, "topic_hits": topic_hits,
            "residual_cover": round(best_cover, 3), "candidates": [{"doc_id": d, "cover": round(c, 3)} for c, d in covers],
            "skipped": "; ".join(reasons) or None,
            "flags": [f for f, on in (("leftover_evidence_possible", best_sim >= risk or best_cover >= risk_cover),
                                      ("some_facts_unlocated", unlocated > 0),
                                      ("topic_gone", topic_hits < min_topic_hits)) if on],
        }
        rows.append(row)
        if reasons:
            continue
        twins.append(Task(
            task_id=t.task_id + TWIN_SUFFIX, category="abstention", question=t.question, answer_type=t.answer_type,
            ground_truth_answer=TWIN_ANSWER, should_abstain=True, scope=t.scope, hidden_doc_ids=sorted(hide)))
    return twins, rows


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    made = [r for r in rows if not r["skipped"]]
    return {
        "answerable_tasks": len(rows), "twins": len(made), "skipped": len(rows) - len(made),
        "clean": sum(1 for r in made if not r["flags"]),
        "leftover_evidence_possible": sum(1 for r in made if "leftover_evidence_possible" in r["flags"]),
        "some_facts_unlocated": sum(1 for r in made if "some_facts_unlocated" in r["flags"]),
        "topic_gone": sum(1 for r in made if "topic_gone" in r["flags"]),
    }
