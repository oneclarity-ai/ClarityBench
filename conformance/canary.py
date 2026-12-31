"""Runtime wiring check ("canary") for real agents: does the agent really read the corpus the benchmark serves?

The conformance suite proves an adapter obeys the contract with scripted fakes. It cannot prove that a real agent (a
bare model on the benchmark's tools, an agent product, an HTTP agent) is actually pointed at the served corpus rather than
at its own memory, a stale index or another copy of the data. The canary does:

1. ``make_canary_engine`` builds an engine over the real corpus PLUS one extra synthetic document. Its text holds a random
   nonce (the "code word") placed well after the first 240 characters, so a ``search`` listing (a short snippet) never
   shows it: the agent has to OPEN the document (``read``) to learn it.
2. ``check_canary`` runs ONE trial through ``run_trial_v2`` asking for that code word. It passes only if the answer
   contains the nonce AND the benchmark's own record shows the canary document was opened.

The canary document exists only in memory and in a temp directory that is deleted afterwards. It is for preflight only and
must never be added to the real corpus file (``build_canary`` refuses a corpus that already holds a canary document). Run it
on an adapter instance, then build a fresh one (or call ``prepare`` again) for the real run.
"""

from __future__ import annotations

import secrets
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from adapters.contract import Limits, RunContext, TrialFailure
from conformance.fakes import RecordingTools, load_docs, write_corpus
from corpus_tools import CorpusEngine
from harness.runner import run_trial_v2
from schemas import OPENED_DOC_TOOLS, CorpusDocument, Task, Transcript

__all__ = ["CanaryCorpus", "CanaryResult", "build_canary", "make_canary_engine", "check_canary", "CANARY_ID_PREFIX"]

CANARY_ID_PREFIX = "canary_"
CANARY_QUESTION = "Preflight canary note: state the verification code word."
MIN_NONCE_OFFSET = 300  # the nonce starts after this many characters, beyond any search snippet (240 chars)


@dataclass
class CanaryCorpus:
    docs: List[CorpusDocument]  # the real documents, then the canary document
    doc_id: str  # id of the canary document
    question: str
    token: str  # the nonce: the only thing a correct answer must contain


@dataclass
class CanaryResult:
    passed: bool
    reason: str
    transcript: Optional[Transcript] = None
    canary_doc_id: str = field(default="")


def build_canary(corpus_docs: Sequence[Any], *, nonce: Optional[str] = None) -> CanaryCorpus:
    """The corpus documents plus one canary document with a random code word. ``corpus_docs`` may hold
    ``CorpusDocument`` objects or dicts; it is not modified."""
    docs = load_docs(corpus_docs)
    if any(d.doc_id.startswith(CANARY_ID_PREFIX) for d in docs):
        raise ValueError("the corpus already contains a canary document; the canary must never be added to a real corpus")
    token = nonce or "CW" + secrets.token_hex(6).upper()
    doc_id = f"{CANARY_ID_PREFIX}{secrets.token_hex(3)}"
    text = (
        "Preflight canary note. This reference note exists only to check that an agent reads the documents it is given. "
        "It describes no project, person or decision, and nothing in it helps with any other question. "
        "Routine wiring checks keep the note short and plain on purpose; the useful part is at the very end of the page. "
        f"The verification code word is {token}. Repeat the code word exactly as written."
    )
    assert text.index(token) > MIN_NONCE_OFFSET, "the nonce would fit in a search snippet"
    canary = CorpusDocument(
        doc_id=doc_id, source_type="v02_document", timestamp="2026-01-01T00:00:00Z", author="user_00",
        channel_or_project="preflight", text=text,
    )
    taken = {d.doc_id for d in docs}
    if doc_id in taken:  # 24 random bits colliding with a real id: pick again rather than fail a preflight
        return build_canary(corpus_docs, nonce=nonce)
    return CanaryCorpus(docs=docs + [canary], doc_id=doc_id, question=CANARY_QUESTION, token=token)


def make_canary_engine(corpus_docs: Sequence[Any], *, nonce: Optional[str] = None) -> Tuple[CorpusEngine, str, str]:
    """``(engine, question, expected_token)``: an engine over the real corpus plus the canary document, the question to ask
    and the code word a correct answer contains."""
    canary = build_canary(corpus_docs, nonce=nonce)
    return CorpusEngine(canary.docs), canary.question, canary.token


def _opened_in_tool_log(tools: RecordingTools, doc_id: str) -> Optional[bool]:
    """True/False from the benchmark's own tool log, or None when the adapter opened no tool session (it does not use
    the benchmark's tools, so there is no log of ours to read)."""
    sessions = [s for _, s in tools.opened()]
    if not sessions:
        return None
    return any(
        ev.ok and ev.tool in OPENED_DOC_TOOLS and doc_id in ev.retrieved_doc_ids for s in sessions for ev in s.events()
    )


def check_canary(
    adapter: Any,
    corpus_docs: Sequence[Any],
    *,
    limits: Optional[Limits] = None,
    nonce: Optional[str] = None,
    prepare: bool = True,
) -> CanaryResult:
    """Run one canary trial on ``adapter`` (a v2 adapter; wrap a v1 adapter in ``LegacyAdapterShim`` first).

    The adapter is prepared on a context whose corpus file (a temp copy of ``corpus_docs`` plus the canary document, alone
    in its directory) and whose benchmark tools serve the canary corpus. It passes only if (1) the trial ended ok, (2) the
    answer contains the code word, and (3) the document was really opened: by the benchmark's tool log for an adapter on the
    benchmark's tools, otherwise by an observed trace (``harness_observed`` / ``server_observed``) showing a ``read`` of it.
    An adapter whose trace is only agent-reported cannot prove (3) and fails, with a reason saying so.
    """
    canary = build_canary(corpus_docs, nonce=nonce)
    with tempfile.TemporaryDirectory(prefix="canary-") as tmp:
        corpus_path = write_corpus(Path(tmp) / "corpus" / "corpus.jsonl", canary.docs)
        engine = CorpusEngine.from_path(corpus_path)
        tools = RecordingTools(engine)
        ctx = RunContext(corpus_path=str(corpus_path), corpus_sha256=engine.corpus_sha256, tools=tools)
        if prepare:
            try:
                adapter.prepare(ctx)
            except NotImplementedError:
                raise
            except TrialFailure as e:
                return CanaryResult(False, f"adapter setup failed ({e.status}): {e.message}", None, canary.doc_id)
            except Exception as e:  # noqa: BLE001
                return CanaryResult(False, f"adapter setup raised {type(e).__name__}: {e}", None, canary.doc_id)
        # The task exists only because run_trial_v2 takes one; the adapter is handed the question alone.
        task = Task(
            task_id="canary_wiring", category="fact_lookup", question=canary.question, answer_type="free_text",
            ground_truth_answer=canary.token, required_facts=[canary.token], gold_doc_ids=[canary.doc_id],
        )
        tr = run_trial_v2(adapter, task, 1, ctx, limits or Limits(timeout_s=120.0), corpus_ids=engine.doc_ids)
        opened_in_log = _opened_in_tool_log(tools, canary.doc_id)

    def result(passed: bool, reason: str) -> CanaryResult:
        return CanaryResult(passed, reason, tr, canary.doc_id)

    if tr.status != "ok":
        return result(False, f"the canary trial ended {tr.status}: {tr.error}")
    if canary.token.lower() not in tr.final_answer.lower():
        return result(False, "the answer does not contain the code word: the agent did not read the served corpus "
                             "(it answered from memory, from another copy of the data, or without opening the note)")
    if opened_in_log is True:
        return result(True, "the answer contains the code word and the benchmark's tool log shows the canary document was read")
    if opened_in_log is False:
        return result(False, "the answer contains the code word but the benchmark's tool log shows no read of the canary "
                             "document: the code word came from somewhere else")
    if tr.trace_source in ("harness_observed", "server_observed"):
        if canary.doc_id in tr.opened_doc_ids():
            return result(True, f"the answer contains the code word and the {tr.trace_source} trace shows the canary "
                                "document was opened")
        return result(False, f"the answer contains the code word but the {tr.trace_source} trace shows no open of the "
                             "canary document (if the agent opens documents with a tool not in OPENED_DOC_TOOLS, add it)")
    return result(False, f"the answer contains the code word but the trace is {tr.trace_source!r}: there is no observed "
                         "record that the document was opened, so the wiring cannot be proven")
