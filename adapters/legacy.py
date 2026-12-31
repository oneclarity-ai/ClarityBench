"""``LegacyAdapterShim``: run a v1 adapter (``adapters/base.py``: ``run(question, corpus_ref) -> AdapterResult``) under
the v2 harness. The Crew adapter works through this shim unchanged.

What the shim guarantees (so old and new results stay comparable):

* the v1 adapter is called with the QUESTION ONLY (no format hint, no tools), exactly as the old harness did;
* the steps it returns are replayed into the recorder as they are, and its ``metrics`` become ``rec.metrics_override``,
  so ``n_turns``, ``n_toolcalls``, ``tokens`` and ``latency_ms`` are what the v1 adapter reported, except that
  ``tokens == 0`` (what Crew reports when it has no usage) is read as "not reported" (None, usage_source "unreported");
* its ``cited_doc_ids`` are handed on as ``cited_refs`` (already resolved by the v1 adapter; the harness keeps the ones
  that are corpus doc ids);
* hiding documents: a v1 adapter that sets ``supports_hiding`` gets the trial's hidden document ids as the keyword
  ``hidden_doc_ids`` (only for a trial that has some), handed over by the harness through ``set_hidden`` and never part of the
  trial spec the agent sees; one that does not is refused tasks with hidden documents before any run (run_eval);
* an exception from ``run`` propagates, so the harness records the trial as crashed (a v1 adapter cannot keep partial
  steps, because it only returns them on success).
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence

from adapters.contract import AgentOutput, RunContext, SystemCard, TrialFailure, TrialRecorder, TrialSpec

_STEP_FIELDS = ("type", "tool", "args", "retrieved_doc_ids", "content", "duration_ms", "result_text")


class LegacyAdapterShim:
    needs_tools = False

    def __init__(
        self,
        v1_adapter: Any,
        *,
        trace_source: str = "agent_reported",
        timeout_s: Optional[float] = None,
        tool_profile: Optional[str] = None,
    ) -> None:
        """``trace_source``: where the v1 adapter's steps come from ("server_observed" for Crew, whose steps are the mock
        Atlas's call log). ``timeout_s``: the v1 adapter's own per-trial timeout, recorded in the card for information
        (the harness enforces its own limit separately). ``tool_profile``: overrides the card's tool profile."""
        self.v1 = v1_adapter
        self.trace_source = trace_source
        self.timeout_s = timeout_s
        self._tool_profile = tool_profile
        self._corpus_path: Optional[str] = None
        self._hidden: Dict[str, List[str]] = {}
        self._hidden_lock = threading.Lock()

    @property
    def tool_call_cap(self) -> Optional[int]:
        """The shared tool-call cap the wrapped product enforces on its own tool layer (Crew's mock Atlas), None if none or unknown."""
        return getattr(self.v1, "tool_call_cap", None)

    @property
    def atlas_layer(self):
        """The Atlas-like layer the wrapped product serves ({"version", "sha256"}), None if none or unknown."""
        return getattr(self.v1, "atlas_layer", None)

    @property
    def supports_hiding(self) -> bool:
        return bool(getattr(self.v1, "supports_hiding", False))

    def set_hidden(self, trial_id: str, doc_ids: Sequence[str]) -> None:
        """Called by the harness before a trial whose task hides documents (never by the agent)."""
        with self._hidden_lock:
            self._hidden[trial_id] = list(doc_ids)

    # passthroughs, so code that still talks about v1 attributes keeps working
    @property
    def name(self) -> str:
        return self.v1.name

    @property
    def model_version(self) -> str:
        return self.v1.model_version

    def card(self) -> SystemCard:
        params = {} if self.timeout_s is None else {"v1_adapter_timeout_s": self.timeout_s}
        return SystemCard(
            name=self.v1.name,
            version=self.v1.model_version,
            kind="agent_product",
            tool_profile=self._tool_profile or getattr(self.v1, "tool_profile", "legacy"),
            has_own_memory=False,
            params=params,
        )

    def prepare(self, ctx: RunContext) -> None:
        self._corpus_path = ctx.corpus_path

    def run(self, spec: TrialSpec, rec: TrialRecorder) -> AgentOutput:
        if self._corpus_path is None:
            raise RuntimeError("LegacyAdapterShim.prepare(ctx) must be called before run()")
        with self._hidden_lock:
            hidden = self._hidden.pop(spec.trial_id, None)
        if hidden:
            if not self.supports_hiding:
                raise RuntimeError("this trial hides documents but the adapter cannot enforce that")
            result = self.v1.run(spec.question, self._corpus_path, hidden_doc_ids=hidden)
        else:
            result = self.v1.run(spec.question, self._corpus_path)  # the question only: Crew's input stays as in run 1
        partial = getattr(result, "transcript", None) or {}
        for s in partial.get("steps") or []:
            if hasattr(s, "model_dump"):
                s = s.model_dump()
            rec.step(**{k: s[k] for k in _STEP_FIELDS if k in s and (k != "type" or s[k] is not None)})
        metrics = dict(partial.get("metrics") or {})
        if metrics.get("tokens") == 0 and not isinstance(metrics["tokens"], bool):
            # v1 adapters used 0 for "nothing reported" (the Crew adapter now returns None itself), and a real model
            # call never uses 0 tokens: treat 0 as unreported, which the transcript records as None / "unreported".
            del metrics["tokens"]
        rec.metrics_override.update(metrics)
        # The shared token cap. A bare model is stopped by its tool loop the moment its running total passes the cap; a wrapped product
        # only reports its usage at the end, so the same rule is applied to the reported total: over the cap is a budget_exceeded trial
        # (steps and tokens kept, no answer), exactly as for the HTTP-agent path and the bare-model loop. Equal for every system.
        cap, tokens = spec.limits.max_total_tokens, metrics.get("tokens")
        if cap is not None and isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > cap:
            raise TrialFailure("budget_exceeded", f"the product reported {tokens} tokens, over the limit of {cap}")
        return AgentOutput(final_answer=result.final_answer, cited_refs=list(result.cited_doc_ids or []))

    def close(self) -> None:
        close = getattr(self.v1, "close", None)
        if callable(close):
            close()
