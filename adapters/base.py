"""The only contract between the Evaluation Harness and a target agent.

Third parties benchmark their own systems by writing one small class that
satisfies ``AgentAdapter``. Failures inside the agent (retries, network errors)
should be handled in the adapter; anything that still escapes is caught by the
harness and recorded as a failed trial.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, runtime_checkable


@dataclass
class AdapterResult:
    final_answer: str
    cited_doc_ids: List[str]
    # Partial transcript. Recognised keys: "steps" (list of Step-shaped dicts) and
    # "metrics" (n_turns, n_toolcalls, tokens, latency_ms). The harness fills in
    # trial/task ids and measures wall-clock latency if the adapter doesn't.
    transcript: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AgentAdapter(Protocol):
    name: str  # e.g. "crew"; recorded as Transcript.agent_target
    model_version: str  # e.g. "crew-v1.4"; recorded as Transcript.model_version

    def run(self, question: str, corpus_ref: str) -> AdapterResult:
        """Execute one trial of the agent against the corpus at ``corpus_ref``.

        ``corpus_ref`` is the path to ``corpus.jsonl``. Standardizes input
        distribution and output telemetry collection.
        """
        ...
