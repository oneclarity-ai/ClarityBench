# Writing an adapter

An adapter is a small class that lets the benchmark ask your system one question and collect the answer. This page shows
the smallest one that works, how to prove it follows the rules, and how results are graded. Design: `adapters/adapter_architecture.md`;
exact types: `adapters/contract.py`.

## The three kinds of system

| Kind | What you write | Where to look |
|---|---|---|
| Bare model (Claude, GPT, an open model) | a `ModelClient` (one model call in, one `ModelTurn` out). `ToolLoopAgent` runs the loop over the benchmark's `search` and `read` tools | `adapters/tool_loop.py`, `adapters/model_clients/` |
| Agent product with its own tools and memory | an adapter that drives the product. An old v1 adapter (`run(question, corpus_ref)`) works as is through `LegacyAdapterShim` | `adapters/legacy.py` (Crew today) |
| An agent that runs as a separate service | an adapter that calls it over HTTP; same contract as any other adapter | `adapters/http_agent.py` |

## The smallest adapter

```python
from adapters.contract import AgentOutput, RunContext, SystemCard, TrialFailure, TrialRecorder, TrialSpec, Usage

class MyAdapter:
    needs_tools = True                 # True: spec.tools is the benchmark's search/read for this trial
    trace_source = "harness_observed"  # a claim; the harness keeps it only if your steps match its own tool log

    def __init__(self, backend):
        self.backend = backend

    def card(self) -> SystemCard:      # what was evaluated; the same every time it is called
        return SystemCard(name="my-agent", version="2026-12", kind="model", tools=["search", "read"])

    def prepare(self, ctx: RunContext) -> None:   # once per run, may be called again; if you cannot run,
        pass                                      # raise TrialFailure("setup_error", "why")

    def run(self, spec: TrialSpec, rec: TrialRecorder) -> AgentOutput:
        for _ in range(10):
            if rec.frozen or rec.expired():       # the harness gave up: stop at once
                raise TrialFailure("timeout", "deadline passed")
            reply = self.backend.ask(spec.question)
            rec.model_turns += 1
            rec.add_usage(Usage(input_tokens=reply.tokens_in, output_tokens=reply.tokens_out), "provider")
            hits = spec.tools.call("search", {"query": reply.query})
            rec.step(tool="search", args={"query": reply.query}, retrieved_doc_ids=hits.retrieved_doc_ids)
            if reply.final:
                return AgentOutput(final_answer=reply.final, cited_refs=reply.doc_ids)
        raise TrialFailure("budget_exceeded", "no answer after 10 turns")

    def close(self) -> None: ...       # may be called twice, or without prepare()
```

## Prove it with the conformance suite

Subclass the mixin, say what your adapter is, and return an adapter for each scenario:

```python
import unittest
from conformance.suite import ConformanceMixin

class TestMyAdapter(ConformanceMixin, unittest.TestCase):
    expects_tools = True              # uses the benchmark's tools
    # supports_limits = True         # add once run() enforces spec.limits.max_turns / max_total_tokens
    def make_adapter(self, scenario): # a NEW adapter; its backend behaves as `scenario` says
        if scenario == "refuse":
            raise unittest.SkipTest("scenario not applicable: my backend cannot refuse")
        return MyAdapter(MyFakeBackend(scenario, release=self.release))  # "hang": block on self.release
```

Put it in your own test file and run it with `python3 -m unittest your_test_file -v`. Scenarios: `ok`, `uses_tools`, `crash`, `hang`, `garbage`, `empty_answer`,
`usage_missing`, `disconnect`, `refuse`, `turn_cap`, `token_cap`. Skip those that cannot apply and say why.
`crash`, `disconnect` and `hang` should happen after the adapter has recorded at least one step. Optional attributes
(`expected_trace_source`, `keeps_partial_steps`, `empty_answer_may_be_ok`, ...) are documented in `conformance/suite.py`.
Scripted fakes: `conformance/fakes.py`. A working agent to practise on is `examples/reference_http_agent/` (an agent behind the HTTP contract).

Every check runs through `run_trial_v2` against a real corpus engine, with no network and no model calls. The suite fails on
broken adapters (it was checked against deliberately broken ones).

## Check the wiring of a real agent (the canary)

The suite uses fakes, so it cannot tell whether your real agent reads the corpus we serve. Before a real run:

```python
from conformance.canary import check_canary
res = check_canary(adapter, corpus_docs)   # corpus_docs: the real documents; one synthetic note is added in memory
print(res.passed, res.reason)
```

It asks for a random code word that exists only in that note. It passes only if the answer has the code word and the
benchmark's record shows the note was opened. The note is never written to the real corpus.

## Do

- Stream every step into `rec.step(...)` and every model call into `rec.add_usage(...)` as it happens, so a crash or a
  timeout keeps the partial transcript.
- Report usage as `None` (leave the `Usage` field out) when the system does not tell you. Never write 0 for unknown.
- Raise `TrialFailure(status, message)` for an expected bad end: `timeout`, `refused`, `budget_exceeded`.
- Stop when `rec.frozen` or `rec.expired()`; honour `spec.limits` (turns, tokens) if you can.
- Use only `spec.tools` for retrieval, and only the tools you list in `card().tools`.
- Give each trial its own state; the same adapter instance runs many trials, and two instances may run in parallel.
- Keep secrets in constructor arguments, never in errors, steps, the card or the manifest.

## Don't

- Don't read `.env`, `.private/`, `data/tasks.jsonl` or any file next to the corpus; the corpus path is a private copy.
- Don't look for gold: `TrialSpec` has no gold ids, answer, category, scope or abstention flag; nothing else may supply them.
- Don't open your own tool session; calls outside `spec.tools` are missing from the benchmark's record.
- Don't invent citations. Cite the ids you actually retrieved; ids that are not corpus documents are dropped.
- Don't swallow errors into an "ok" trial with an empty answer, and don't raise `NotImplementedError` (it is read as
  "adapter not written" and aborts the run).

## How results are graded

1. Every trial ends with a status: `ok`, `timeout`, `crashed`, `refused`, `budget_exceeded` or `setup_error`. Anything
   but `ok` is a failed trial; it counts in the denominator and is never dropped.
2. For `ok` trials the deterministic grader checks the answer format (an empty answer fails), the token and latency
   budgets (unreported tokens are not a violation; a note says the budget was not enforced) and reports citation recall and
   precision against the gold documents.
3. Retrieval recall (did the agent open the gold documents) is scored only when `trace_source` is `harness_observed` or
   `server_observed`. An agent-reported trace is flagged and not scored. The trace is earned: the harness downgrades a
   claim its own tool log does not support.
4. If the LLM judge is on, it scores fact coverage, grounding and abstention. A trial passes when the format is valid, the
   budget holds and (with the judge) the facts are covered and grounded.
