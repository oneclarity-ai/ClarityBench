# Adapter architecture (contract v2)

Status: **phase 1 built and verified** (2026-12-18, Session 1): contract, corpus tools, tool loop with Anthropic / OpenAI-compatible clients (mocked HTTP only), harness runner with run/grade split, legacy shim. Not done yet: moving Crew-specific code into its own package, the adapter conformance suite, the HTTP contract for external agents, the submission bundle, and any live run of a bare LLM. The component tables below are the original build brief. Decisions by the user: own core (Inspect/ATIF export later), own thin model
clients (no LiteLLM), a small own HTTP contract shaped like a subset of A2A (later). No live runs of bare LLMs until the end.

## Idea
The benchmark owns the corpus and its search/read tools. Every system reaches the corpus through them, so the benchmark's own
tool log is the authoritative record of what was retrieved. Three kinds of system plug in:

| Kind | How | Status |
|---|---|---|
| Raw LLM (Claude, GPT, open models) | `ToolLoopAgent` runs the tool loop through a provider-neutral `ModelClient` | built, not run live |
| Agent product (Crew, others) | an adapter drives the product; legacy v1 adapters work through `LegacyAdapterShim` | shim built; Crew still a v1 adapter |
| Other organisations | a submission bundle (questions + corpus + tool package), graded by us | later |

Shared vocabulary lives in `adapters/contract.py` (**read it first**) and `schemas.py` (`Status`, `TraceSource`, `UsageSource`,
the new optional `Transcript`/`Metrics`/`DeterministicGrade`/`TrialScore` fields). Neither file may be edited by the
component builders; ask for a change in your report instead.

## Components, owners and files
Each component has exactly one owner. Do not edit files you do not own. New test files are named below.

*(This section is the original build plan. The test files it names, and `logs.md`, `work.md` and `data.md`, are not part of the public repository.)*

| Component | Owns (create/edit) | Does NOT touch |
|---|---|---|
| A. Corpus tools | `corpus_tools/` (new package), `tests/test_corpus_tools.py` | everything else |
| B. Tool loop + model clients | `adapters/tool_loop.py`, `adapters/prompts.py`, `adapters/model_clients/` (new package), `tests/test_tool_loop.py`, `tests/test_model_clients.py` | everything else |
| C. Harness | `run_eval.py`, `harness/` (new package), `adapters/legacy.py`, `adapters/registry.py`, `tests/test_aggregate.py`, `tests/test_runner.py`, `tests/test_run_phases.py`, `tests/test_legacy_shim.py`, `tests/test_citations.py`, `.gitignore`, `.env.example` | `grading/`, `schemas.py`, `adapters/contract.py`, `integrations/`, `corpus_tools/` |
| D. Graders | `grading/deterministic.py`, `tests/test_graders.py` | everything else |

Never edit: `schemas.py`, `adapters/contract.py`, `adapters/base.py`, `integrations/crew/` (moved there from `adapters/crew_*.py`, `mock_atlas/` and `scripts/*crew*` after the build),
 `grading/llm_judge.py`, `data/`, `.private/`, `results/`, `scripts/`, `README.md`, `logs.md`, `work.md`, `data.md`.

## Interfaces the components code against (names are fixed)
```
corpus_tools.engine.CorpusEngine            # implements contract.CorpusTools
    CorpusEngine.from_path(corpus_path: str | Path) -> CorpusEngine
    CorpusEngine(docs: list[schemas.CorpusDocument])
    .corpus_sha256 / .spec_sha256 / .specs() -> [ToolSpec(search), ToolSpec(read)] / .open_session(trial_id) -> ToolSession
corpus_tools.specs.to_anthropic_tools(specs) -> list[dict]      # Anthropic Messages "tools" format
corpus_tools.specs.to_openai_tools(specs)    -> list[dict]      # OpenAI chat-completions "tools" format

adapters.model_clients.base:
    SamplingParams(temperature: float|None=None, max_output_tokens: int=4096, reasoning_effort: str|None=None, extra: dict={})
    ToolCall(id: str, name: str, args: dict)
    ModelTurn(text: str, tool_calls: list[ToolCall], usage: contract.Usage, stop_reason: str, raw_sha256: str)
    class ModelClient(Protocol): provider: str; model: str;
        complete(messages: list[dict], tools: list[ToolSpec], params: SamplingParams, system: str|None=None) -> ModelTurn
    # neutral message dicts: {"role":"user","content":str} | {"role":"assistant","content":str,"tool_calls":[{"id","name","args"}]}
    #                        | {"role":"tool","tool_call_id":str,"name":str,"content":str,"is_error":bool}
adapters.model_clients.build_model_client(spec: str, env: Mapping[str, str]) -> ModelClient   # "anthropic:<model>" | "openai:<model>"
adapters.tool_loop.ToolLoopAgent(client, *, name: str|None=None, max_turns: int=20, params: SamplingParams|None=None,
                                 system_prompt: str = prompts.SYSTEM_PROMPT_V1)     # implements contract.AgentAdapterV2
    attributes: needs_tools = True; trace_source = "harness_observed"
adapters.prompts.SYSTEM_PROMPT_V1: str ; adapters.prompts.SYSTEM_PROMPT_V1_SHA256: str

harness.runner.run_trial_v2(adapter, task, trial_idx, ctx: RunContext, limits: Limits, *, attempt=1) -> schemas.Transcript
harness.citations.resolve_citations(raw_refs, corpus_ids, retrieved, alias_hook=None) -> (resolved: list[str], notes: list[str])
harness.formats.format_hint(answer_type: str) -> str | None
harness.manifest.build_manifest(...) -> dict
adapters.legacy.LegacyAdapterShim(v1_adapter, *, trace_source="agent_reported")  # wraps adapters.base.AgentAdapter
adapters.registry.load_adapter(spec: str) -> adapter   # builtin names or "pkg.module:Class" or "pkg.module:factory"
```
Adapter attributes the harness reads if present (all optional): `needs_tools: bool` (default False: harness passes
`TrialSpec.tools=None`), `trace_source: TraceSource` (default `"agent_reported"`).

## Rules that apply to everything
1. **No secrets.** Nobody reads `.env`, `.env.*`, `.private/` or prints credential values. Clients take keys as constructor
   arguments; error messages, logs, transcripts and manifests never contain a key or an Authorization header.
2. **No network and no model calls** in tests: use fakes, `httpx.MockTransport` or injected clocks/sleeps. Do not start Crew,
   Hermes, the mock Atlas, or any server. Do not call Azure/Anthropic/OpenAI.
3. **Isolation by construction:** `TrialSpec` never carries gold ids, category, scope, ground truth or the abstention flag.
4. **Never silent zeros:** unreported usage is `None` (`Metrics.tokens is None`), and a trial that did not run to grading is a
   failed trial with a `status`, never dropped and never a bare 0.
5. **Backward compatibility:** old transcripts and scores (e.g. `results/pilot_v2_run1/`) must still load. The legacy Crew
   path must give the same transcripts and deterministic grades as before.
6. Standard library + pydantic + httpx only (all already in `requirements.txt`).
7. Python 3.9-compatible syntax is NOT required; match the repo (it uses `X | Y` annotations with `from __future__ import annotations`).
8. Run tests with `python3 -m unittest discover -s tests -t .` (single module: `python3 -m unittest tests.test_x`). Other
   components are being built at the same time, so a failure in a file you do not own may be transient: report it, do not fix it.
