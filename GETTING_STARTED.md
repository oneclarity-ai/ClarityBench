# Getting started: run your model or agent on ClarityBench

The benchmark asks an AI system questions about a company's real work (chat messages, meetings, daily sheets, storylines) and
grades the answers. The documents are masked and shipped in `dataset/`; the questions are in `tasks/`. The system under test works only through two tools the
benchmark provides, `search` and `read`, so every system sees the same documents and every retrieval is logged by the
benchmark itself, not reported by the system.

You do three things: **install**, **point the benchmark at your system** (pick one route below), **grade**.

## 1. Install (2 minutes)

Developed and tested on Python 3.13.

```bash
pip install -r requirements.txt
python3 run_eval.py --validate-only --tasks tasks/set01_reviewed80/tasks.jsonl      # prints "Data OK." when the data files are fine
```


## 2. Point it at your system: pick one route

| Your system | Route | Needs |
|---|---|---|
| A raw model (Claude, GPT, anything OpenAI-compatible) | **A. `--model`** | an API key in `.env.agent` |
| An agent that runs as a web service (yours, on any machine) | **B. `--http-agent`** | serve 3 endpoints; a token in `.env.agent` |
| An agent written in Python | **C. a Python adapter** | a small class and the conformance tests |

Keys for the system under test go in **`.env.agent`** (git-ignored, a separate file from `.env`). The benchmark reads only the
names listed below from it and never sends anything else anywhere.

### Route A: a raw model

```bash
# .env.agent  (only these four names are read)
ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY=...
# OPENAI_BASE_URL=...        # optional: any OpenAI-compatible endpoint
# ANTHROPIC_BASE_URL=...     # optional: a gateway

python3 run_eval.py run --model anthropic:<model-id> --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01 --trials 3
python3 run_eval.py run --model openai:<model-id>    --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01 --trials 3
```

Add `--concurrency N` to run N trials at once (threads, default 1). Cloud models spend their time waiting on the network, so 4 to 8 is
usually fine and cuts a run from hours to minutes; too high a number hits the provider's rate limit (retried, but slower). The same flag
speeds up judging. For Azure OpenAI deployments put `OPENAI_BASE_URL=<endpoint>/openai/deployments/<name>`, `OPENAI_AUTH=api-key` and
`OPENAI_API_VERSION=<version>` in the env file; for Claude on Azure set `ANTHROPIC_BASE_URL` to the `.../anthropic` URL. Use one env file per
system (`--agent-env-file`) when two systems need the same variable names.

The benchmark runs a tool loop: your model gets the question, may call `search` and `read` any number of times (within the
turn and time limits), then submits an answer with citations. Optional: `--temperature`, `--max-output-tokens`,
`--reasoning-effort`, `--max-turns`, `--max-total-tokens`, `--max-tool-calls` (see "Rules every system runs under" in section 5).
**Heads up:** document text is sent to your model provider. A missing key stops the run with a message naming the variable.

**Cheaper Claude runs (`--prompt-caching`).** For `--model anthropic:...` this caches the tools, the system prompt and the growing conversation, so a long tool loop
pays about a tenth of the input price for what it re-sends. It changes cost only: the answers and the token budget are unchanged (cache reads and
writes count as input tokens, as for the other providers) and the system card records it. Measured on two long trials: about 85% of the prompt was
read from the cache and the cost per token fell about 69%. Not available for `openai:` models (those endpoints cache on their own).

**Closed-book check (`--no-tools`).** `run --model ... --no-tools` gives the model no tools and no corpus text: it sees only the question
(nothing from the corpus leaves this machine). It shows how much of the benchmark can be answered without reading anything. Two prompts:
`--no-tools-prompt guess` (default) tells the model to commit to a specific answer even if it must guess, which is the guessability ceiling;
`neutral` keeps the benchmark's own rule (do not guess, say if the information is not available). Results go to
`results/<model>-closedbook-<prompt>_<suite>`, never into the directory of the same model with tools. Read the unanswerable tasks separately:
without documents a correct abstention is expected, so they only show the floor. Citation and retrieval metrics are empty for these runs.

### Route B: an agent behind a web service

Your agent serves `GET /v1/card`, `POST /v1/trials` (a server-sent-event stream) and `DELETE /v1/trials/{id}`, all behind a bearer
token. The full contract is in [adapters/http_agent_contract.md](adapters/http_agent_contract.md); a working example of about 150 lines is
[examples/reference_http_agent/server.py](examples/reference_http_agent/server.py).

```bash
# .env.agent
HTTP_AGENT_TOKEN=<the token your agent expects>

python3 run_eval.py run --http-agent https://your-agent.example.org --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01 --trials 3
```

* By default your agent calls the benchmark's `search` and `read` tools over HTTP (the benchmark gives it a per-trial token and
  a URL in each request). That is what makes the retrieval record trustworthy. The run prints a note naming the host that will
  receive corpus text.
* The tool server listens on `127.0.0.1` unless you say otherwise. **If your agent is not on this machine**, give an address it
  can reach: `--tool-server-host 10.0.0.5` (or tunnel to the local port).
* If your agent must use its own tools and its own copy of the corpus: `--no-bench-tools`. No corpus text then leaves this
  machine, but the benchmark cannot verify what your agent retrieved, so retrieval scores stay empty.
* To refuse serving corpus text to anything not on this machine: `--deny-external-corpus-access`.

Try the route with no model first. This starts a reference agent that answers from the benchmark's tools, then runs 3 tasks
against it:

```bash
python3 -m examples.reference_http_agent.server --mode tools --token demo --port 8765 &   # stop it afterwards: kill %1
echo 'HTTP_AGENT_TOKEN=demo' > /tmp/demo-agent.env          # a throwaway file, so your real .env.agent is untouched
python3 run_eval.py run --http-agent http://127.0.0.1:8765 --agent-env-file /tmp/demo-agent.env \
    --tasks tasks/set01_reviewed80/tasks.jsonl --suite try --trials 1 --limit 3 --output-dir /tmp/bench-try
python3 run_eval.py grade --run-dir /tmp/bench-try --judge none
```

### Route C: a Python agent

Write a class with `card()`, `prepare(ctx)`, `run(spec, rec)` and `close()`, run it with
`--adapter your_package.module:YourAdapter`, and prove it follows the contract with the conformance suite. Both are explained in
[adapters/writing_an_adapter.md](adapters/writing_an_adapter.md). A conformance test is about ten lines per adapter.

## 3. Grade

Running and grading are separate steps, so your agent's key and the judge's key never meet in one process.

```bash
# deterministic checks only (format, citations, retrieval, budgets), no keys needed:
python3 run_eval.py grade --run-dir results/<run-name> --tasks tasks/set01_reviewed80/tasks.jsonl --judge none

# plus the LLM judge (correctness, grounding, abstention). The official judge is Claude Sonnet 5.5 on Azure; credentials are read
# from .env: AZURE_ANTHROPIC_BASE_URL and AZURE_OPENAI_API_KEY (the audit judge, gpt-5-mini, also needs AZURE_OPENAI_ENDPOINT).
# Another judge: --judge-provider azure (an Azure OpenAI deployment) or anthropic (ANTHROPIC_API_KEY).
python3 run_eval.py grade --run-dir results/<run-name> --tasks tasks/set01_reviewed80/tasks.jsonl --judge llm
```

Without `--output-dir` a run is written to `results/<model-or-adapter>_<suite>/`. `run` writes **one file, `run.json`** (the
manifest and every trial of the run); `grade` adds `scores.jsonl` and `summary.json` beside it, so a run can be re-graded without
touching what the agent did. `--judge llm` is the scored configuration; deterministic-only numbers are not comparable with it. With `--judge llm`, gpt-5-mini re-judges a
random 20% of the trials as a health check (`--audit-fraction`, 0 turns it off); the summary reports how often the two judges agree, and
the judge's own tokens and cost (`judge_info`, `audit`). The audit never changes a score.
`both` runs the two steps in one command.

A cost estimate needs the model's price: it is taken from the system card's `model_id`, or give `--price-model <name>` (list the
known names with `python3 -m harness.pricing <text>`). Prices live in `pricing/azure_ai_pricing_nov2026.csv` (INR per 1M tokens, a
price list not a bill); pass `--price-file` for your own table in the same columns.

### Checking the judge itself

```bash
python3 run_eval.py judge-selftest --dry-run                 # show the planted-error cases, call nothing
python3 run_eval.py judge-selftest --tasks tasks/set01_reviewed80/tasks.jsonl --task-prefix pilot_v2_   # ask the judge (sends masked task and document text to the judge provider)
```

It builds answers from each task's own facts where the right verdict is known (a fact left out, a name or date swapped, an invented claim, a
harmless remark, refusals and guesses) and reports, per kind, how often the judge gets it right, against pass marks. Exit code 6 means a mark was
missed. This replaces human labelling; it shows the judge catches planted errors, not that it agrees with a person on subtle cases.

### Evidence-ablation twins (hiding documents from a task)

A task may list `hidden_doc_ids`: the benchmark's `search` and `read` tools then act, for that task's trials only, as if those documents did
not exist (a hidden document is indistinguishable from a missing one; search results and counts never reveal it; the agent is never told).
The corpus file is not changed. Used to make "twins": the same question with the evidence taken away, so the right answer is "not documented".

```bash
python3 scripts/find_hide_sets.py --help                  # decide what to hide; writes a data folder and a report; no model call
python3 run_eval.py run --model <provider>:<model> --data-dir <the folder the finder wrote> ...
```

Only systems that read the corpus through the benchmark's tools (`--model`, or `--http-agent` without `--no-bench-tools`), or an adapter that declares `supports_hiding`, can run such tasks; any other system with its own
copy of the corpus is refused with a message. The finder works on public text and is a heuristic:
read `harness/twins.py` and the `flags` in `report.json` (`leftover_evidence_possible` means a remaining sentence is close to the evidence).

### Action cards (proposing an action; nothing is sent)

Some assistants cannot send anything: they **propose** an action as a card and a person presses a button. The benchmark has the
same idea for every system, with no sandbox and nothing executed:

* `--action-tools` (a `--model` run) adds one tool, `propose_action`, to search and read. Kind `meeting` for now: subject, start, end,
  timezone, attendees (names, `user_NN` ids or emails). The tool answers "Card prepared ... Nothing has been sent or created." Off by
  default; turning it on changes the tool list and its hash, which the manifest records. Not combinable with `--no-tools`.
* An agent that proposes its own cards can have an adapter convert each card in its reply into the same `propose_action` step.
* `corpus_tools.actions.grade_action(expected, proposals_from_steps(steps))` grades by code, no judge: the LAST proposal of the kind must
  match the listed fields (exact attendee set, start and end, timezone, subject words, optional ceiling on the number of cards).
  A call the tool refused, or one the tool-call cap refused, is not a proposal.
* `grade_action_set` grades tasks with several cards or none (each expected card needs its own proposal; extra cards fail).
* **Pilot:** `scripts/action_pilot.py make|grade` builds 13 code-computed action tasks (not part of the released tasks) and grades a run of them. **Not wired yet:**
  no released task has an expected action and the runner does not call the grader.

### Comparing two runs

```bash
python3 run_eval.py compare --run-a results/<run A> --run-b results/<run B> --tasks tasks/set01_reviewed80/tasks.jsonl      # both already graded; no model call, no cost
python3 run_eval.py compare --run-a results/<run A> --tasks tasks/set01_reviewed80/tasks.jsonl                               # one run's interval only
```

Reports each pass rate with a 95% interval that treats tasks sharing a gold document as one cluster (they are not independent), the paired
difference with its interval, the exact McNemar test on the tasks only one run passes, and a rough smallest difference that would be detected.
It also prints what each run cost the system under test (per trial, in total, and **per correct answer**; an estimate from tokens and the price file, grading cost not included). A run graded before its model had a price can be priced from its recorded tokens with `--price-model-a NAME` / `--price-model-b NAME` (no file is changed); the summary of a new `grade` has `cost_inr_per_pass` and `cost_inr_share_on_failed` (the share of the money spent on trials that did not pass). `--metric strict` uses the strict pass; `--json FILE` also writes the numbers. "The interval includes 0" means the runs cannot be told apart
on these tasks, not that they are equal. With several trials per task McNemar is skipped and a task's value is its pass rate.

## 4. Reading the results

`summary.json` has an `overall` block and one block per category (fact lookup, cross-source linking, abstention, ...):

| Field | Meaning |
|---|---|
| `pass@1`, `pass^1` (`pass@k`, `pass^k` with `--trials k`) | share of tasks passed at least once / on every one of k attempts. **Blank without a judge** (`--judge none`): a pass needs the judge's verdict on grounding, so there is no "passed" number then |
| `outcome_counts`, `correct_rate`, `incorrect_rate`, `not_attempted_rate`, `correct_given_attempted`, `hallucinated_rate` | how each trial ended: correct, wrong, declined, or (on unanswerable questions) a valid "not documented" versus an invented answer. Failed trials are in the denominator |
| `truthfulness` | mean score: +1 correct or valid abstention, 0 declined or failed, minus `--wrong-penalty` (default 1) for a wrong or invented answer. The counts are in the summary, so any penalty can be recomputed |
| `pass_strict@1` (`pass_strict^k`) | the same pass with grounding as a strict gate: a correct answer that also contains an unsupported or contradicted claim does not count. The headline pass does not use it by default (`--grounding-gate none`); set `--grounding-gate strict` to make it the headline, or `contradicted` for the middle option |
| `decided_by_code_share`, `grounded_rate` | how many answers code could check by itself (yes/no, number, person id), and the share the judge found free of invented claims |
| `fact_coverage` | share of the answer's required facts that are present |
| `citation_recall`, `citation_precision` | cited documents vs the gold documents |
| `retrieval_recall`, `surfaced_recall` | gold documents the agent opened / saw in any tool result (only when the benchmark observed the retrievals) |
| `abstention_valid_rate`, `wrong_abstention_rate` | refusing when the answer is not in the documents, and refusing when it is |
| `avg_tokens`, `avg_latency_ms`, `errors` | usage and failures; tokens are blank (never 0) when your system does not report them |
| `cost_inr_total`, `cost_inr_avg_per_trial`, `n_cost_unknown` | estimated cost in INR from tokens and the price table; blank (never 0) when it cannot be worked out: no price for the model, or tokens not reported with an input/output split. `n_cost_unknown` counts the trials left out of the sums. The judge's own cost is not included |

A trial that times out, crashes or is refused counts as a failed trial. It is never dropped, so a system cannot look better by
failing. `status_counts` and `n_missing_trials` in the summary show how many trials ended each way.

`run.json` has three parts: `agent` (name, version and system-card hash, said once), `manifest` and `trials`. The manifest
records everything needed to compare runs: a system card (name, version, tools, network), hashes of the corpus and tool
definitions and of the benchmark code, the limits and the run arguments. It never contains a key. Each trial holds the final
answer, the citations, every step, the usage and the status. A tool step holds the **full text the tool returned** (`result_text`),
so it shows what the agent actually read; that means a run file contains corpus text and should be shared like the corpus.
While a run is going, each trial is also saved on its own (`transcripts/`, `manifest.json`), so a crash loses nothing; these are
folded into `run.json` and removed when the run ends. `grade` reads either layout.


## 5. Rules that keep results comparable

* The system sees only the question, an answer-format hint and the tools. Gold answers, gold documents, categories and scopes
  are never sent to it.
* Limits are fixed per run and recorded (default 900 seconds per trial; turn and token caps optional; the shared tool-call cap is described just below).
* Report the manifest with the numbers. Two runs are comparable only if their corpus hash, tool hash, limits and judge match.
* Use a fresh run directory per run (`--overwrite` replaces an old one).
* Data use terms: *to be added by OneClarity before this repository is made public.*

### Rules every system runs under (the shared limits)

* **One fresh session per task.** Each trial starts from nothing: only the question, no memory of any earlier task. An agent must not carry notes, history or learned answers from one trial to the next (outside teams: start a new conversation per task).
* **One shared tool-call cap: 40 calls per question** (`--max-tool-calls`, 0 = no cap), counted where the documents are served, so it means the same for a bare model, an outside agent using our tools, and Crew (set when its stack starts, `CREW_BENCH_MAX_TOOL_CALLS`). The 40th call carries a notice; any later call is refused with a message that tells the system to give its final answer from what it has seen, and to say "not documented" if that is not enough. **The trial is not failed**: it is graded like any other and flagged (`tool_cap_reached`, counted as `n_tool_cap_reached` in the summary), so cost of searching is reported next to correctness and never mistaken for it.
* **Time:** a generous per-trial wall-clock timeout (900 s by default) is only a safety net; a timeout is reported as a timeout, not as a wrong answer. Token limits are optional and meant as a spending guard.
* A run made before the shared cap existed (before 22 Dec 2026, 17:44 IST) used a 400,000-token cap and no tool-call cap, so those numbers are not comparable with runs under the shared cap.

## 6. If something goes wrong

| Exit code | Meaning |
|---|---|
| 0 | the run finished |
| 2 | a bad argument, data file or env file (the message names it, never a secret) |
| 3 | the system could not be set up: wrong token, protocol mismatch, unreachable agent, `NotImplementedError` |
| 4 | every trial failed: read the `error` field of the trials in `results/<run>/run.json` |
| 5 | `both --judge llm` stopped before grading because an agent worker was still running: run the printed `grade` command |
| 6 | `judge-selftest` ran and the judge missed a pass mark |

More: [adapters/writing_an_adapter.md](adapters/writing_an_adapter.md), [adapters/http_agent_contract.md](adapters/http_agent_contract.md),
[adapters/adapter_architecture.md](adapters/adapter_architecture.md) (why it is built this way), [README.md](README.md) (the benchmark plan).
