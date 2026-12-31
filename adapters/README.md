# adapters/ — how a system plugs into the benchmark (in simple words)

An **adapter** is the small piece of code that connects the system you want to test (a language model, or a whole agent) to the
benchmark. The benchmark asks the question; the adapter passes it to your system, lets your system search the documents, and hands the
final answer back for grading.

## Why adapters exist

Every system must be tested the **same way**. So the benchmark, not your system, owns the documents and the two tools it can use:

| Tool | What it does |
|---|---|
| `search` | Looks for words in the documents and returns short snippets with their `doc_id`s |
| `read` | Returns the full text of one document by its id |

The benchmark serves these tools itself, so it **sees every search and every document opened**. That is why retrieval scores can be trusted:
they are not reported by the system, they are observed. The system under test is shown only the question and a short format hint.
It is never shown the right answer, the gold documents or the category.

The same limits apply to everyone and are written into every result: a cap on tool calls (we used 40), on tokens, turns and time.

## The three ways to connect

| Your system | Route | What you do |
|---|---|---|
| A language model (Claude, GPT, anything OpenAI-compatible) | **A. `--model`** | Give an API key. The benchmark runs the search/read loop for you (`tool_loop.py`) |
| An agent that runs as a web service, on any machine | **B. `--http-agent`** | Serve three small web endpoints. The benchmark calls you and gives your agent a URL for its tools |
| An agent written in Python | **C. `--adapter package.module:Class`** | Write a small class with four methods |

```bash
python3 run_eval.py run --model anthropic:<model-id> --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01        # route A
python3 run_eval.py run --http-agent https://your-agent.example.org --tasks ...                                     # route B
python3 run_eval.py run --adapter your_package.module:YourAdapter --tasks ...                                       # route C
```

The first thing to try is the no-model demo in `../GETTING_STARTED.md`: it starts a tiny reference agent and runs three tasks.

## What is in this folder

| File | Role |
|---|---|
| `contract.py` | The adapter interface (version 2): the four methods `card()`, `prepare()`, `run()`, `close()`, and the data an adapter returns |
| `base.py`, `legacy.py` | The older, one-method interface and a shim that lets old adapters run under the new harness |
| `tool_loop.py` | The loop that lets a raw model call `search` and `read` and then answer (route A) |
| `prompts.py` | The neutral system prompt for raw models. It describes the job and the tools and says nothing about how answers are graded |
| `model_clients/` | Clients for Anthropic and for OpenAI-compatible endpoints (including Azure) |
| `http_agent.py` | The client side of the web-service route (route B) |
| `registry.py` | Turns `--adapter`, `--model` and `--http-agent` into an adapter object |
| `adapter_architecture.md` | The design: who owns what, and the rules that apply to every component |
| `http_agent_contract.md` | The exact web protocol for route B (called BAP v1, `oc-bench/1`): endpoints, messages, security |
| `writing_an_adapter.md` | A step-by-step guide to route C, with a smallest-possible example |

Related folders at the top level:

* [`../conformance/`](../conformance/) — a test suite that **proves an adapter follows the rules** (never receives the answers, respects the limits, closes cleanly). Run it before you submit results.
* [`../examples/reference_http_agent/`](../examples/reference_http_agent/) — a complete, working example agent of about 150 lines.
* [`../corpus_tools/`](../corpus_tools/) — the engine behind `search` and `read`, the tool-call cap and the hiding of documents.
* OneClarity's own agent (Crew) was tested through a Python adapter of this kind. That adapter, and the structured company record it reads, are **not part of this repository**. Every other system plugs in through the three routes above.

## The rules every adapter must follow

1. **Use only the benchmark's tools** (or, if you must use your own tools, say so with `--no-bench-tools`; then retrieval scores stay empty because the benchmark cannot see what you read).
2. **Never look for the answer elsewhere.** The tasks file is not given to the adapter. The corpus is handed over as a private copy.
3. **Stay inside the limits.** A trial that times out, crashes or goes over budget counts as failed. It is never dropped.
4. **Be honest about yourself.** The adapter publishes a *card* (name, version, tools, network use) that is stored with the results.
5. **No secrets in results.** A run file contains the text of every document your system read, so share it like the corpus.

## Privacy note

Document text is sent to whoever serves your model. The run prints which host will receive it. Use `--deny-external-corpus-access` if you want
the benchmark to refuse to serve text to anything that is not on your own machine.
