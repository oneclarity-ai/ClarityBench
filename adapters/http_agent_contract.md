# BAP v1: the Bench Agent Protocol (`oc-bench/1`)

BAP v1 is the small HTTP contract that lets an organisation plug its own agent into the benchmark without sharing code.
The benchmark calls the agent over HTTP, one question per trial, and the agent answers with a stream of events.

It is **shaped like a subset of A2A** (task states, messages made of parts, artifacts) but it is not A2A: it has no
JSON-RPC, no task store and no push notifications, only what a benchmark trial needs. An A2A wrapper can be put in front
of any BAP agent later (section 12) because the vocabulary is the same.

Status: **v1, implemented** (harness side: `adapters/http_agent.py`, `corpus_tools/server.py`; agent side reference:
`examples/reference_http_agent/`). Protocol id: `oc-bench/1`.

## 1. The flow

```text
benchmark (harness)                                    your agent
   |  GET  /v1/card                  ---------------->  who are you? (once per run)
   |  POST /v1/trials {question, limits, tools?} --->   one trial
   |  <---------- SSE: state, step*, usage*, final | error
   |       (if tools were offered: your agent calls the benchmark's tool server directly)
   |  DELETE /v1/trials/{id}         ---------------->  stop, please (only on timeout / budget / abandonment)
```

Every request from the benchmark carries `Authorization: Bearer <agent token>`.

## 2. Authentication

* The **agent token** is a secret chosen by the agent's owner and given to whoever runs the benchmark. The harness reads
  it only from the key `HTTP_AGENT_TOKEN` of the mapping handed to `build_http_agent_adapter` (the CLI fills that mapping from
  the agent env file; the code never looks at `os.environ` or any file itself), and sends it as
  `Authorization: Bearer <token>` on `GET /v1/card`, `POST /v1/trials` and `DELETE /v1/trials/{id}`. Visible ASCII,
  no spaces. The agent should answer `401` (or `403`) to anything else.
* The token is never written to a transcript, error message, log or manifest. If an agent echoes it back (for example in an
  error message) the harness replaces it with `[redacted]` before recording anything.
* The agent token and the **tool token** (section 8) are different secrets. The agent token is never sent to the tool
  server and a tool token is never sent to the agent's own endpoints.

## 3. `GET /v1/card`

The agent describes itself. The answer becomes the run's `SystemCard`, which every report prints so results stay
comparable. Unknown keys are ignored.

```json card
{
  "protocol": "oc-bench/1",
  "name": "acme-support-agent",
  "version": "2026.12.1",
  "kind": "agent_product",
  "provider": "acme",
  "model_id": "acme-large-3",
  "tool_profile": "bench-standard",
  "tools": ["search", "read"],
  "network": "tools_only",
  "has_own_memory": false,
  "params": {"temperature": 0.0},
  "notes": "no retrieval cache, no memory between trials"
}
```

| Field | Required | Meaning |
|---|---|---|
| `protocol` | yes | Must be exactly `oc-bench/1`. Anything else is a `setup_error` ("protocol mismatch"). |
| `name`, `version` | yes | Non-empty strings. Missing or blank is a `setup_error`. |
| `kind` | no | `external`, `agent_product` or `model`. **Recorded but not trusted**: the harness always evaluates the system as `external` and keeps your claim under `params.declared_kind`. |
| `provider`, `model_id` | no | Free text for the report. |
| `tool_profile` | no | `bench-standard` means "uses the benchmark's `search`/`read` tools". Any other name means "uses its own tools". If the harness does not provide tools (`provide_tools` off) the profile must be given and must not be `bench-standard`, because the card would misdescribe the run. With tools on, a missing profile is read as `bench-standard`. |
| `tools` | no | Names of the tools the agent can use (information only). |
| `network` | no | `none`, `tools_only` or `open`: what the agent can reach during a trial. Missing is recorded as `open` (the widest case); any other value is a `setup_error`. |
| `has_own_memory` | no | `true` only if the agent keeps state between trials. |
| `params` | no | Object: sampling and configuration worth reporting. The harness adds `bap_protocol` and `bench_tools_provided`. |
| `notes` | no | Free text. |

## 4. `POST /v1/trials`

The body is JSON. **It never contains anything from the task other than the question text and the format hint**: no gold
document ids, category, scope, ground truth, required facts or abstention flag.

```json request
{
  "protocol": "oc-bench/1",
  "trial_id": "tr-3f9a1c7e5b2d4a68c0e1",
  "message": {
    "role": "user",
    "parts": [{"type": "text", "text": "Which ticket blocks the Q4 API rollout?\n\nState the single identifier or name that answers the question."}]
  },
  "tools": {
    "rest_url": "http://127.0.0.1:45871",
    "token": "9c1f0a5be1d44c9a8d9e2f7a41b3c6d0",
    "specs": [
      {
        "name": "search",
        "description": "Search the document collection by keywords and return the best-matching documents.",
        "parameters": {
          "type": "object",
          "properties": {
            "query": {"type": "string", "description": "Keywords to look for."},
            "limit": {"type": "integer", "description": "Maximum number of results.", "minimum": 1, "maximum": 20, "default": 10}
          },
          "required": ["query"],
          "additionalProperties": false
        }
      }
    ]
  },
  "limits": {"timeout_s": 300.0, "max_turns": 20, "max_total_tokens": 200000, "max_tool_calls": 40}
}
```

* `trial_id`: an **opaque** id, unrelated to task ids or trial indexes: random and new for every attempt (a retry gets a new one). Use it in logs and for the cancel call. The harness notes it in the transcript so you can match your logs.
* `message.parts[0].text`: the question, then a blank line and a short neutral format hint when the task has an answer type
  (for example "State the final answer as a single whole number."). Free-text tasks get no hint.
* `tools`: `null` when the harness does not offer the benchmark tools (the agent then uses its own tools and its own copy of
  the corpus), otherwise the tool endpoint described in section 8. `specs` lists the tools in a provider-neutral shape
  (`name`, `description`, JSON-Schema `parameters`), ready to be turned into an LLM tool definition.
* `limits`: `timeout_s` is enforced by the harness (a trial that takes longer is a `timeout`); `max_total_tokens` is
  enforced from the agent's own `usage` events (section 6); `max_turns` is advisory, the harness cannot see inside the agent.
  `max_tool_calls` is the shared tool-call cap, enforced by the benchmark's tool endpoint (section 8): the call that uses the last
  allowed one carries a notice, and every later call is refused with a message telling the agent to give its final answer from what
  it has seen (and to say it is not documented if that is not enough). The trial is not failed; it is graded like any other and
  flagged `tool_cap_reached`. It does not apply to an agent that uses its own tools (`tools: null`). Any of the four may be `null`.

### The response

`200` with `Content-Type: text/event-stream`. Each event is

```text
event: <name>
data: <one JSON object>
<blank line>
```

Multi-line `data:` is allowed (the lines are joined with `\n`), `:` comment lines (keep-alives) are ignored, `\n`, `\r\n`
and `\r` line ends all work, and unknown event names and unknown fields are ignored so the protocol can grow. Stream limits:
one event up to 1 MiB, the whole stream up to 16 MiB. Redirects are never followed.

The stream **must end with exactly one terminal event**, `final` or `error`. A stream that ends without one, or a `state` event
that carries a terminal state, is a protocol violation and the trial is recorded as `crashed`.

## 5. States

| State | Kind | Carried by | Meaning |
|---|---|---|---|
| `SUBMITTED` | working | `state` | accepted, not started |
| `WORKING` | working | `state` | in progress (send it first) |
| `COMPLETED` | terminal | `final` | an answer was produced |
| `FAILED` | terminal | `error` | the agent could not finish |
| `CANCELED` | terminal | `error` | the agent stopped (for example after `DELETE`) |
| `REJECTED` | terminal | `error` | the agent refuses this trial (policy, unsupported question) |

The names and meanings are A2A's task states. `state` events carry only `SUBMITTED` or `WORKING`; terminal states travel only on `final`/`error`.

## 6. Events

**`state`**: `{"state": "WORKING"}`

**`step`** (optional, informational): what the agent did, for the transcript.

```json step
{"type": "tool_call", "tool": "search", "args": {"query": "schema review"}, "retrieved_doc_ids": ["doc_00019"], "content": "looked for the sign-off"}
```

`type` is `tool_call`, `reasoning` or `message`. When the harness provides the tools, **step events are recorded only as
`message` steps prefixed `agent:` and their `retrieved_doc_ids` are dropped**: the benchmark's own tool log is the retrieval
record, so nothing the agent claims can count as retrieval. When it does not (the agent uses its own tools), the steps
are recorded as reported and the trace is marked `agent_reported`, which graders treat as unverified. At most 200 step
events per trial are recorded, each up to 2000 characters.

**`usage`** (optional, repeatable): an **increment**; the harness adds all usage events up.

```json usage
{"input_tokens": 812, "output_tokens": 96, "cached_input_tokens": 0, "reasoning_tokens": 0, "model_calls": 1, "source": "agent_reported"}
```

Every field is optional and a non-integer or negative value counts as "not reported". Usage is always recorded as
`agent_reported`. An agent that sends no usage event at all leaves tokens `null` ("unreported", never a silent 0). If the
summed total exceeds `max_total_tokens` the trial ends as `budget_exceeded` and the agent is sent a cancel.

**`final`** (terminal, success):

```json final
{
  "state": "COMPLETED",
  "artifacts": [
    {"name": "answer", "parts": [{"type": "text", "text": "ticket_00118"}]},
    {"name": "citations", "parts": [{"type": "data", "data": {"refs": ["ticket_00118", "doc_00019"]}}]}
  ],
  "agent": {"name": "acme-support-agent", "version": "2026.12.1", "model": "acme-large-3"}
}
```

* `answer` is required (text parts are joined with a newline); an empty answer is a protocol violation. Say "I cannot determine this" if that is the truth.
* `citations` is optional. `refs` are the document ids the answer relies on, **raw as the agent knows them**; the harness resolves
  them against the corpus and records what it could not map, so an agent may cite by its own alias.
* `agent` is optional; the harness records it and flags it when it differs from the card.

**`error`** (terminal, failure):

```json error
{"state": "FAILED", "message": "the retrieval backend returned 503"}
```

`state` is `FAILED`, `CANCELED` or `REJECTED`. `message` is kept (first 500 characters, whitespace collapsed, secrets scrubbed).

## 7. `DELETE /v1/trials/{trial_id}`

Best-effort cancel, sent by the harness when a trial times out, runs over its token budget, is abandoned, or the stream
breaks before a terminal event. It is **not** sent after `final`/`error`, after an HTTP error status or when the connection could not
be made. Answer `200` and stop working. The harness ignores the result and every error, so a cancel never fails a trial by itself.

## 8. Tools: the benchmark's tool server

If `tools` is not `null`, the agent reaches the corpus **only** through the benchmark's tools. The harness serves them
(`corpus_tools/server.py`) and logs every call; that log is the authoritative retrieval record (`trace_source = harness_observed`).

All requests need `Authorization: Bearer <tools.token>`. The token belongs to this one trial.

* `GET {rest_url}/v1/tools` returns `{"tools": [{name, description, parameters}]}` (the same as `specs`).
* `POST {rest_url}/v1/tools/{name}` with a JSON object of arguments (`{}` for none) and a `Content-Length` header:

```json tool_call
{"query": "schema review", "limit": 5}
```

returns `200`

```json tool_response
{
  "text": "3 result(s) for \"schema review\"\n[doc_00019] 2026-09-30 v02_document | user_02 | proj_alpha | Q4 API rollout plan. ...",
  "retrieved_doc_ids": ["doc_00019", "msg_00482", "ticket_00118"],
  "is_error": false
}
```

`is_error: true` is a tool-level problem the agent should read and fix (bad arguments, unknown `doc_id`); it is still HTTP `200` and still logged.

| Status | Meaning |
|---|---|
| `401` | missing, unknown, closed or revoked token (also for `GET /v1/tools`) |
| `404` | unknown path or unknown tool name (not logged) |
| `405` | wrong method |
| `400` | body is not UTF-8 JSON, or not a JSON object |
| `411` | no `Content-Length` (chunked bodies are not supported) |
| `413` | body over 64 KiB |
| `408` | the body did not arrive within the server's request timeout |

Error bodies are JSON: `{"error": "<code>", "message": "<text>"}`. A tool token stops working when the trial ends.

## 9. Who decides what

| Outcome of the exchange | Recorded status |
|---|---|
| `final` with an answer | `ok` |
| `error` with `REJECTED` | `refused` (message kept) |
| `error` with `FAILED` / `CANCELED` | `crashed` |
| no terminal event, bad JSON, bad `final`, wrong content type, HTTP 4xx/5xx, redirect, connection failure | `crashed` |
| `401`/`403` from the agent, protocol mismatch, bad card | `setup_error` (a run problem, not a failed trial) |
| over `limits.timeout_s` (also: the stream is silent until the deadline) | `timeout` |
| usage events over `limits.max_total_tokens` | `budget_exceeded` |

A failed trial keeps the steps recorded so far; with tools on, every tool call the agent made is in the transcript even if the
stream then fails.

## 10. Security model

| Risk | Rule |
|---|---|
| The agent token leaks | Read only from the mapping passed to `build_http_agent_adapter` (`HTTP_AGENT_TOKEN`), never from `os.environ` or a file. Never in transcripts, errors, logs, reprs; scrubbed from anything the agent sends back. URLs with embedded credentials are refused. Redirects are never followed (a redirect must not carry the token elsewhere). |
| The corpus text reaches a remote party | The library default is strict: with tools on, **a non-loopback agent host is refused (`setup_error`, before any request) unless `allow_external_corpus_access=True`**. The `run_eval.py` CLI passes that flag by default because the shipped corpus is masked and reviewed, prints a note naming the host that receives corpus text, and `--deny-external-corpus-access` restores the refusal. Without tools no corpus text leaves the benchmark and the agent uses its own tools and copy. The tool server binds to `127.0.0.1` on an ephemeral port; binding elsewhere needs `allow_external_bind=True` (the adapter passes the same flag) and **exposes the corpus text to whoever can reach that port and holds a valid tool token**. A wildcard bind also needs an explicit advertised address. |
| One trial reads or alters another's record | Each tool token is a random per-trial capability bound to exactly one tool session; unknown, closed or revoked tokens get `401`; a token never reaches another session. Closing the session (the harness always does, even after a timeout) revokes the token. |
| An agent invents retrieval | Retrieval is whatever the benchmark's own log shows. Agent `step` events are messages only. If the agent's later call arrives after the trial ended, the trace is downgraded to `agent_reported` (the harness compares record and log). |
| The agent learns the answers | The request carries only the question and the format hint, and an opaque trial id. |
| Cleartext | Use `https` for any remote agent (and a TLS-terminating tunnel for a remote tool server). A plain `http` URL to a non-loopback host is allowed but noted in the card. |
| Abuse of the tool server | Constant-time token comparison, 64 KiB body cap, per-connection timeout, JSON-only errors, nothing printed, and a DEBUG logger that records only method, route label and status. |

Operating notes: for a remote agent that needs the benchmark tools, run the tool server on an address the agent can reach
(`tool_server_host`; CLI: `--tool-server-host`), or tunnel to it. From Python also pass `allow_external_corpus_access=True`. Treat that as sharing the corpus with that organisation.

## 11. Versioning

* The protocol id is `oc-bench/<major>`. Within a major version changes are additive only: new optional fields and new event names.
  Both sides **ignore unknown fields and unknown events**.
* A breaking change gets a new major (`oc-bench/2`). The card's `protocol` must match exactly, so a mismatch is caught in
  the preflight as a `setup_error` and never as a half-working run.
* The harness records the protocol in the card (`params.bap_protocol`), so a result always says which contract produced it.

## 12. Relation to A2A

| BAP v1 | A2A |
|---|---|
| `GET /v1/card` | Agent Card (`/.well-known/agent-card.json`) |
| `message` with `parts` (`text`, `data`) | `Message` with `Part`s |
| task states `SUBMITTED`, `WORKING`, `COMPLETED`, `FAILED`, `CANCELED`, `REJECTED` | `TaskState` (submitted, working, completed, failed, canceled, rejected) |
| `final.artifacts` (`answer`, `citations`) | `Artifact`s of the task |
| SSE `state` / `final` | streaming `TaskStatusUpdateEvent` / `TaskArtifactUpdateEvent` |
| `DELETE /v1/trials/{id}` | `tasks/cancel` |

What BAP leaves out: JSON-RPC framing, `contextId` and multi-turn conversations, input-required states, authentication schemes
other than a bearer token, push notifications. A wrapper that exposes an A2A agent as a BAP agent only has to map those
three requests and the two streamed event kinds.

## 13. Implementing an agent

1. Serve `GET /v1/card`, `POST /v1/trials` and `DELETE /v1/trials/{id}`, all behind the bearer token.
2. In `POST /v1/trials`, answer `text/event-stream` and flush each event; send `state` first, then your own `step`/`usage` events, then one `final` or `error`.
3. If `tools` is set, call `POST {rest_url}/v1/tools/{name}` with `Authorization: Bearer <tools.token>`. Do not store the token.
4. Stop when `DELETE` arrives.

A complete working example in about 150 lines is `examples/reference_http_agent/server.py` (see its README; it is for documentation
and tests only). Harness side, from Python:

```text
from adapters.http_agent import build_http_agent_adapter
adapter = build_http_agent_adapter("https://agent.example.org", env_mapping,       # env_mapping = {"HTTP_AGENT_TOKEN": "..."}
                                   provide_tools=True, allow_external_corpus_access=True, tool_server_host="10.0.0.5")
```

## 14. Running the benchmark against an HTTP agent

```bash
# 1. the agent's token goes in .env.agent (a separate, git-ignored file; the benchmark reads only this one name from it)
echo 'HTTP_AGENT_TOKEN=<token the agent owner gave you>' >> .env.agent

# 2. a local agent, on the benchmark's own tools (the default)
python3 run_eval.py run --http-agent http://127.0.0.1:8765 --suite v1 --trials 3

# an agent on another machine: tell it where to reach the benchmark's tool server (the run prints who receives corpus text)
python3 run_eval.py run --http-agent https://agent.example.org --tool-server-host 10.0.0.5 --suite v1

# refuse to serve corpus text to anything that is not on this machine
python3 run_eval.py run --http-agent https://agent.example.org --deny-external-corpus-access --suite v1

# the agent uses its own tools and copy of the corpus: no corpus text leaves this machine (steps are then agent-reported)
python3 run_eval.py run --http-agent https://agent.example.org --no-bench-tools --suite v1

# grading is a separate step (it reads the judge's credentials from .env, never the agent token)
python3 run_eval.py grade --run-dir results/http-agent_v1 --judge llm
```

* `--http-agent` is an alternative to `--adapter` and `--model` (you pass exactly one). `--no-bench-tools`,
  `--deny-external-corpus-access` and `--tool-server-host` only exist with it; the sampling flags (`--temperature` ...) are for `--model` only.
* The URL must be a plain base URL: no credentials, query or fragment (they would leak into logs).
* `--agent-env-file` picks another env file than `.env.agent`. Only `HTTP_AGENT_TOKEN` is read from it.
* Exit codes are the usual ones: 2 for a bad argument or env file, 3 when the agent cannot be set up (bad token, protocol
  mismatch, remote agent without the flag), 4 when every trial failed.
* Preflight without a model: `python3 -m examples.reference_http_agent.server --mode tools --token demo --port 8765` starts the
  reference agent, which answers from the benchmark's tools with no model (it is a wiring check, not a benchmark participant).
