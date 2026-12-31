# Reference HTTP agent (BAP v1)

A tiny, standard-library-only implementation of the **agent side** of the benchmark's HTTP contract
(`adapters/http_agent_contract.md`, protocol `oc-bench/1`). It exists **for documentation and tests only**: the answers it gives
are trivial (the first sentence of the top search hit), so it is not a benchmark participant and its scores mean nothing.
Read `server.py` (about 150 lines) to see exactly what an agent has to serve.

## Run it

```text
python3 -m examples.reference_http_agent.server --mode echo --token demo-token --port 8765
```

In tests it is started in a thread on `127.0.0.1:0` (`ReferenceAgent(mode, token).start()`, then `.url`, `.stop()`); it records
the request bodies it received (`.requests`), their Authorization headers (`.auth_headers`) and the cancels (`.cancelled`).

| Mode | What a trial does |
|---|---|
| `tools` | calls the benchmark tool server (`search` with the question, `read` on the top hit), answers with the first sentence and cites the document |
| `echo` | answers without tools (and claims a retrieval it never made, which the harness must ignore) |
| `fail` | ends with `error` / `FAILED` |
| `reject` | ends with `error` / `REJECTED` |
| `hang` | never finishes until released or cancelled (to test timeouts and `DELETE`) |
| `no_terminal` | ends the stream without `final` or `error` (a protocol violation) |
| `slow_usage` | sends several `usage` events, then answers |

## Adapt your own agent in about 30 lines

Say you already have `my_agent(question, call_tool) -> (answer, [doc ids])`. This FastAPI wrapper is all the benchmark needs
(`pip install fastapi uvicorn httpx`, then `uvicorn my_wrapper:app --port 8000`):

```python
import hmac, json, os
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

TOKEN = os.environ["BENCH_AGENT_TOKEN"]  # a secret you choose and give to the people who run the benchmark
app = FastAPI()


def check(authorization):
    if not hmac.compare_digest(authorization or "", f"Bearer {TOKEN}"):
        raise HTTPException(401)


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def my_agent(question, call_tool):  # replace with your agent; call_tool("search", {"query": ...}) returns text
    return "I do not know.", []


@app.get("/v1/card")
def card(authorization: str = Header(None)):
    check(authorization)
    return {"protocol": "oc-bench/1", "name": "my-agent", "version": "1.0", "tool_profile": "bench-standard",
            "tools": ["search", "read"], "network": "tools_only", "has_own_memory": False}


@app.post("/v1/trials")
async def trial(request: Request, authorization: str = Header(None)):
    check(authorization)
    body = await request.json()
    question, tools = body["message"]["parts"][0]["text"], body["tools"]  # tools is None when the benchmark gives none

    def call_tool(name, args):  # the benchmark's own search/read tools; every call is logged on its side
        r = httpx.post(f"{tools['rest_url']}/v1/tools/{name}", json=args, timeout=30,
                       headers={"Authorization": f"Bearer {tools['token']}"})
        return r.json()["text"]

    def events():
        yield sse("state", {"state": "WORKING"})
        try:
            answer, refs = my_agent(question, call_tool)
        except Exception as e:
            yield sse("error", {"state": "FAILED", "message": str(e)[:300]})
            return
        yield sse("final", {"state": "COMPLETED", "artifacts": [
            {"name": "answer", "parts": [{"type": "text", "text": answer}]},
            {"name": "citations", "parts": [{"type": "data", "data": {"refs": refs}}]}]})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.delete("/v1/trials/{trial_id}")
def cancel(trial_id: str, authorization: str = Header(None)):
    check(authorization)
    return {"state": "CANCELED"}
```

What this does not do (add it if you want): report `usage` events (without them the benchmark records your token use as
"unreported", never as 0), send `step` events for the transcript, or stop `my_agent` when the `DELETE` arrives.

## Point the benchmark at it

The harness side is `adapters.http_agent.build_http_agent_adapter(url, env, provide_tools=..., allow_external_corpus_access=...)`.
`env` is a mapping holding `HTTP_AGENT_TOKEN` (the same value as your `BENCH_AGENT_TOKEN` above). Two things to know:

* A **remote** agent that is given the benchmark's tools receives the corpus text through them. From the command line
  (`run_eval.py run --http-agent URL`) that is allowed by default and the run says who receives it; pass `--tool-server-host <address your
  agent can reach>`. From Python the library is strict: pass `allow_external_corpus_access=True` and a `tool_server_host`. Use https and a
  tunnel or private network; treat it as sharing the corpus with you.
* With `provide_tools=False` no corpus text leaves the benchmark: your agent uses its own tools and its own copy of the
  corpus, and its card must say so (`tool_profile` other than `bench-standard`). The steps you report are then recorded as
  `agent_reported`, which graders treat as unverified.
