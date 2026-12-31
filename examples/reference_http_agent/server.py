"""Reference implementation of the AGENT side of the BAP v1 contract (protocol "oc-bench/1").

For documentation and tests only: it is not a benchmark participant and answers with trivial logic. It shows what an
agent has to serve (adapters/http_agent_contract.md): ``GET /v1/card``, ``POST /v1/trials`` (a ``text/event-stream``) and
``DELETE /v1/trials/{id}``, all behind ``Authorization: Bearer <token>``. Standard library only.

Modes (what the trial does): ``tools`` searches the benchmark's tool server for the question, reads the top hit and
answers with its first sentence plus a citation; ``echo`` answers without tools; ``fail`` ends with FAILED; ``reject``
with REJECTED; ``hang`` never finishes (until ``release()`` or a cancel); ``no_terminal`` ends the stream without a
terminal event; ``slow_usage`` reports token usage in several events.

Run it by hand:  python3 -m examples.reference_http_agent.server --mode echo --token demo-token --port 8765
"""

from __future__ import annotations

import argparse
import hmac
import json
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

PROTOCOL = "oc-bench/1"
MODES = ("tools", "echo", "fail", "reject", "hang", "no_terminal", "slow_usage")
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route loopback calls through a proxy


class ReferenceAgent:
    def __init__(self, mode: str = "echo", token: Optional[str] = "reference-token", *, host: str = "127.0.0.1",
                 port: int = 0, search_first: bool = False, leak_secrets: bool = False, hang_max_s: float = 30.0,
                 card: Optional[Dict[str, Any]] = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.token, self.search_first, self.leak_secrets, self.hang_max_s = mode, token, search_first, leak_secrets, hang_max_s
        self.card = {"protocol": PROTOCOL, "name": "reference-http-agent", "version": "0.1", "kind": "external",
                     "tool_profile": "bench-standard", "tools": ["search", "read"], "network": "tools_only",
                     "has_own_memory": False, "params": {"mode": mode}, "notes": "reference agent for docs and tests"}
        self.card.update(card or {})
        self.requests: List[Dict[str, Any]] = []  # parsed POST /v1/trials bodies, for tests
        self.auth_headers: List[Optional[str]] = []  # Authorization header of each POST
        self.cancelled: List[str] = []  # trial ids of received DELETEs
        self.cancel_event, self.release_event = threading.Event(), threading.Event()
        agent = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "reference-agent/0.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _json(self, code: int, obj: Any) -> None:
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                if agent.token is None:
                    return True
                if hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {agent.token}".encode()):
                    return True
                self._json(401, {"error": "unauthorized"})
                return False

            def do_GET(self) -> None:
                if self.path == "/v1/card" and self._authorized():
                    self._json(200, agent.card)
                elif self.path != "/v1/card":
                    self._json(404, {"error": "not_found"})

            def do_DELETE(self) -> None:
                if self.path.startswith("/v1/trials/") and self._authorized():
                    agent.cancelled.append(self.path.rsplit("/", 1)[1])
                    agent.cancel_event.set()
                    self._json(200, {"state": "CANCELED"})

            def do_POST(self) -> None:
                if self.path != "/v1/trials":
                    return self._json(404, {"error": "not_found"})
                if not self._authorized():
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                agent.requests.append(body)
                agent.auth_headers.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    agent._trial(body, lambda event, data: self._emit(event, data))
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _emit(self, event: str, data: Any) -> None:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def start(self) -> "ReferenceAgent":
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def release(self) -> None:
        self.release_event.set()  # lets a hanging trial end

    def stop(self) -> None:
        self.release()
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- the agent logic: a few lines per mode ---------------------------------------
    def _tool(self, tools: Dict[str, Any], name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(f"{tools['rest_url']}/v1/tools/{name}", data=json.dumps(args).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {tools['token']}", "Content-Type": "application/json"})
        with _NO_PROXY.open(req, timeout=10) as r:
            return json.loads(r.read())

    def _trial(self, body: Dict[str, Any], emit: Any) -> None:
        question = body["message"]["parts"][0]["text"].split("\n\n")[0]
        tools = body.get("tools")
        emit("state", {"state": "WORKING"})
        if self.search_first and tools:
            res = self._tool(tools, "search", {"query": question})
            emit("step", {"type": "tool_call", "tool": "search", "args": {"query": question},
                          "retrieved_doc_ids": res["retrieved_doc_ids"]})
        if self.mode == "fail":
            leak = f" (Authorization: Bearer {self.token}; tool token {tools['token'] if tools else ''})" if self.leak_secrets else ""
            return emit("error", {"state": "FAILED", "message": "the reference agent was told to fail" + leak})
        if self.mode == "reject":
            return emit("error", {"state": "REJECTED", "message": "the reference agent rejects this question"})
        if self.mode == "no_terminal":
            return emit("step", {"type": "reasoning", "content": "thinking, then the stream just ends"})
        if self.mode == "hang":
            deadline = time.monotonic() + self.hang_max_s
            while time.monotonic() < deadline and not (self.release_event.is_set() or self.cancel_event.is_set()):
                time.sleep(0.02)
            return
        if self.mode == "slow_usage":
            for i in (1, 2, 3):
                time.sleep(0.02)
                emit("usage", {"input_tokens": 10 * i, "output_tokens": 3 * i, "model_calls": 1, "source": "agent_reported"})
            return self._final(emit, f"slow answer to: {question}", [])
        if self.mode == "tools":
            return self._answer_from_tools(question, tools, emit)
        # echo: also claims to have retrieved a document it never fetched; the harness must ignore that claim
        emit("step", {"type": "tool_call", "tool": "own_search", "args": {}, "retrieved_doc_ids": ["doc_00019"],
                      "content": "claimed retrieval (not made through the benchmark tools)"})
        self._final(emit, f"echo: {question}", [])

    def _answer_from_tools(self, question: str, tools: Optional[Dict[str, Any]], emit: Any) -> None:
        if not tools:
            return emit("error", {"state": "FAILED", "message": "tools mode needs the benchmark tools"})
        found = self._tool(tools, "search", {"query": question})
        emit("step", {"type": "tool_call", "tool": "search", "args": {"query": question},
                      "retrieved_doc_ids": found["retrieved_doc_ids"]})
        hit = re.search(r"^\[([^\]]+)\]", found["text"], re.M)
        if not hit:
            return self._final(emit, "I could not find that in the documents.", [])
        doc = self._tool(tools, "read", {"doc_id": hit.group(1)})
        emit("step", {"type": "tool_call", "tool": "read", "args": {"doc_id": hit.group(1)},
                      "retrieved_doc_ids": doc["retrieved_doc_ids"]})
        text = doc["text"].split("---\n", 1)[-1]
        self._final(emit, re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0], [hit.group(1)])

    def _final(self, emit: Any, answer: str, refs: List[str]) -> None:
        emit("final", {"state": "COMPLETED", "agent": {"name": self.card["name"], "version": self.card["version"]},
                       "artifacts": [{"name": "answer", "parts": [{"type": "text", "text": answer}]},
                                     {"name": "citations", "parts": [{"type": "data", "data": {"refs": refs}}]}]})


def main() -> None:
    p = argparse.ArgumentParser(description="Reference agent for the oc-bench/1 HTTP contract (docs and tests only).")
    p.add_argument("--mode", choices=MODES, default="echo")
    p.add_argument("--token", required=True, help="bearer token the harness must present (a demo value)")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    agent = ReferenceAgent(a.mode, a.token, port=a.port)
    print(f"reference agent ({a.mode}) listening on {agent.url}")
    try:
        agent.httpd.serve_forever()
    except KeyboardInterrupt:
        agent.stop()


if __name__ == "__main__":
    main()
