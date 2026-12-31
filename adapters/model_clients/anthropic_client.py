"""Thin Anthropic Messages API client (httpx, no SDK).

Sends exactly: the model, ``max_tokens``, the system prompt, the messages and the tool definitions (plus
``temperature`` / ``output_config.effort`` / ``SamplingParams.extra`` only when the caller set them).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from adapters.contract import ToolSpec, Usage
from adapters.model_clients.base import (
    ModelClientError, ModelTurn, SamplingParams, ToolCall, check_base_url, load_json_body, make_http_client,
    merge_extra, optional_int, post_with_retries, sha256_bytes,
)

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "https://api.anthropic.com"
_THINKING_BLOCKS = ("thinking", "redacted_thinking")


def tools_to_anthropic(tools: List[ToolSpec]) -> List[Dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]


def messages_to_anthropic(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Neutral messages -> Anthropic messages. Consecutive ``tool`` messages become ONE user message holding all
    the ``tool_result`` blocks (Anthropic wants the results of one assistant turn together)."""
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
            i += 1
        elif role == "assistant":
            raw = m.get("provider_content")
            if isinstance(raw, list) and raw:
                content = list(raw)  # thinking blocks etc. exactly as the API returned them
            else:
                content = []
                if m.get("content"):
                    content.append({"type": "text", "text": m["content"]})
                for call in m.get("tool_calls") or []:
                    content.append({"type": "tool_use", "id": call["id"], "name": call["name"],
                                    "input": dict(call.get("args") or {})})
                if not content:
                    content.append({"type": "text", "text": "(no output)"})  # the API rejects empty content
            out.append({"role": "assistant", "content": content})
            i += 1
        elif role == "tool":
            blocks: List[Dict[str, Any]] = []
            while i < len(messages) and messages[i].get("role") == "tool":
                t = messages[i]
                block: Dict[str, Any] = {"type": "tool_result", "tool_use_id": t["tool_call_id"],
                                         "content": t["content"]}
                if t.get("is_error"):
                    block["is_error"] = True
                blocks.append(block)
                i += 1
            out.append({"role": "user", "content": blocks})
        else:
            raise ValueError(f"unknown neutral message role {role!r}")
    return out


_CACHE = {"type": "ephemeral"}


def _add_cache_breakpoints(body: Dict[str, Any]) -> None:
    """Two ``cache_control`` breakpoints: the end of the system prompt (tools and system are the same in every trial, so even
    different trials share that prefix) and the last block of the last message (the conversation so far, which the next turn
    re-sends unchanged). Works on copies: the caller's messages are not modified."""
    system = body.get("system")
    if isinstance(system, str) and system:
        body["system"] = [{"type": "text", "text": system, "cache_control": dict(_CACHE)}]
    messages = body.get("messages") or []
    if not messages:
        return
    last = dict(messages[-1])
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content, "cache_control": dict(_CACHE)}]
    elif isinstance(content, list) and content:
        blocks = list(content)
        tail = dict(blocks[-1])
        tail["cache_control"] = dict(_CACHE)
        blocks[-1] = tail
        last["content"] = blocks
    else:
        return
    body["messages"] = messages[:-1] + [last]


class AnthropicClient:
    """``provider = "anthropic"``. ``base_url`` may point at a compatible gateway; the key goes only into the
    ``x-api-key`` header."""

    provider = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        transport: Optional[httpx.BaseTransport] = None,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = 120,
        clock: Callable[[], float] = time.monotonic,
        prompt_caching: bool = False,
    ) -> None:
        """``prompt_caching``: mark the stable prefix (tools + system) and the growing conversation as cacheable, so a long tool
        loop pays about a tenth of the input price for everything it re-sends (``cache_control`` breakpoints; no effect on the
        answers). Usage is then reported with cache reads and writes INSIDE ``input_tokens`` (the convention of our other
        clients), so a token budget means the same thing with or without caching."""
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        self._api_key = api_key
        self.model = model
        self._url = check_base_url(base_url) + "/v1/messages"
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._timeout_s = timeout_s
        self.prompt_caching = bool(prompt_caching)
        self._http = make_http_client(transport, timeout_s)

    def __repr__(self) -> str:  # never print the key
        return f"AnthropicClient(model={self.model!r})"

    def close(self) -> None:
        self._http.close()

    def build_body(self, messages: List[Dict[str, Any]], tools: List[ToolSpec], params: SamplingParams,
                   system: Optional[str] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model, "messages": messages_to_anthropic(messages)}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools_to_anthropic(tools)
        body.update(self.effective_params(params))
        if self.prompt_caching:
            _add_cache_breakpoints(body)
        return body

    def effective_params(self, params: SamplingParams) -> Dict[str, Any]:
        """Exactly the sampling-related fields this client puts on the wire for ``params``, under their wire
        names (``max_tokens``; ``temperature`` only when set; ``output_config.effort`` when ``reasoning_effort``
        is set; plus the ``extra`` keys). ``build_body`` uses this same method, so the two cannot drift apart."""
        fields: Dict[str, Any] = {"max_tokens": params.max_output_tokens}
        if params.temperature is not None:
            fields["temperature"] = params.temperature
        if params.reasoning_effort:
            fields["output_config"] = {"effort": params.reasoning_effort}
        merge_extra(fields, params.extra)
        return fields

    def complete(self, messages: List[Dict[str, Any]], tools: List[ToolSpec], params: SamplingParams,
                 system: Optional[str] = None, *, deadline_s: Optional[float] = None) -> ModelTurn:
        """One call. ``deadline_s`` bounds its total time (requests, retries, backoff and Retry-After waits);
        when it runs out a ``ModelDeadlineExceeded`` is raised."""
        body = self.build_body(messages, tools, params, system)
        headers = {"x-api-key": self._api_key, "anthropic-version": ANTHROPIC_VERSION}
        content = post_with_retries(
            self._http, self._url, headers=headers, body=body, query_params=None, provider=self.provider,
            secrets=[self._api_key], max_retries=self._max_retries, sleep=self._sleep,
            deadline_s=deadline_s, timeout_s=self._timeout_s, clock=self._clock,
        )
        return self._parse(content)

    def _parse(self, content: bytes) -> ModelTurn:
        data = load_json_body(content, self.provider)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ModelClientError("anthropic returned a response without a content list")
        texts: List[str] = []
        calls: List[ToolCall] = []
        replay: List[Dict[str, Any]] = []
        has_thinking = False
        for b in blocks:
            if not isinstance(b, dict):
                continue
            kind = b.get("type")
            if kind == "text":
                text = b.get("text") or ""
                texts.append(text)
                replay.append({"type": "text", "text": text})
            elif kind == "tool_use":
                args = b.get("input")
                call = ToolCall(id=str(b.get("id") or f"toolu_{len(calls)}"), name=str(b.get("name") or ""),
                                args=args if isinstance(args, dict) else {},
                                args_error=None if isinstance(args, dict) else "arguments were not a JSON object")
                calls.append(call)
                replay.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.args})
            elif kind == "thinking":
                has_thinking = True
                replay.append({"type": "thinking", "thinking": b.get("thinking") or "",
                               "signature": b.get("signature") or ""})
            elif kind == "redacted_thinking":
                has_thinking = True
                replay.append({"type": "redacted_thinking", "data": b.get("data") or ""})
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        # Anthropic's input_tokens EXCLUDES cache reads and writes. Our convention (the OpenAI one) is that the prompt total is
        # input_tokens and the cached parts are inside it, so the three are added here; without caching the extras are 0.
        raw_in = optional_int(usage.get("input_tokens"))
        read = optional_int(usage.get("cache_read_input_tokens"))
        write = optional_int(usage.get("cache_creation_input_tokens"))
        turn_usage = Usage(
            input_tokens=None if raw_in is None else raw_in + (read or 0) + (write or 0),
            output_tokens=optional_int(usage.get("output_tokens")),
            cached_input_tokens=read,
            cache_write_tokens=write,
            reasoning_tokens=None,  # not reported separately by this API
            model_calls=1,
        )
        stop = data.get("stop_reason")
        return ModelTurn(
            text="".join(texts),
            tool_calls=calls,
            usage=turn_usage,
            stop_reason=stop if isinstance(stop, str) else "",
            raw_sha256=sha256_bytes(content),
            provider_content=replay if has_thinking else None,
        )
