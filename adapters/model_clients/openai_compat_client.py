"""Thin OpenAI-compatible chat-completions client (httpx, no SDK).

Covers OpenAI itself, Azure OpenAI (``auth="api-key"`` + ``query_params={"api-version": ...}`` and a ``base_url`` that
already names the deployment), and any server that speaks the same protocol (vLLM, LM Studio, gateways).

Parameter rules (reasoning-style models such as the gpt-5 family reject ``temperature`` and ``max_tokens``):
  * token limit: ``token_param`` if given, else ``max_completion_tokens`` for reasoning-style model ids
    (gpt-5*, o1*, o3*, o4*), else ``max_tokens``;
  * ``temperature`` is sent only when set AND the model is not reasoning-style;
  * ``reasoning_effort`` is sent whenever it is set.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import httpx

from adapters.contract import ToolSpec, Usage
from adapters.model_clients.base import (
    ModelClientError, ModelTurn, SamplingParams, ToolCall, check_base_url, load_json_body, make_http_client,
    merge_extra, optional_int, post_with_retries, sha256_bytes,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_REASONING_ID = re.compile(r"^(gpt-5|o1|o3|o4)", re.IGNORECASE)


def is_reasoning_model(model: str) -> bool:
    """gpt-5*, o1*, o3*, o4* (also behind a prefix such as ``openai/`` or ``azure/``)."""
    return bool(_REASONING_ID.match(model.rsplit("/", 1)[-1].strip()))


def tools_to_openai(tools: List[ToolSpec]) -> List[Dict[str, Any]]:
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]


def messages_to_openai(messages: List[Dict[str, Any]], system: Optional[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            msg: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
            calls = m.get("tool_calls") or []
            if calls:
                msg["tool_calls"] = [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c.get("args") or {}, ensure_ascii=False)}}
                    for c in calls
                ]
            elif msg["content"] is None:
                msg["content"] = ""
            out.append(msg)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            raise ValueError(f"unknown neutral message role {role!r}")
    return out


class OpenAICompatClient:
    """``provider = "openai"``."""

    provider = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        auth: str = "bearer",
        query_params: Optional[Mapping[str, str]] = None,
        token_param: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = 120,
        reasoning_model: Optional[bool] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        if auth not in ("bearer", "api-key"):
            raise ValueError("auth must be 'bearer' or 'api-key'")
        self._api_key = api_key
        self.model = model
        self._auth = auth
        self._query_params = dict(query_params or {})
        self._token_param = token_param
        # ``reasoning_model`` overrides the model-id guess (Azure deployments can have any name).
        self._reasoning = is_reasoning_model(model) if reasoning_model is None else bool(reasoning_model)
        self._url = check_base_url(base_url) + "/chat/completions"
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._timeout_s = timeout_s
        self._http = make_http_client(transport, timeout_s)

    def __repr__(self) -> str:  # never print the key
        return f"OpenAICompatClient(model={self.model!r})"

    def close(self) -> None:
        self._http.close()

    def build_body(self, messages: List[Dict[str, Any]], tools: List[ToolSpec], params: SamplingParams,
                   system: Optional[str] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model, "messages": messages_to_openai(messages, system)}
        if tools:
            body["tools"] = tools_to_openai(tools)
            body["tool_choice"] = "auto"
        body.update(self.effective_params(params))
        return body

    def effective_params(self, params: SamplingParams) -> Dict[str, Any]:
        """Exactly the sampling-related fields this client puts on the wire for ``params``, under their wire
        names: the token limit as ``max_completion_tokens`` or ``max_tokens`` (or ``token_param``), ``temperature``
        only when set and the model is not reasoning-style, ``reasoning_effort`` when set, plus the ``extra`` keys.
        ``build_body`` uses this same method, so the two cannot drift apart."""
        token_param = self._token_param or ("max_completion_tokens" if self._reasoning else "max_tokens")
        fields: Dict[str, Any] = {token_param: params.max_output_tokens}
        if params.temperature is not None and not self._reasoning:
            fields["temperature"] = params.temperature
        if params.reasoning_effort:
            fields["reasoning_effort"] = params.reasoning_effort
        merge_extra(fields, params.extra)
        return fields

    def complete(self, messages: List[Dict[str, Any]], tools: List[ToolSpec], params: SamplingParams,
                 system: Optional[str] = None, *, deadline_s: Optional[float] = None) -> ModelTurn:
        """One call. ``deadline_s`` bounds its total time (requests, retries, backoff and Retry-After waits);
        when it runs out a ``ModelDeadlineExceeded`` is raised."""
        body = self.build_body(messages, tools, params, system)
        if self._auth == "api-key":
            headers = {"api-key": self._api_key}
        else:
            headers = {"Authorization": f"Bearer {self._api_key}"}
        content = post_with_retries(
            self._http, self._url, headers=headers, body=body, query_params=self._query_params,
            provider=self.provider, secrets=[self._api_key], max_retries=self._max_retries, sleep=self._sleep,
            deadline_s=deadline_s, timeout_s=self._timeout_s, clock=self._clock,
        )
        return self._parse(content)

    def _parse(self, content: bytes) -> ModelTurn:
        data = load_json_body(content, self.provider)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelClientError("openai returned a response without choices")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        text = message.get("content")
        text = text if isinstance(text, str) else ""
        calls: List[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            args, args_error = _parse_arguments(fn.get("arguments"))
            calls.append(ToolCall(id=str(tc.get("id") or f"call_{idx}"), name=str(fn.get("name") or ""),
                                  args=args, args_error=args_error))
        finish = choice.get("finish_reason")
        stop_reason = finish if isinstance(finish, str) else ""
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip() and not calls:
            stop_reason = "refusal"
            text = text or refusal
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        out_details = usage.get("completion_tokens_details")
        in_details = usage.get("prompt_tokens_details")
        turn_usage = Usage(
            input_tokens=optional_int(usage.get("prompt_tokens")),
            output_tokens=optional_int(usage.get("completion_tokens")),
            cached_input_tokens=optional_int(in_details.get("cached_tokens")) if isinstance(in_details, dict) else None,
            reasoning_tokens=optional_int(out_details.get("reasoning_tokens")) if isinstance(out_details, dict) else None,
            model_calls=1,
        )
        return ModelTurn(text=text, tool_calls=calls, usage=turn_usage, stop_reason=stop_reason,
                         raw_sha256=sha256_bytes(content))


def _parse_arguments(raw: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """Tool arguments arrive as a JSON string. Returns ``(args, error)``: no arguments at all is a legal empty
    call; text that is not valid JSON, or JSON that is not an object, gives ``({}, <reason>)`` so the loop can
    tell the model. The raw string is dropped on purpose so garbled model output never reaches logs or errors."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    if not isinstance(raw, str):
        return {}, "arguments were not valid JSON"
    try:
        value = json.loads(raw)
    except ValueError:
        return {}, "arguments were not valid JSON"
    if not isinstance(value, dict):
        return {}, "arguments were not a JSON object"
    return value, None
