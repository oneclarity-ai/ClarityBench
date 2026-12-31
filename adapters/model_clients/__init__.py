"""Thin, provider-neutral model clients and the factory that builds them from an allowlisted env mapping."""

from __future__ import annotations

from typing import Mapping

from adapters.model_clients.anthropic_client import AnthropicClient
from adapters.model_clients.base import (
    ModelClient, ModelClientError, ModelDeadlineExceeded, ModelTurn, SamplingParams, ToolCall,
)
from adapters.model_clients.openai_compat_client import OpenAICompatClient

__all__ = [
    "AnthropicClient", "OpenAICompatClient", "ModelClient", "ModelClientError", "ModelDeadlineExceeded", "ModelTurn",
    "SamplingParams",
    "ToolCall", "build_model_client",
]


def build_model_client(spec: str, env: Mapping[str, str], *, prompt_caching: bool = False) -> ModelClient:
    """Build a client from ``"anthropic:<model>"`` or ``"openai:<model>"``.

    Reads ONLY the mapping it is given (never ``os.environ`` and never a file): ``ANTHROPIC_API_KEY`` (+ optional
    ``ANTHROPIC_BASE_URL``) or ``OPENAI_API_KEY`` (+ optional ``OPENAI_BASE_URL``, ``OPENAI_AUTH`` = ``bearer`` | ``api-key`` and ``OPENAI_API_VERSION`` for
    Azure OpenAI deployments). Errors name the variable, never
    its value. ``prompt_caching`` (anthropic only): see ``AnthropicClient``; refused for other providers.
    """
    provider, sep, model = spec.partition(":")
    provider, model = provider.strip().lower(), model.strip()
    if not sep or not model:
        raise ValueError(f"model spec must look like '<provider>:<model>' (got {spec!r}); providers: anthropic, openai")
    if provider == "anthropic":
        key_var, url_var = "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"
    elif provider == "openai":
        key_var, url_var = "OPENAI_API_KEY", "OPENAI_BASE_URL"
    else:
        raise ValueError(f"unknown model provider {provider!r}; providers: anthropic, openai")
    api_key = (env.get(key_var) or "").strip()
    if not api_key:
        raise ValueError(f"{key_var} is not set")
    base_url = (env.get(url_var) or "").strip()
    kwargs = {"base_url": base_url} if base_url else {}
    if prompt_caching and provider != "anthropic":
        raise ValueError("prompt caching can only be switched on for anthropic: models (OpenAI-compatible endpoints cache on their own)")
    if provider == "anthropic":
        return AnthropicClient(api_key, model, prompt_caching=prompt_caching, **kwargs)
    auth = (env.get("OPENAI_AUTH") or "").strip().lower()
    if auth:
        if auth not in ("bearer", "api-key"):
            raise ValueError("OPENAI_AUTH must be 'bearer' or 'api-key'")
        kwargs["auth"] = auth  # Azure OpenAI wants the key in an api-key header
    version = (env.get("OPENAI_API_VERSION") or "").strip()
    if version:
        kwargs["query_params"] = {"api-version": version}
    return OpenAICompatClient(api_key, model, **kwargs)
