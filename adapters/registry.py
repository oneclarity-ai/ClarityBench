"""Adapter registry: turn ``--adapter`` / ``--model`` arguments into an adapter object.

* a builtin name (``crew``)                           -> the Crew adapter behind a ``LegacyAdapterShim``;
* ``package.module:Name`` (class, factory or object)   -> imported; a v2 adapter is used as is, a v1 adapter is wrapped in
  the shim. Classes and factories are called with no arguments;
* ``build_model_adapter("anthropic:<model>" | "openai:<model>", env, corpus_path)`` -> ``ToolLoopAgent`` over a
  provider client, for ``--model``;
* ``build_http_adapter(url, env, ...)`` -> ``HttpAgentAdapter`` for an agent behind the HTTP contract, for ``--http-agent``.

Everything heavy is imported lazily so importing this module costs nothing and works before the other pieces exist.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable, Dict, Mapping, Optional

from adapters.legacy import LegacyAdapterShim

MODEL_PROVIDERS = ("anthropic", "openai")


def _crew() -> Any:
    from integrations.crew.adapter import CrewAdapter

    v1 = CrewAdapter()
    cfg = getattr(v1, "config", None)
    return LegacyAdapterShim(
        v1,
        trace_source="server_observed",  # the steps are the mock Atlas's own call log
        timeout_s=getattr(cfg, "timeout_s", None),
        tool_profile="atlas-record-v02",
    )


BUILTINS: Dict[str, Callable[[], Any]] = {"crew": _crew}


def is_v2(obj: Any) -> bool:
    return all(callable(getattr(obj, n, None)) for n in ("card", "prepare", "run"))


def is_v1(obj: Any) -> bool:
    return callable(getattr(obj, "run", None)) and hasattr(obj, "name") and hasattr(obj, "model_version")


def _wrap(obj: Any, spec: str) -> Any:
    if is_v2(obj):
        return obj
    if is_v1(obj):
        return LegacyAdapterShim(obj)
    raise TypeError(
        f"{spec!r} is neither a v2 adapter (card/prepare/run) nor a v1 adapter (name, model_version, run(question, corpus_ref))"
    )


def load_adapter(spec: str) -> Any:
    """Builtin name or ``pkg.module:Name``; see the module docstring. Raises ValueError for a spec that names nothing."""
    spec = (spec or "").strip()
    if spec in BUILTINS:
        return BUILTINS[spec]()
    if ":" not in spec:
        raise ValueError(f"unknown adapter {spec!r}: builtin adapters are {sorted(BUILTINS)}; or use 'package.module:Name'")
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"bad adapter spec {spec!r}: expected 'package.module:Name'")
    try:
        target: Any = importlib.import_module(module_name)
    except ImportError as e:
        raise ValueError(f"cannot import adapter module {module_name!r}: {e}") from e
    for part in attr.split("."):
        try:
            target = getattr(target, part)
        except AttributeError as e:
            raise ValueError(f"module {module_name!r} has no {attr!r}") from e
    obj = target() if (inspect.isclass(target) or inspect.isroutine(target)) else target
    return _wrap(obj, spec)


def build_http_adapter(
    url: str,
    env: Mapping[str, str],
    *,
    provide_tools: bool = True,
    allow_external_corpus_access: bool = False,
    tool_server_host: str = "127.0.0.1",
) -> Any:
    """``--http-agent URL`` -> ``HttpAgentAdapter``. ``env`` holds only what was read from the agent env file (the token,
    ``HTTP_AGENT_TOKEN``). Raises ValueError for a bad URL or token; messages never contain the token."""
    from adapters.http_agent import build_http_agent_adapter  # lazy

    return build_http_agent_adapter(
        url, dict(env), provide_tools=provide_tools, allow_external_corpus_access=allow_external_corpus_access,
        tool_server_host=tool_server_host)


def build_model_adapter(
    spec: str,
    env: Mapping[str, str],
    corpus_path: Any = None,
    *,
    max_turns: Optional[int] = None,
    params: Any = None,
    no_tools: bool = False,
    closed_book_prompt: str = "guess",
    prompt_caching: bool = False,
) -> Any:
    """``anthropic:<model>`` / ``openai:<model>`` -> ``ToolLoopAgent`` over the matching client.

    ``no_tools=True`` builds the closed-book agent: no corpus tools, a closed-book system prompt (``closed_book_prompt``:
    "guess" or "neutral", see adapters/prompts.py). Nothing from the corpus reaches the model.

    ``env`` holds only the variables read from the agent env file. ``params``: an optional ``SamplingParams`` handed to the
    agent (None = the agent's defaults). ``corpus_path`` is accepted for interface stability
    (the tools reach the corpus through the run context). Raises ValueError for a malformed spec, ImportError while the
    model-client modules do not exist, and whatever the client raises for missing credentials (names, never values).
    """
    provider, _, model = (spec or "").partition(":")
    if provider not in MODEL_PROVIDERS or not model:
        raise ValueError(f"bad --model {spec!r}: expected '<provider>:<model>' with provider one of {list(MODEL_PROVIDERS)}")
    from adapters.model_clients import build_model_client  # lazy
    from adapters.prompts import CLOSED_BOOK_PROMPTS  # lazy
    from adapters.tool_loop import ToolLoopAgent  # lazy

    if closed_book_prompt not in CLOSED_BOOK_PROMPTS:
        raise ValueError(f"bad closed-book prompt {closed_book_prompt!r}: expected one of {sorted(CLOSED_BOOK_PROMPTS)}")
    client = build_model_client(spec, dict(env), **({"prompt_caching": True} if prompt_caching else {}))
    kwargs: Dict[str, Any] = {}
    if no_tools:
        kwargs["use_tools"] = False
        kwargs["system_prompt"] = CLOSED_BOOK_PROMPTS[closed_book_prompt]
    if max_turns is not None:
        kwargs["max_turns"] = max_turns
    if params is not None:
        kwargs["params"] = params
    return ToolLoopAgent(client, **kwargs)
