"""Tool-loop agent: lets a raw model (any ``ModelClient``) answer from the benchmark's search/read tools.

The loop is the whole "agent": ask the model, run the tool calls it makes through the trial's ``ToolSession``
(the benchmark's own record of what was retrieved), feed the results back, and stop when the model calls
``submit_answer`` (or answers in plain text). The model sees only the system prompt, the question (plus the
neutral answer-format hint) and the tools; nothing else from the trial spec ever reaches it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import time
from typing import Any, Dict, List, Optional, Tuple

from adapters.contract import (
    AgentOutput, RunContext, SystemCard, ToolResult, ToolSpec, TrialFailure, TrialRecorder, TrialSpec,
)
from adapters.model_clients.base import ModelClient, ModelDeadlineExceeded, SamplingParams, ToolCall
from adapters.prompts import SYSTEM_PROMPT_V1

SUBMIT_TOOL_NAME = "submit_answer"
SUBMIT_ANSWER_SPEC = ToolSpec(
    name=SUBMIT_TOOL_NAME,
    description=(
        "Submit your final answer and finish. Call this once, when you are done. "
        "Give the answer itself and the ids of the documents it relies on."
    ),
    parameters={
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "Your final answer."},
            "cited_doc_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of the documents your answer relies on.",
            },
        },
        "required": ["answer", "cited_doc_ids"],
    },
)

_USAGE_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "cache_write_tokens")

# A turn that ended for one of these reasons is not a complete reply, whatever text it carries.
_OUTPUT_LIMIT_STOPS = frozenset({"length", "max_tokens", "model_context_window_exceeded"})
_REFUSAL_STOPS = frozenset({"refusal", "content_filter"})


def _accepts_deadline(complete: Any) -> bool:
    """Does ``client.complete`` take the optional ``deadline_s`` keyword (or ``**kwargs``)? Older or hand-made
    clients may not; they are driven without it."""
    try:
        params = inspect.signature(complete).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD or
               (p.name == "deadline_s" and p.kind in (inspect.Parameter.KEYWORD_ONLY,
                                                      inspect.Parameter.POSITIONAL_OR_KEYWORD)) for p in params)


def _was_sent(effective: Dict[str, Any], name: str, value: Any) -> bool:
    """Is the requested ``temperature`` / ``reasoning_effort`` on the wire with the same value? Anthropic sends
    the effort as ``output_config.effort``, OpenAI as ``reasoning_effort``."""
    if effective.get(name) == value:
        return True
    config = effective.get("output_config")
    return name == "reasoning_effort" and isinstance(config, dict) and config.get("effort") == value


class ToolLoopAgent:
    """Implements ``contract.AgentAdapterV2`` for a raw model behind a ``ModelClient``."""

    needs_tools = True
    trace_source = "harness_observed"

    def __init__(
        self,
        client: ModelClient,
        *,
        name: Optional[str] = None,
        max_turns: int = 20,
        params: Optional[SamplingParams] = None,
        system_prompt: str = SYSTEM_PROMPT_V1,
        use_tools: bool = True,
    ) -> None:
        """``use_tools=False`` is the closed-book mode: no corpus tools, no tool session, and the model sees only the
        question (and ``submit_answer``). Nothing from the corpus ever reaches the provider; it measures how much of the
        benchmark can be answered without reading anything. Pair it with a closed-book system prompt."""
        self.client = client
        self.use_tools = use_tools
        self.needs_tools = use_tools
        self.trace_source = "harness_observed" if use_tools else "none"
        self.name = name or f"{client.provider}:{client.model}"
        self.model_version = client.model
        self.max_turns = max_turns
        self.params = params or SamplingParams()
        self.system_prompt = system_prompt
        self._pass_deadline = _accepts_deadline(getattr(client, "complete", None))
        self._bench_specs: Optional[List[ToolSpec]] = None
        self._tool_spec_sha256: Optional[str] = None
        self._closed = False

    # -- contract ------------------------------------------------------------
    def card(self) -> SystemCard:
        names = [s.name for s in (self._bench_specs or [])] + [SUBMIT_TOOL_NAME]
        params = self._card_params()
        return SystemCard(
            name=self.name,
            version=self.model_version,
            kind="model",
            provider=self.client.provider,
            model_id=self.client.model,
            tool_profile="bench-standard" if self.use_tools else "none",
            tools=names,
            tool_spec_sha256=self._tool_spec_sha256,
            system_prompt_sha256=hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest(),
            network="tools_only" if self.use_tools else "none",
            params=params,
        )

    def _card_params(self) -> Dict[str, Any]:
        """What the card records: the settings the client really sends (its ``effective_params``), plus
        ``max_turns``. If something requested was not sent (a temperature dropped for a reasoning model), the
        requested values are kept under ``requested`` so the difference is visible, never hidden. A client
        without ``effective_params`` (a test fake) is recorded as requested."""
        requested = dataclasses.asdict(self.params)
        effective_fn = getattr(self.client, "effective_params", None)
        if not callable(effective_fn):
            params = dict(requested)
        else:
            effective = effective_fn(self.params)
            params = dict(effective)
            if any(requested[name] is not None and not _was_sent(effective, name, requested[name])
                   for name in ("temperature", "reasoning_effort")):
                params["requested"] = requested
        params["max_turns"] = self.max_turns
        if getattr(self.client, "prompt_caching", False):
            params["prompt_caching"] = True  # cost only: the answers do not depend on it, but the record says how the run was made
        return params

    def prepare(self, ctx: RunContext) -> None:
        if not self.use_tools:  # closed book: the corpus is not used at all
            self._bench_specs = []
            self._tool_spec_sha256 = None
            return
        if ctx.tools is None:
            raise TrialFailure("setup_error", "ToolLoopAgent needs the benchmark corpus tools (RunContext.tools is None)")
        specs = list(ctx.tools.specs())
        if any(s.name == SUBMIT_TOOL_NAME for s in specs):
            raise TrialFailure("setup_error", f"corpus tools may not define a tool named {SUBMIT_TOOL_NAME!r}")
        self._bench_specs = specs
        self._tool_spec_sha256 = ctx.tools.spec_sha256

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    # -- one trial -----------------------------------------------------------
    def run(self, spec: TrialSpec, rec: TrialRecorder) -> AgentOutput:
        if self._bench_specs is None:
            raise TrialFailure("setup_error", "prepare() was not called before run()")
        if self.use_tools and spec.tools is None:
            raise TrialFailure("setup_error", "TrialSpec.tools is None; ToolLoopAgent needs a tool session")

        question = spec.question
        if spec.answer_format_hint:
            question += "\n\n" + spec.answer_format_hint
        messages: List[Dict[str, Any]] = [{"role": "user", "content": question}]
        tools = list(self._bench_specs) + [SUBMIT_ANSWER_SPEC]
        bench_names = {s.name for s in self._bench_specs}

        limit = self.max_turns
        if spec.limits.max_turns:
            limit = min(limit, spec.limits.max_turns)
        token_cap = spec.limits.max_total_tokens
        warned_unenforceable = False

        for _ in range(limit):
            self._check_deadline(rec)
            rec.model_turns += 1
            # NOTE: the tool list is deliberately NOT narrowed once the tool-call cap is used up. Anthropic binds each thinking block's
            # signature to the conversation prefix, tools included, so changing the tools mid-trial made the next request fail with
            # HTTP 400 ("Invalid signature in thinking block", seen 23 Dec on two Sonnet trials). A call over the cap is refused by the
            # tool session with a message that says to answer; the model-turn limit (cap + 10) bounds a model that ignores it.
            kwargs: Dict[str, Any] = {}
            left = rec.remaining_s()
            if self._pass_deadline and left is not None:
                kwargs["deadline_s"] = left
            try:
                turn = self.client.complete(messages, tools, self.params, system=self.system_prompt, **kwargs)
            except ModelDeadlineExceeded as e:
                raise TrialFailure("timeout", "the trial deadline passed during a model call") from e
            if rec.frozen:  # the harness gave up on this trial while the call was in flight: stop, run no tools
                raise TrialFailure("timeout", "the trial was abandoned")

            reported = any(getattr(turn.usage, f) is not None for f in _USAGE_FIELDS)
            rec.add_usage(turn.usage, "provider" if reported else "unreported")
            if turn.text:
                rec.step(type="message", content=turn.text)

            stop = (turn.stop_reason or "").lower()
            if stop in _REFUSAL_STOPS:
                raise TrialFailure("refused", f"the model refused or was filtered (stop_reason={stop})")
            if stop in _OUTPUT_LIMIT_STOPS:
                # Whatever came with this stop is cut off: never a final answer, never a tool call to run.
                raise TrialFailure("budget_exceeded", f"output limit reached (stop_reason={stop}); reply was cut off")
            if token_cap is not None:
                total = rec.usage.total_tokens
                if rec.incomplete_usage and not warned_unenforceable:
                    rec.note("max_total_tokens cannot be enforced exactly: some model calls reported no token usage")
                    warned_unenforceable = True
                if total is not None and total > token_cap:
                    raise TrialFailure("budget_exceeded", f"used {total} tokens, over the limit of {token_cap}")

            if not turn.tool_calls:
                if not turn.text.strip():
                    raise TrialFailure("crashed", f"empty reply from the model (stop_reason={turn.stop_reason or 'unknown'})")
                rec.note(
                    f"model replied without calling {SUBMIT_TOOL_NAME}; its text was taken as the final answer "
                    f"(stop_reason={turn.stop_reason or 'unknown'})"
                )
                return AgentOutput(final_answer=turn.text, cited_refs=[])

            calls, duplicates = self._unique_calls(turn.tool_calls)
            assistant: Dict[str, Any] = {
                "role": "assistant",
                "content": turn.text,
                "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in calls],
            }
            if turn.provider_content is not None and not duplicates:
                assistant["provider_content"] = turn.provider_content
            elif duplicates:
                rec.note(f"model repeated tool call ids ({len(duplicates)} duplicate call(s) not run)")
            messages.append(assistant)

            for call in calls:
                if call.id in duplicates:
                    messages.append(self._tool_message(call, ToolResult(
                        text="Error: duplicate tool call id in one turn; this call was not run. "
                             "Make each call once with its own id.", is_error=True)))
                    continue
                if call.name == SUBMIT_TOOL_NAME:
                    # a message step, not a tool_call step: n_toolcalls then counts only real corpus tool calls
                    rec.step(type="message", args=call.args, content=SUBMIT_TOOL_NAME)
                    if call.args_error:
                        submitted, error = None, self._args_error_text(call)
                    else:
                        submitted, error = self._read_submission(call.args, rec)
                    if submitted is not None:
                        return submitted
                    messages.append(self._tool_message(call, ToolResult(text=error or "Error: invalid answer.", is_error=True)))
                    self._check_deadline(rec)
                    continue
                result, duration_ms = self._run_tool(spec, call, bench_names)
                rec.step(type="tool_call", tool=call.name, args=call.args,
                         retrieved_doc_ids=result.retrieved_doc_ids, duration_ms=duration_ms,
                         result_text=result.text)
                messages.append(self._tool_message(call, result))
                self._check_deadline(rec)

        raise TrialFailure("budget_exceeded", f"no answer after {limit} model turns")

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _check_deadline(rec: TrialRecorder) -> None:
        # a frozen recorder means the harness already gave up on this trial: an abandoned worker must stop
        if rec.frozen or rec.expired():
            raise TrialFailure("timeout", "the trial deadline passed")

    @staticmethod
    def _unique_calls(calls: List[ToolCall]) -> Tuple[List[ToolCall], set]:
        """Give a repeated tool-call id within one turn a fresh, unique id so the provider history never holds
        duplicate ids. Returns the calls and the (new) ids of the duplicates, which are answered with an error
        and not run."""
        seen: set = set()
        out: List[ToolCall] = []
        duplicates: set = set()
        for c in calls:
            if c.id in seen:
                n = 1
                while f"{c.id}-dup{n}" in seen:
                    n += 1
                dup = ToolCall(id=f"{c.id}-dup{n}", name=c.name, args=c.args, args_error=c.args_error)
                duplicates.add(dup.id)
                seen.add(dup.id)
                out.append(dup)
            else:
                seen.add(c.id)
                out.append(c)
        return out, duplicates

    @staticmethod
    def _args_error_text(call: ToolCall) -> str:
        return (f"Error: the arguments for {call.name} could not be read: {call.args_error}. "
                f"Call {call.name} again with a valid JSON object of arguments.")

    @staticmethod
    def _tool_message(call: ToolCall, result: ToolResult) -> Dict[str, Any]:
        return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result.text,
                "is_error": bool(result.is_error)}

    @classmethod
    def _run_tool(cls, spec: TrialSpec, call: ToolCall, bench_names: set) -> Tuple[ToolResult, float]:
        if call.args_error:  # unreadable arguments: tell the model exactly that, never run the tool
            return ToolResult(text=cls._args_error_text(call), is_error=True), 0.0
        if call.name not in bench_names:
            known = ", ".join(sorted(bench_names | {SUBMIT_TOOL_NAME}))
            return ToolResult(text=f"Error: unknown tool {call.name!r}. Available tools: {known}.", is_error=True), 0.0
        start = time.perf_counter()
        try:
            result = spec.tools.call(call.name, call.args)  # type: ignore[union-attr]  # run() checked it
        except Exception as e:  # a broken tool must not end the trial; the model is told instead
            result = ToolResult(text=f"Error: the {call.name} tool failed ({type(e).__name__}).", is_error=True)
        duration_ms = (time.perf_counter() - start) * 1000.0
        return result, duration_ms

    @staticmethod
    def _read_submission(args: Dict[str, Any], rec: TrialRecorder) -> Tuple[Optional[AgentOutput], Optional[str]]:
        """Validate a ``submit_answer`` call. Returns (output, None) or (None, error text for the model).

        ``cited_doc_ids`` is coerced leniently and every coercion is noted in the recorder; a missing or blank
        ``answer`` is the only thing that sends the model back for another try."""
        answer = args.get("answer")
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            rec.note("submit_answer: answer was a number; converted to text")
            answer = str(answer)
        if not isinstance(answer, str) or not answer.strip():
            return None, "Error: submit_answer needs a non-empty string `answer`. Call it again with your answer."
        raw = args.get("cited_doc_ids")
        if raw is None:
            cited: List[str] = []
        elif isinstance(raw, str):
            rec.note("submit_answer: cited_doc_ids was a single string; treated as one id")
            cited = [raw]
        elif isinstance(raw, list):
            cited = [x for x in raw if isinstance(x, str)]
            if len(cited) != len(raw):
                rec.note(f"submit_answer: dropped {len(raw) - len(cited)} cited_doc_ids entries that were not strings")
        else:
            rec.note(f"submit_answer: cited_doc_ids had type {type(raw).__name__}, expected a list of strings; ignored")
            cited = []
        return AgentOutput(final_answer=answer, cited_refs=cited), None
