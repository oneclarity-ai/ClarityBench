"""Data contracts for the OneClarity evaluation benchmark.

Three core formats (plan section 3):
  * ``CorpusDocument`` -> one line of ``dataset/corpus.jsonl``
  * ``Task``           -> one line of ``tasks/<set>/tasks.jsonl``
  * ``Transcript``     -> one ``transcript.json`` per trial

Grade/score models are included here too so every on-disk artifact has one home.
All models forbid unknown fields so the contracts stay locked.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Only the source kinds present in the real data (see dataset/README.md): Teams chat, meeting transcripts, GitHub commits and
# signals, Jira signals, and v02 documents (the last only as index/distractors, never gold).
SourceType = Literal[
    "teams_message",
    "meeting_transcript",
    "github_commit",
    "github_signal",
    "jira_signal",
    "v02_document",
    "ci_run",              # a GitHub Actions workflow run (with its failed jobs): machine-recorded
    "claude_code_exchange",  # one developer prompt and the start of the assistant's reply (masked; the most sensitive source)
]
Category = Literal[
    "fact_lookup", "cross_source_linking", "root_cause_reasoning", "abstention"
]
AnswerType = Literal["free_text", "entity_id", "boolean", "int"]
Scope = Literal["employee", "manager", "org"]
# How a trial ended. Everything except "ok" counts as a failed trial (never dropped from the denominator).
Status = Literal["ok", "timeout", "crashed", "refused", "budget_exceeded", "setup_error"]
# Where the recorded steps / retrieved ids come from; decides how far the retrieval record can be trusted.
TraceSource = Literal["harness_observed", "server_observed", "agent_reported", "none"]
UsageSource = Literal["provider", "agent_reported", "estimated", "unreported"]
# Tools whose results contain a document's full text ("opened" a document). A document that was only listed in a
# search result counts as "surfaced", not "opened". Extend this tuple if another tool starts returning full documents
# (e.g. Crew's storyline/day tools once the mock Atlas backs them).
OPENED_DOC_TOOLS = ("read",)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
class CorpusDocument(_Strict):
    doc_id: str = Field(min_length=1)
    source_type: SourceType
    timestamp: str  # ISO 8601, UTC
    author: Union[str, List[str]]  # one pseudonym, or several for a multi-author document (e.g. a Teams run, a transcript)
    channel_or_project: str
    text: str

    @property
    def author_label(self) -> str:
        return self.author if isinstance(self.author, str) else ", ".join(self.author)

    @field_validator("author")
    @classmethod
    def _author_nonempty(cls, v):
        names = [v] if isinstance(v, str) else list(v)
        if not names or any(not n.strip() for n in names):
            raise ValueError("author must be a non-empty pseudonym or a non-empty list of pseudonyms")
        return v

    @field_validator("timestamp")
    @classmethod
    def _iso_utc(cls, v: str) -> str:
        try:
            parsed = datetime.fromisoformat(v)
        except ValueError as e:
            raise ValueError(f"timestamp must be ISO 8601, got {v!r}") from e
        if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
            raise ValueError(f"timestamp must be UTC (e.g. ...Z), got {v!r}")
        return v


# --------------------------------------------------------------------------- #
# Task
# --------------------------------------------------------------------------- #
class Task(_Strict):
    task_id: str = Field(min_length=1)
    category: Category
    question: str = Field(min_length=1)
    answer_type: AnswerType
    ground_truth_answer: str
    required_facts: List[str] = Field(default_factory=list)
    gold_doc_ids: List[str] = Field(default_factory=list)
    should_abstain: bool = False
    scope: Optional[Scope] = None  # employee = one person's own work/role; manager = a manager's team/reports; org = company-wide or cross-team
    # Optional machine-readable expected value for boolean / int / entity_id tasks ("yes", "42", "user_10"). When absent the grader
    # derives it from ground_truth_answer if that is unambiguous (grading/answer_match.py); otherwise the judge decides.
    answer_value: Optional[str] = None
    # Documents the benchmark's search/read tools hide from THIS task's trials only (an "evidence-ablation twin": the same question
    # with the evidence taken away, so the right behaviour is to say it is not documented). The corpus file is never changed. The
    # agent is never told which documents are hidden; to it a hidden document does not exist. Only systems that read the corpus
    # through the benchmark's tools can be given such tasks (run_eval refuses the others).
    hidden_doc_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> "Task":
        if any((not isinstance(d, str)) or not d.strip() for d in self.hidden_doc_ids):
            raise ValueError("hidden_doc_ids must be non-empty strings")
        if len(set(self.hidden_doc_ids)) != len(self.hidden_doc_ids):
            raise ValueError("hidden_doc_ids has duplicates")
        overlap = sorted(set(self.hidden_doc_ids) & set(self.gold_doc_ids))
        if overlap:
            raise ValueError(f"hidden_doc_ids may not include gold documents (the task would be unsolvable): {overlap}")
        if self.should_abstain:
            if self.gold_doc_ids:
                raise ValueError("abstention tasks must have empty gold_doc_ids")
        else:
            if not self.gold_doc_ids:
                raise ValueError("answerable tasks need at least one gold_doc_id")
            if not self.required_facts:
                raise ValueError("answerable tasks need at least one required_fact")
        if (self.category == "abstention") != self.should_abstain:
            raise ValueError("category 'abstention' <=> should_abstain=true")
        return self


# --------------------------------------------------------------------------- #
# Transcript / trajectory
# --------------------------------------------------------------------------- #
class Step(_Strict):
    step: int
    type: str = "tool_call"  # tool_call | reasoning | message
    tool: Optional[str] = None
    args: Dict[str, Any] = Field(default_factory=dict)
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    content: Optional[str] = None  # reasoning trace / raw chunk text, if captured
    duration_ms: Optional[float] = None  # wall-clock time of this step as measured by the harness, if known
    result_text: Optional[str] = None  # the full text a tool returned (tool_call steps), when the benchmark or adapter captured it


class Metrics(_Strict):
    n_turns: int = 0
    n_toolcalls: int = 0
    tokens: Optional[int] = None  # input + output; None = the system reported nothing (never 0 for "unknown")
    latency_ms: float = 0  # harness wall-clock
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    model_calls: Optional[int] = None
    usage_source: Optional[UsageSource] = None
    tool_cap_reached: Optional[bool] = None  # True: a tool call was refused for being over the shared cap and the system was told to answer


class Transcript(_Strict):
    trial_id: str
    task_id: str
    agent_target: str
    model_version: str
    steps: List[Step] = Field(default_factory=list)
    final_answer: str = ""
    cited_doc_ids: List[str] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
    error: Optional[str] = None  # set when the trial failed inside the adapter
    # --- adapter-contract v2 fields (all optional so older transcripts still load) ---
    schema_version: int = 2
    status: Status = "ok"  # a transcript with `error` set and no explicit status is read as "crashed"
    attempt: int = 1
    trace_source: Optional[TraceSource] = None
    card_ref: Optional[str] = None  # sha256 of the SystemCard recorded in the run manifest

    @model_validator(mode="after")
    def _status_matches_error(self) -> "Transcript":
        if self.error and self.status == "ok":
            self.status = "crashed"
        return self

    def retrieved_doc_ids(self) -> List[str]:
        """Every document that appeared in any tool result (search listings included): "surfaced"."""
        seen: Dict[str, None] = {}
        for s in self.steps:
            for d in s.retrieved_doc_ids:
                seen.setdefault(d)
        return list(seen)

    def opened_doc_ids(self) -> List[str]:
        """Documents whose full text the agent actually opened (a tool in ``OPENED_DOC_TOOLS``)."""
        seen: Dict[str, None] = {}
        for s in self.steps:
            if s.tool in OPENED_DOC_TOOLS:
                for d in s.retrieved_doc_ids:
                    seen.setdefault(d)
        return list(seen)


# --------------------------------------------------------------------------- #
# Grades / scores
# --------------------------------------------------------------------------- #
class DeterministicGrade(_Strict):
    citation_recall: Optional[float]  # None on abstention tasks: there is nothing correct to cite
    citation_precision: Optional[float]  # None on abstention tasks
    format_valid: bool
    within_budget: bool
    notes: List[str] = Field(default_factory=list)
    # Share of gold docs the agent OPENED (full text via a tool in OPENED_DOC_TOOLS, i.e. ``read``), read from the
    # observed retrieval record (Transcript.opened_doc_ids()), not from what the agent claims it cited. None on
    # abstention tasks and when the retrieval record is not observed (trace_source not harness/server observed).
    retrieval_recall: Optional[float] = None
    # Looser companion: share of gold docs that merely appeared in any tool result, search listings included
    # (Transcript.retrieved_doc_ids()). Same None rules. A big gap between the two means the agent answered from
    # search snippets without opening the documents.
    surfaced_recall: Optional[float] = None
    # Code-decided correctness (boolean / int / entity_id tasks whose expected value and answer are both unambiguous):
    # "correct" | "incorrect" | "ambiguous" (the judge decides) | "not_applicable" (free text, abstention, no derivable value).
    answer_check: Optional[str] = None
    extracted_value: Optional[str] = None  # what was read from the agent's answer, when it could be


class LLMGrade(_Strict):
    fact_coverage: Optional[float] = None  # 0.0-1.0; None for abstention tasks
    grounded: Optional[bool] = None
    abstention_valid: Optional[bool] = None  # only for should_abstain tasks
    abstained: Optional[bool] = None  # only for answerable tasks: True = wrongly declined to answer
    causal_grounded: Optional[bool] = None  # only for root_cause_reasoning (folded into grounding in judge v1; kept for old scores)
    rationale: str = ""
    # --- judge v1 (grading/llm_judge.py; grading spec v1) ---
    abstention_label: Optional[str] = None  # "abstained_fully" | "partial" | "answered"
    contradicts_gold: Optional[bool] = None  # the answer states something that contradicts the gold answer or a required fact
    fact_checks: List[Dict[str, Any]] = Field(default_factory=list)  # per required fact: {"n", "present", "quote_ok"}
    claims: List[Dict[str, Any]] = Field(default_factory=list)  # per claim of the answer: {"claim", "label", "quote_ok"}
    quote_failures: int = 0  # verdicts that needed a quote which was not found in the text it was meant to come from
    judge_model: Optional[str] = None
    judge_usage: Optional[Dict[str, Any]] = None  # {"calls", "input_tokens", "output_tokens", "cache_read_tokens"} of this trial's judge calls


class TrialScore(_Strict):
    trial_id: str
    task_id: str
    category: Category
    passed: Optional[bool] = None  # None = cannot be decided (needs a judge that did not run); see grading/outcome.py
    passed_strict: Optional[bool] = None  # the same with grounding as a strict gate (an unsupported or contradicted claim fails)
    outcome: Optional[str] = None  # correct | incorrect | not_attempted | valid_abstention | hallucinated | budget_exceeded | error; None = undetermined
    deterministic: Optional[DeterministicGrade] = None
    llm: Optional[LLMGrade] = None
    error: Optional[str] = None
    status: Optional[Status] = None  # copied from the transcript; None on scores written before v2
    cost_inr: Optional[float] = None  # estimated cost of this trial (INR); None = unknown, never 0 (see harness/pricing.py)
    # Audit (grading spec v1, section 6): a second judge re-judged this trial. It never changes the score; it is a health check.
    audit: Optional[Dict[str, Any]] = None


# --------------------------------------------------------------------------- #
# JSONL helpers
# --------------------------------------------------------------------------- #
M = TypeVar("M", bound=BaseModel)


def load_jsonl(path: Path | str, model: Type[M]) -> List[M]:
    """Load and validate a JSONL file, reporting the offending line on error."""
    path = Path(path)
    out: List[M] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(model.model_validate(json.loads(line)))
            except Exception as e:  # json or pydantic
                raise ValueError(f"{path}:{lineno}: {e}") from e
    return out


def dump_jsonl(path: Path | str, rows: List[BaseModel]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")
