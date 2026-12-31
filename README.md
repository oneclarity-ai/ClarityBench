# ClarityBench

**Can an AI system answer questions about a company's real work, and say "this is not documented" when the answer is not there?**

ClarityBench tests exactly that. It gives an AI system the written record of one small software company (13,905 chat
messages, commits, meeting transcripts and tickets from about five and a half months), asks it 154 questions about that record,
and grades the answers. Some questions have an answer buried in one document, some need facts joined across several documents, and
about a third (53 of 154) have **no answer in the record at all**. For those the only correct reply is an honest "not documented".

> **Status: pre-release.** The data, tasks and grader are complete and one full run has been scored. A licence, a citation and a
> human review of the answers are still to come (see [What is not finished](#what-is-not-finished)).

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [What the benchmark measures, and why](#what-the-benchmark-measures-and-why)
3. [The dataset](#the-dataset)
4. [The tasks](#the-tasks)
5. [How a system is tested](#how-a-system-is-tested)
6. [How answers are graded](#how-answers-are-graded)
7. [Results in detail](#results-in-detail)
8. [Run it yourself](#run-it-yourself)
9. [What is in this repository](#what-is-in-this-repository)
10. [Limits and honest caveats](#limits-and-honest-caveats)
11. [Privacy and responsible use](#privacy-and-responsible-use)
12. [What is not finished](#what-is-not-finished)

---

## Results at a glance

One full run: **154 tasks, one trial each**, graded by the official judge. Two systems:

* **Bare Claude Sonnet 5.5**: the plain model with only the benchmark's `search` and `read` tools over the **raw** documents.
* **Crew + Sonnet 5.5**: OneClarity's own agent product (Crew) running on the same model, reading a **structured, summarised version**
  of the same record (storylines, daily sheets, meeting summaries). That structured record is OneClarity's, and it is **not part of this repository**.

| | Bare Sonnet 5.5 (raw documents) | Crew + Sonnet 5.5 (structured record) |
|---|---|---|
| **Headline pass rate** | **75.3%** (116 of 154) | **91.6%** (141 of 154) |
| Same run, default grading rule | 75.3% (116) | 85.7% (132) |

**How to read the two Crew numbers.** They are the same answers graded under two rules. On a "not documented" question Crew often
declines correctly and then adds a guess that it clearly labels as its own. The default rule counts that guess as a made-up answer
(wrong); the optional **Amendment 4** counts it as a valid decline. Nine answers differ (8 in `set01`, 1 in `set04`); nothing else
changes, and bare Sonnet is the same under both rules. Amendment 4 was written **after** the first results were seen. Always quote the
default number beside the 91.6%. The 154 tasks come from four sets that are normally reported separately; the pooled figure is a convenience.

What sits behind the headline:

* **"Not documented" questions (53):** Crew is far ahead. It got 44 right under the default rule and all 53 under Amendment 4;
  bare Sonnet got 22. Bare Sonnet kept searching 13,905 documents for an answer that is not there and ran out of its token budget on 31 trials (counted as failed).
* **Answerable questions (101):** bare Sonnet is ahead, 94 right against Crew's 88.
* So the two systems fail in opposite ways. A plain model under-declines and burns its budget; a system with a structured record declines well but sometimes loses detail that
  the summary did not keep.

Per-set numbers, composite scores and costs are in [Results in detail](#results-in-detail).

---

## What the benchmark measures, and why

Most AI benchmarks use public text. Real company work is different: it is spread over chats, commits, tickets and meetings; it is half
finished and full of shorthand; and the important fact is often **missing**. A system that sounds sure when it should say "I can't
find that" is dangerous in practice, so ClarityBench grades three things **separately**:

1. **Correctness.** Did the answer contain the right facts?
2. **Grounding.** Is what the system said backed up by what it actually read?
3. **Abstention.** When the answer is not in the record, did the system say so, instead of inventing one?

It also reports cost, time and the number of tool calls, because an answer that takes 40 searches is worth less than one that takes 4.

---

## The dataset

`dataset/corpus.jsonl` — 13,905 documents, 13.2 MB, 1 July to 17 December 2026, from one company.

| Kind | Count |
|---|---|
| Teams messages (DMs, group DMs, meeting chat) | 8,597 |
| GitHub commits | 4,146 |
| Meeting transcripts | 764 |
| Jira ticket signals | 398 |

People are pseudonyms (`user_01` … `user_20`). Secrets, company and infrastructure names, personal emails and every amount of money
were removed or masked, and descriptions of specific product weaknesses were made generic. Full description, fields and the cleaning
steps: **[dataset/README.md](dataset/README.md)**.

---

## The tasks

`tasks/` — four sets, 154 tasks, each one a question plus the right answer, the facts it must contain and the documents that hold them.

| Set | Tasks | What it tests |
|---|---|---|
| `set01_reviewed80` | 80 | The general set: fact lookups, causes, links across documents and many "not documented" questions |
| `set02_atlas_level` | 20 | Questions at the level a summary of the record keeps (who decided, what blocked, final status) |
| `set03_crew_strengths` | 29 | Written by design for what a system with a structured record should be good at. Not a general score |
| `set04_status_sequence` | 25 | How things changed over time: open, closed, stuck, who fixed what. A narrow set |

By kind: 26 fact lookups, 12 "why" questions, 63 questions that join facts across documents, and 53 "not documented" questions.
The "not documented" questions are **near misses**: the right person, topic and period, with one detail missing.
Fields, examples and the known problems: **[tasks/README.md](tasks/README.md)** and **[tasks/KNOWN_ISSUES.md](tasks/KNOWN_ISSUES.md)**.

---

## How a system is tested

The benchmark, not the system, owns the documents and serves two tools:

* `search(words)` returns short snippets with their `doc_id`.
* `read(doc_id)` returns the whole document.

The system sees **only the question** and a one-line hint about the answer format. It never sees the right answer, the gold documents or
the category. Because the benchmark serves the tools itself, it observes every search and every document opened, so the retrieval
scores are measured, not self-reported. Every system runs under the same limits, which are written into the result:
in the full run, **40 tool calls**, 400,000 tokens, 20 turns and 600 seconds per question.

There are three ways to connect a system: a plain model through its API, an agent behind a small web service, or a Python adapter.
A conformance suite checks that an adapter follows the rules. See **[adapters/README.md](adapters/README.md)**.

---

## How answers are graded

* **Code first.** Yes/no, numbers and person ids are checked by code. A model judge decides only what code cannot.
* **The judge** (Claude Sonnet 5.5, with the same prompts for everyone) sees the question, the right answer, the required facts and the
  system's answer. For each required fact it says present or missing and quotes the matching words of the answer; a quote that is not
  really in the answer is ignored. An answer is correct only if **every** required fact is present and nothing contradicts the right answer.
* **"Not documented" tasks:** a clear decline is correct; an invented answer is a hallucination and is worse than saying nothing.
* **Audit:** a second model (gpt-5-mini) re-judges a random 20% of trials as a health check; it never changes a score.
* **Failures count.** A crash, a timeout or a budget stop is a failed trial. Nothing is dropped.
* **Optional composite:** +1 for a pass (scaled by an efficiency factor worth at most 20%), −0.5 for a wrong answer, 0 for no answer.

All of it, in simple words, with the exact rules: **[grading/README.md](grading/README.md)**; the full specification is
[grading/grading_spec.md](grading/grading_spec.md).

---

## Results in detail

One trial per task. "Default" is the official grading rule; "A4" adds Amendment 4 for the not-documented tasks.
The judge never failed to produce a verdict. Composite uses the A4 verdicts.

| Set | Bare Sonnet (default = A4) | Crew+Sonnet (default) | Crew+Sonnet (A4) | Composite: bare / Crew |
|---|---|---|---|---|
| `set01_reviewed80` (80) | 56 → **70.0%** | 66 → 82.5% | 74 → **92.5%** | 67.9 / 90.9 |
| `set02_atlas_level` (20) | 17 → **85.0%** | 18 → 90.0% | 18 → **90.0%** | 76.9 / 84.1 |
| `set03_crew_strengths` (29) | 21 → **72.4%** | 28 → 96.6% | 28 → **96.6%** | 67.9 / 94.2 |
| `set04_status_sequence` (25) | 22 → **88.0%** | 20 → 80.0% | 21 → **84.0%** | 87.1 / 77.9 |
| **All 154** | **116 → 75.3%** | 132 → 85.7% | **141 → 91.6%** | |

| Split | Bare Sonnet | Crew+Sonnet |
|---|---|---|
| Answerable (101): correct | 94 | 88 |
| "Not documented" (53): correct | 22 | 44 default, 53 with A4 |
| Trials stopped by the token cap | 31 | 0 |

Cost and speed (estimated from tokens and a price table; failed trials included in the cost). Agents' spend over all 154 tasks: about
INR 1,240 for bare Sonnet and INR 1,142 for Crew. Cost per correct answer:

| Set | Bare Sonnet | Crew+Sonnet |
|---|---|---|
| set01 | INR 13.3 | INR 7.5 |
| set02 | INR 5.3 | INR 9.0 |
| set03 | INR 11.8 | INR 8.4 |
| set04 | INR 7.1 | INR 9.0 |

Typical time on a passed trial was 7 to 10 seconds for bare Sonnet and 17 to 21 seconds for Crew.

Things to know when reading these numbers:

* On `set04` Crew was lower than bare Sonnet. One of its trials was refused by the model's own safety filter (the questions are about security-test results) and counts as a failure.
* In the full run Crew made 8 labelled guesses on "not documented" questions in `set01` (default rule: wrong; A4: valid).
* The audit judge agreed with the main judge on every re-checked trial in half of the runs and on 67% to 92% in the other three, from only 3 to 12 re-checked trials each.
* One trial per task: one question is worth 1 to 5 points of a set. A difference of a few points is not evidence of a better system.
* `set03` was written for the structured record's strengths, so its Crew result says little about general ability.

---

## Run it yourself

Needs Python 3.13 and an API key for the model you want to test.

```bash
pip install -r requirements.txt
python3 run_eval.py --validate-only --tasks tasks/set01_reviewed80/tasks.jsonl     # prints "Data OK."

# 1. run a model on a set (key in .env.agent: ANTHROPIC_API_KEY, or OPENAI_API_KEY)
python3 run_eval.py run --model anthropic:<model-id> --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01 \
    --trials 1 --concurrency 2 --max-tool-calls 40 --max-total-tokens 400000 --max-turns 20 --timeout-s 600

# 2. grade it (judge credentials in .env; see GETTING_STARTED.md)
python3 run_eval.py grade --run-dir results/<run-name> --tasks tasks/set01_reviewed80/tasks.jsonl --judge llm
python3 run_eval.py grade ... --abstention-headline        # optional Amendment 4 (report the default score beside it)

# 3. compare two runs, with error bars and a paired test
python3 run_eval.py compare --run-a results/<A> --run-b results/<B> --tasks tasks/set01_reviewed80/tasks.jsonl
```

Running and grading are separate steps so your system's key and the judge's key never meet. `grade --judge none` runs only the code
checks and needs no keys. The complete guide, including an agent behind a web service and a Python adapter, is
**[GETTING_STARTED.md](GETTING_STARTED.md)**. Each run writes one `run.json` with a manifest (hashes of the data, tools and code, the limits and the
arguments), so two runs can be checked for comparability.

---

## What is in this repository

```
README.md                  this file
GETTING_STARTED.md         install, run, grade, compare, read the results
dataset/                   the raw documents (corpus.jsonl) and their guide
tasks/                     the 154 tasks in four sets, and the known issues
grading/                   the grading code and the guide to it (judge, code checks, composite score, full spec)
adapters/                  how a system plugs in: contract, tool loop, model clients, HTTP agent, guides
conformance/               tests that prove an adapter follows the rules
examples/                  a complete example agent behind a web service
corpus_tools/              the engine behind search/read, the tool-call cap and document hiding
harness/                   the runner, manifests, citations, statistics, comparison and pricing
pricing/                   the price table used for cost estimates
scripts/                   data-preparation tools (scrub and mask the documents) and helpers
run_eval.py, schemas.py    the command-line entry point and the data contracts
```

---

## Limits and honest caveats

* **The answers have not been reviewed by a person.** A model wrote the questions and facts; code and a second model checked them. Expect a few wrong answers. One task (`s3_005`) was answered wrongly by both systems and is being re-checked.
* **One company, one period.** The results are about this kind of record, not companies in general.
* **One trial per task** and small sets. Treat differences of a few points as noise.
* **The Crew arm cannot be re-run from this repository.** The Crew adapter, its mock record server and the structured record it reads are OneClarity's and are not published here. Crew's numbers are reported by OneClarity; every other system can be run with the three routes above.
* **The two systems read different documents.** The structured record that Crew reads is a summarised sample and is not released; a comparison between the two is a comparison between *systems*, not between models.
* **Amendment 4 was written after the first results.** The default number is always reported beside it.
* **The judge is a model.** A second model audits a sample, and a self-test shows it catches planted mistakes, but nobody has measured how often it agrees with a person on subtle answers.
* **The tasks' right answers are public in this repository.** If you train on this repository you can memorise them. Do not let a system you want to compare see the `tasks/` folder.
* **Models may refuse some questions** (about security-test results) with their own safety filter. That counts as a failed trial.

---

## Privacy and responsible use

The documents come from real work and were cleaned before release (people pseudonymised, secrets replaced, company and
infrastructure names masked, money scaled, personal remarks removed). A few first names in lower-case chat may remain. If you find
something that should not be public, please report it and it will be removed. Do not try to identify people or the company behind the data.

---

## What is not finished

* A licence for the code and the data (to be decided by OneClarity) and a citation file.
* A human review of the tasks' answers, and repeating the full run with several trials per task.
* Results for other systems than the two above, so that the benchmark can be shown to separate more than two models.
* `SECURITY.md`, `CONTRIBUTING.md` and automatic tests on every change.
