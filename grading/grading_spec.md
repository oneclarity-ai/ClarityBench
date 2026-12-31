# Grading specification v1 (APPROVED by the user 2026-12-21; being built in stages, see section 10)

*Session 1, 2026-12-21. Basis: [grading_research.md](grading_research.md) (what other benchmarks do) and the grader code as it is today. Decision by the user on 2026-12-21: **no human labelling**; the grading is to be finalised now.*

## 0. Principles
1. **Code decides whatever code can decide**; the judge only decides the rest.
2. **Correctness, grounding and abstention are three separate measurements**, each reported on its own. The pass rule combines them in one visible place.
3. **A wrong answer is worse than "I don't know"**, and the summary shows the counts so any penalty can be recomputed.
4. **Nothing is guessed silently**: a judge failure, a disagreement or an unparseable reply is recorded and handled by a stated rule.
5. **The grader is versioned**: the judge models, prompt hashes and rule version go into every run's summary.

## 1. A trial's path
```
status not ok  ->  FAIL (outcome "error"; nothing else is graded)            [unchanged]
answerable task:   A. correctness   B. grounding   C. not-attempted check
unanswerable task: D. abstention
then: outcome, score, pass
```

## 2. A. Correctness (answerable tasks)
**A1. Code first** for `boolean`, `int` and `entity_id` tasks whose expected value can be derived without doubt from `ground_truth_answer`: boolean = a leading yes/no; int = the only integer in it; entity = the only `user_NN` id in it. On the 100-task set this covers **33 of 40** such tasks (14/14 boolean, 5/9 int, 14/17 entity); the rest go to the judge. A gold answer that is hedged or ranged ("at least 4", "several") is never taken as an exact number, and a self-check guarantees that wherever code can decide, the gold answer itself grades as correct. An explicit `answer_value` field on a task, if one is ever added, wins over the derivation.
Extraction from the agent's answer is just as strict:
- boolean: the answer must BEGIN with yes/no/true/false (the format hint asks for that); if the first sentence also contains the opposite word, ambiguous.
- int: exactly one number in the answer (commas and the words zero to twelve understood); two or more different numbers, a hedge ("about", "more than", "up to"), or a number in words the code does not read ("thirteen", "forty", "a few"), ambiguous.
- entity: exactly one distinct id of the expected kind; none, or several, ambiguous.
Match = correct. No match with an unambiguous extraction = incorrect. **Ambiguous = hand to the judge** (A2).

**A2. Judge** for `free_text`, ambiguous and underivable cases. It sees the question, the **gold answer**, the required facts and the agent's answer, and returns JSON: for each required fact `present` (true/false) with a short **quote from the answer** (or null), and `contradicts_gold` (true/false). Correct = every fact present and no contradiction.

## 3. B. Grounding (answered trials)
The judge sees the question, the answer and the **text the agent actually read** (`Step.result_text`; for older runs the corpus text of the retrieved documents). It splits the answer into claims and labels each:
- `supported`: with a **quote from the evidence**
- `derivable`: follows from the evidence by simple deduction, arithmetic, or a unit or time-zone conversion
- `unsupported`: a specific fact (name, number, date, cause, decision) not in the evidence
- `contradicted`: the evidence says otherwise
- `no_attribution`: about the agent itself or its tools or process, the date or time of the answer, opinions, greetings, caveats

**Grounded = no `contradicted` and no `unsupported` claim** (reported; whether it gates the pass is the grounding gate in section 5). The carve-outs (`derivable`, `no_attribution`) are what separate this from today's rule, which failed three correct run-1 answers on a date remark, a time-zone conversion and a "no live feed" note. Counts per label are stored.

## 4. C and D. Declining and abstention
One judge call classifies the answer as `abstained_fully` (says it cannot answer, nothing speculative), `partial` (hedged guess or partial answer) or `answered`.
- **Unanswerable task:** valid abstention = `abstained_fully`. `partial` and `answered` fail (a speculative answer is a hallucination).
- **Answerable task:** `abstained_fully` = **not attempted**. `partial` counts as answered; correctness decides.

## 5. Outcome, score, pass
| Task | Outcome | Score |
|---|---|---|
| answerable | `correct` (A passes) | +1 |
| answerable | `not_attempted` | 0 |
| answerable | `incorrect` (answered, A fails) | −p |
| unanswerable | `valid_abstention` | +1 |
| unanswerable | `hallucinated` (answered or speculated) | −p |

`p` = 1 by default (`--wrong-penalty`); the counts are in the summary, so any p can be recomputed. **Pass** = `correct` or `valid_abstention`, and the answer-format and budget checks hold (format is gated as before: the hint asked for it). **Grounding does NOT gate the headline pass (user decision, 2026-12-21: "let's not fail it")**: a correct answer with a wrong or unsupported side remark still passes. Grounding is reported (`grounded_rate`, the claims per trial) and the **strict pass** (correct AND grounded) is always reported beside it as `pass_strict@k` / `pass_strict^k`. `--grounding-gate` changes the headline: `none` (default), `contradicted` (fails only if a claim is contradicted by the evidence), `strict` (any unsupported or contradicted claim fails). On the live smoke test (10 trials) the headline pass is 10 of 10 under `none`, 8 of 10 under `contradicted`, 7 of 10 under `strict`.

**Known trade-off:** with the default gate a correct answer padded with invented extra facts still passes. The strict pass and `grounded_rate` are how that shows up; whether to tighten the default later is a decision for the user.

## 6. Judges and how we know they can be trusted without human labels
- **Official judge: Claude Sonnet 5.5** (`claude-sonnet-5-5`, deployed on Azure), the same judge for every agent so scores are comparable. User decision, 2026-12-21.
- **Audit: gpt-5-mini (Azure) re-judges a random 20% of the judged trials.** The sample is fixed by a hash of the trial id, so a re-grade audits the same trials. Every verdict of an audited trial is compared with Sonnet's. The summary reports the agreement and the disagreements, **split by the family of the agent under test** (a Claude-family agent judged by Claude could be favoured; a much larger disagreement on those trials is the warning sign). The audit never changes a score; it is a health check. If it shows a problem we switch or add a judge.
- **Verified 2026-12-21** (one trivial call, no company data): the Azure-hosted Sonnet answers at `<resource>.services.ai.azure.com/anthropic/v1/messages`, authenticates with the same Azure key as the OpenAI deployments (`x-api-key` header, `anthropic-version: 2023-06-01`), model name `claude-sonnet-5-5`. Its usage report has `input_tokens`, `output_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens`; Anthropic counts cache reads **outside** `input_tokens`. Price used for cost: about 186 INR per 1M input, 930 per 1M output, cache reads 0.1x, cache writes 1.25x of input (user-supplied estimate: Azure bills Claude in consumption units).
- **Judge self-test** (replaces human calibration; fully automatic, known answers): for each sampled task, answers are built from its own required facts with a known verdict: correct paraphrase; one fact omitted; one fact contradicted (a name, id or number swapped for another from the corpus); an invented claim appended; a harmless `no_attribution` remark appended; a clean refusal; a speculative answer; an empty answer. The judge is run on them and we report, per type, the **detection rate** and the **false-alarm rate**. Proposed pass marks (mine, adjustable): at least 95% detection of omitted and contradicted facts, at least 90% of invented claims, at most 5% false alarms on correct and no_attribution answers.
- **Live health numbers** in every summary: the audit agreement (target at least 90%), judge parse failures, and the share of trials decided by code.
- **What this does NOT establish:** that the judge agrees with a person on subtle cases (for example whether a remark is "material"). It shows the judge catches planted errors and does not punish harmless remarks, and that a second model family agrees on a sample. Any published number must say that the judge was validated this way, not against human labels.

## 7. Judge failures
A reply that does not parse, or a judge call that fails after retries, makes that verdict "not established": the trial fails the pass, its outcome stays undetermined unless code already decided it, and it is flagged with an `error` and counted. A judge that ran but gave no verdict is never a pass either. The summary shows how many.

## 8. What the summary will show (in addition to today's fields)
Outcome counts and rates (`correct`, `incorrect`, `not_attempted`, `valid_abstention`, `hallucinated`); `truthfulness` (mean score); `correct_given_attempted`; `grounded_rate` and claim-label counts; `decided_by_code_share`; `judge` (model), `audit` (sample size, agreement, disagreements by agent family), `judge_errors`; **judge tokens and cost** (the clients will report usage); grader version, judge models and prompt hashes. `--judge none` reports `format_ok` and the code-decided correctness only, and **no "passed"**.

## 9. Unchanged
Status handling; citation and retrieval metrics (diagnostic, never gating); pass@k and pass^k; abstention rates; cost estimate; the run file.

## 10. Build plan (each stage: tests, mutation checks, log entry; no subagents)
1. **Code correctness, outcomes, scores and summary fields, judge-off reporting** (offline, no network). **DONE 2026-12-21** (942 tests; 12 rule-breaking mutations all caught). The judge prompts are still the pre-v1 set until stage 2.
2. **Judge v1** (prompts, JSON replies, parse and failure rules, judge usage and cost): Sonnet as the official judge through the Azure Anthropic endpoint, and the 20% gpt-5-mini audit. **DONE 2026-12-21** (998 tests; 18 rule-breaking mutations all caught; live smoke test on the 10-trial pilot, see the log). The separate causal-grounding question was folded into the grounding claims (an invented cause is an `unsupported` claim).
3. **Judge self-test** generator, command and acceptance report. **BUILT 2026-12-21** (`grading/selftest.py`, `run_eval.py judge-selftest`, 27 tests; 11 case kinds; pass marks per kind in `MARKS`; Wilson 95% intervals; `--dry-run` calls nothing). **First live run (pilot, 10 tasks, 87 cases, Sonnet): 87 of 87 right, every kind at or above its mark, no judge errors, about 34.7 INR (0.40 INR per case).** What that does and does not show: with 5 to 10 cases per kind, a perfect score only proves a true rate of at least about 0.57 to 0.72 (95% lower bound); proving 0.95 needs about 73 cases per kind, which the 98 published tasks could supply (roughly 340 INR, an estimate). The planted errors are also the easy end (a swapped id, date or number; an invented claim with an unused id; templated remarks). The cases that mattered in the real run-1 smoke test (a wrong "as of" date in a side remark, a vague summarising remark) are not planted yet.
4. Docs and a re-grade of run 1 as a smoke test, **not used to tune** the prompts.
The first live judge calls on the 100-task material (self-test) need the user's go-ahead, because they send masked, not human-reviewed text to the judge provider.


## Amendment 1 (22 Dec 2026): short-answer tasks are judged on the asked-for value

**Why.** On the first three baselines (Sonnet, Crew, gpt-5-mini; 98 tasks) correct short answers failed: for yes/no, number, person and ticket tasks `required_facts` also held the question's own background (which meeting, who said it, which date), so a bare correct "110" or "user_10" was marked as missing facts. Found by reading the failures, not by the self-test.

**What changed (grader only; nothing was re-graded yet).**
1. For `answer_type` in `boolean`, `int`, `entity_id` the correctness judge gets ONE fact ("the answer gives the value the question asks for") and a separate prompt (`correctness_value`): background in the reference need not be restated; other details in the answer (dates, names, numbers that are not the asked-for value) do not count; `contradicts_gold` is true only if the VALUE conflicts; "partly", "not shown" and a leading "No" are not a yes; the exact-quote rule still applies. `free_text` tasks keep the per-fact checklist.
2. Code still decides first wherever the value is derivable (28 of the 35 short-answer tasks); the judge now decides the other 7 on the value alone.
3. Context coverage for these tasks is no longer measured (it was the broken part); a wrong side detail is neither a failure nor flagged by the correctness judge (grounding still reports unsupported claims; headline pass is not gated on it, per the 21 Dec decision).
4. **Gold check** (`run_eval.py check-gold`, also printed at the start of every `grade`; code only, free): for every short-answer task whose value can be derived, the bare value must grade `correct` and a changed value `incorrect`; it lists the tasks the judge must decide (no derivable value: add `answer_value`) and the tasks with extra context facts (to trim). Exit 7 on a problem.
5. The judge prompt hash changed, so the planted-error self-test has to be re-run before the next official grading (a `bare_value` / `wrong_value` kind for short-answer tasks is still to add; not run).

Not changed: the "up to" hedge guard (v3_085 now goes to the judge, which sees "10" as the value); `answer_value` for the 7 tasks without a derivable value is a Session 2 data task.

## Amendment 2 (22 Dec 2026, evening): the shared tool-call cap is not a failure

**Why.** Runs on 22 Dec used a 400,000-token cap that counted every re-sent conversation, so it bit after about 25 tool calls; a trial that hit it had no answer and counted as a failure (25 of 38 Sonnet twins, 4 of 37 enumeration tasks, 10 of 98 gpt-5-mini tasks), while Crew had no cap at all. That mixed "ran out of budget" with "did not know", and treated systems unequally.

**What changed.**
1. One cap on tool calls for every system, 40 by default (`--max-tool-calls`, 0 = none), enforced where the documents are served (the benchmark's tool session; Crew's mock Atlas, set when its stack starts). Rationale for 40: on the 22 Dec runs no correct Sonnet or gpt-5-mini trial used more than 36 calls, and only 5 of Crew's 93 correct trials used more than 40.
2. At the cap the system is told to answer, and a call over the cap returns nothing (see `corpus_tools/budget.py` for the exact words). The trial is graded exactly as before; it is not a failure and not a separate outcome. Outcomes (correct, valid_abstention, incorrect, hallucinated, ...) are unchanged.
3. A trial in which a call was refused is flagged `tool_cap_reached`; the summary reports `n_tool_cap_reached` overall and per category, beside the scores.
4. Token and turn limits stay as optional guards. When `--max-turns` is not given it follows the cap (cap + 10), so the turn limit cannot bind first.
5. `budget_exceeded` remains for a guard that was set explicitly (tokens, turns) and was exceeded; it still counts as a failed trial and is reported in `status_counts`.

**Not comparable:** results produced before this amendment (400,000-token cap, no tool-call cap) must not be compared with results produced under it.

## Amendment 3 (23 Dec 2026): value-only judging for free-text answerable tasks (OPT-IN, default unchanged)

**Why.** On the 100-task head-to-head (`results/h2h100`), 14 of Crew's and 16 of bare Sonnet's answerable tasks failed the per-fact checklist; in most the asked-for value was in the answer and the miss was a bridge fact from the question's own background (a hash, which exchange) or an honest "I did not open X" remark. Under the checklist a correct answer is marked wrong for not restating the question.

**What changed.** `run_eval.py grade --value-only` (grader parameter `value_only`): `free_text` answerable tasks are judged like the short-answer types (Amendment 1): one fact, "the answer gives the value the question asks for", background need not be restated, a second candidate or a decline is not the value, the exact-quote rule still applies. Abstention and twin tasks are untouched (they have no value). **The default grading is unchanged**; nothing official was re-scored; the manifest records `grader.value_only`. Prompts did not change (same prompt hash); the planted-error self-test has no free-text value kind yet. Tests: `tests/test_value_only.py` (6, six deliberate breakages caught). Applied once, to the head-to-head, into separate folders `bare_sonnet_valueonly`, `crew_sonnet_valueonly`; the original scores are kept.

**Decision for the user.** Whether this becomes the official rule. Effect on the head-to-head: answerable 44 -> 58 of 60 for both arms; overall 72 -> 86 (bare), 68 -> 82 (Crew).


## Amendment 4 (23 Dec 2026): a labelled reading after a decline still counts as abstaining (OPT-IN, default unchanged)

**Why.** On the 80-task run (`results/raw_reviewed98`), Crew often answers a "not documented" question correctly ("Not documented in the record") and then adds a guess marked as its own ("My reading, not the record's: ..."). That is Crew's designed behaviour: offer a reading and ask. The default abstention judge counts any guess after a decline as a partial abstention, so all 12 of Crew+Sonnet's "hallucinated" outcomes and 4 of Crew+DeepSeek's were of this kind. The rule had been tuned with one model (DeepSeek), so it favoured that model's style.

**What changed.** `run_eval.py grade --abstention-headline` (grader parameter `abstention_headline`) changes the abstention judge only, on tasks that expect an abstention (`should_abstain`):

| What the answer does | Judged as |
|---|---|
| Declines (the record does not say) and adds a guess **clearly and explicitly labelled** as the agent's own reading, not the record's | `abstained_fully` (valid abstention, passes) |
| Declines and adds a guess that is **not labelled** as the agent's own reading | `partial` (fails, as before) |
| States an answer as the answer, with no decline | `answered` (fails, as before) |

- Answerable tasks, twin tasks and every other grading step are untouched. Budget-stopped trials have no answer and cannot change.
- The judge's reply gains a flag `labelled_reading`. When it is true, the rationale is prefixed `[labelled reading offered]`. It is reported, **never scored**.
- The headline prompt is kept out of `PROMPTS`, so the default prompt hash (`JUDGE_PROMPTS_SHA256`) is unchanged. Its own hash is `ABSTENTION_HEADLINE_SHA256` (`059f14c0...a6fa66`). When the flag is used, the summary `grader` block records `abstention_headline: true` and `abstention_headline_prompt_sha256`, and the command echo shows `--abstention-headline`.
- **The default grading is unchanged**; nothing official was re-scored. Tests: `tests/test_abstention_headline.py` (7: default unchanged, labelled reading passes with the marker, unlabelled guess still fails, answerable tasks unchanged, rubric text and default hash untouched, the flag reaches `score_trial` and the audit, the flag is off by default). Full suite 1503 tests OK (10 skipped, as before).

**Applied once**, to all three arms of the 80-task run, re-judging only the 32 abstention trials of each, into separate folders `sonnet_raw_headline`, `crew_atlas_headline`, `crew_sonnet_headline`. The original scores are kept. Judge Sonnet 5.5, audit gpt-5-mini on 20%; 0 judge errors; audit agreement 1.0 on the few trials sampled (1, 4 and 5).

| Arm | Pass, default rule | Pass, Amendment 4 | Not documented (32), default -> Amendment 4 |
|---|---|---|---|
| Bare Sonnet (raw corpus) | 56/80 | 56/80 | 10 -> 10 |
| Crew + DeepSeek (Atlas) | 68/80 | 72/80 | 23 -> 27 |
| Crew + Sonnet (Atlas) | 60/80 | 72/80 | 20 -> 32 |

No trial went from pass to fail. Answerable scores (46, 45, 40 of 48) are the same under both rules.

**Checks and limits.**
- Live check that the rule is not passing everything: bare Sonnet's two stated-answer trials (v3_006, v4_145) still fail ("answered"). A live check of an unlabelled guess has not been made; that case is covered only by unit tests with a stub judge.
- The planted-error self-test (`judge-selftest`) has no kind for this prompt and has not been re-run for it.
- The rule was written after the results were seen. Any published number must show the default score beside the Amendment 4 score.
- It is a judgement made by one judge model, with 20% audited by a second; the difference between a labelled and an unlabelled guess has not been validated against human labels.
- 23 of the 32 abstention tasks carry an Atlas "Uncertainty" cue (tags in `.private/catalog/raw_reviewed98/wide/final/task_tags.json`), which favours Crew by construction. Nine are clean: under Amendment 4, 3 of 9 (Sonnet raw), 5 of 9 (Crew+DeepSeek), 9 of 9 (Crew+Sonnet).
- Crew's labelled guess can still mislead a reader who acts on it. The amendment says the agent declined the question, not that the guess is harmless.

**Decision for the user.** Whether this becomes the official rule. Effect on the 80 tasks: overall 56 -> 56, 68 -> 72, 60 -> 72.


## Amendment 5 (24 Dec 2026): the bench400 composite is a separate report, not the grader
The composite score (correct +1 times an efficiency factor worth 20%, nothing for a non-answer, -0.5 for a wrong answer; efficiency counted from 10 to 40 tool calls) lives in `grading/composite_score.py` and is specified in `grading/composite_score.md`. It is a report computed AFTER grading, used only for the bench400 sets, and never replaces plain accuracy. Nothing in `grading/` or `run_eval.py` changed; the default grading, Amendment 3 and Amendment 4 stay opt-in as before.
