# Known issues with the tasks (28 Dec 2026)

Read this before quoting a score.

## Not yet reviewed by a person
The questions, facts and answers were written by a language model and checked by code and by a second model. **No person has reviewed
them.** Expect a few wrong or arguable answers. Please report them.

## Tasks removed before release
Six tasks were dropped because the two kinds of system could not fairly be asked the same thing, or the stored answer was wrong:

| Task | Why |
|---|---|
| `s3_030`, `s4_019` | Ask who fixed a severe finding. The fix is recorded in one source and not in the other |
| `s4_020`, `s4_030` | The stored answer ("not documented") was wrong: the raw documents do state the fix or the figures |
| `s4_025` | The stored answer conflicts with a 16 December brief that says the pull request was approved |
| `s4_010` | Ambiguous: several efforts fit "the on-prem client-testing readiness effort" |

Lesson, now a rule: before a "not documented" task is accepted, search the **whole** corpus for the asked detail.

## Tasks fixed before release
* `s3_005` now says "On 9 December" (a second day also matched). **Both systems still answered it wrongly in the full run, so its stored answer is being re-checked.**
* `s3_020` asks only the ClickUp part. The greeting part was finer than one of the sources keeps.

## Limits of what the sets can tell you
* **One company, one period.** See `dataset/README.md`.
* **A third of the tasks (53 of 154) are "not documented".** A system that declines too often scores well on them; one that always guesses scores badly. Look at the answerable and "not documented" results separately.
* **`set04_status_sequence` is narrow.** Most status questions come from one person's test results. The words "open", "closed" and "stuck" are defined by the question, not by any official rule.
* **`set03_crew_strengths` was designed for one kind of system** (one with a structured record). It is not a general score.
* **One question moves a set by 1 to 5 points.** The full run used one trial per question; run more trials before concluding a small difference is real.
* **Wording was changed after cleaning.** Five task texts were reworded when the documents were cleaned (masked amounts, generic wording for security findings: `pilot_v2_0010`, `v4_145`, `s3_017`, `s4_021`, `s4_029`), and `s3_005` and `s3_020` were rewritten. Earlier results on the old wording are not comparable.
* **A few model refusals.** A model's own safety filter can refuse to answer questions about security-test results. That counts as a failed trial, as it would for any user.
