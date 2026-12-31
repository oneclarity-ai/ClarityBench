# grading/ — how answers are scored (in simple words)

This folder holds the **grading mechanism**: the code that decides whether an answer is right, and the documents that explain it.

| File | What it is |
|---|---|
| `README.md` | This guide: the grading explained simply |
| `grading_spec.md` | The full, exact specification (principles, rules, every amendment). Read it when you need the details |
| `composite_score.md` / `composite_score.py` | The optional "composite" score used for the full 154-task report: points, penalties and an efficiency bonus |
| `answer_match.py` | Code that checks short answers (yes/no, a number, a person id) without any model |
| `deterministic.py` | Code checks that need no model: was the answer in the right format, did the system stay inside its limits, which documents did it cite |
| `llm_judge.py` | The model judge: its prompts and how its replies are read |
| `outcome.py` | Turns all the checks into one result for each trial |
| `gold_check.py` | A free self-check of the tasks' own answers |
| `selftest.py` | A test of the judge itself, using planted wrong answers |

## The idea in one paragraph

An AI system is asked a question about the documents. It may search and read the documents, then it gives an answer. The grader compares
that answer with the **right answer** stored with the task. Code does everything code can do. A model, the **judge**, decides only the
rest. Being right, being backed up by what the system actually read, and saying "this is not documented" when it is not are three
separate things, and they are measured separately.

## What happens to one answer

1. **Did the trial finish?** If it crashed, timed out or ran out of budget, it fails. It is never thrown away, because a system must not look better by failing.
2. **Is the question one with a known answer?**
   * **Yes/no, a number, a person id:** code reads the value from the answer and compares it with the stored value. If the answer is unclear (two different numbers, "about 10"), the judge decides.
   * **A sentence ("free text"):** the judge is shown the question, the right answer and the list of **required facts**. For each fact it says present or missing and **quotes the words of the answer** that show it. A quote that is not really in the answer is ignored. The answer is correct only if **every** required fact is present and nothing contradicts the right answer.
3. **Is the question one where the right answer is "not documented"?** The judge decides whether the answer declined fully ("the record does not say"), or guessed, or answered.
4. **Is the answer backed up?** The judge is also shown the text the system actually read, and checks each claim: supported, follows by simple reasoning, unsupported, or contradicted. This is **reported, but it does not decide pass or fail**.

## The result of a trial

| Question is | Answer is | Result | Points |
|---|---|---|---|
| answerable | correct | `correct` | +1 |
| answerable | declined ("I can't find it") | `not_attempted` | 0 |
| answerable | wrong | `incorrect` | minus the penalty |
| "not documented" | a clear decline | `valid_abstention` | +1 |
| "not documented" | an invented answer (or a guess) | `hallucinated` | minus the penalty |
| any | crashed, timed out, over budget | `error` or `budget_exceeded` | 0, counted as failed |

A trial **passes** if it is `correct` or `valid_abstention`. A wrong answer is worse than "I don't know": the summary reports the counts so any penalty can be recomputed.

## Who the judge is, and how we know it behaves

* The official judge is **Claude Sonnet 5.5**, the same for every system, with the same prompts. The prompts are hashed and the hash is written into every result.
* A second, different model (**gpt-5-mini**) re-judges a random **20%** of the trials. The summary reports how often the two agree and lists the disagreements. It never changes a score; it is a health check. (In the full run the agreement was 1.0 on half the runs and lower on three runs, each based on only 3 to 12 re-checked trials.)
* `run_eval.py judge-selftest` builds answers with **known** mistakes (a fact left out, a name swapped, an invented claim added, a harmless remark, a refusal) and checks that the judge gives the right verdict. This shows the judge catches planted errors. **It does not prove the judge agrees with a person on subtle cases**; that has not been measured.
* If a judge reply cannot be read, that trial is marked as a judge error, counted, and judged again on its own. It is never silently passed.

## Two optional rules (off by default)

Both were written after seeing results, and the specification says so. Always report the default score beside any score that uses them.

* **Amendment 4, `--abstention-headline`.** On a "not documented" question, a system sometimes declines and then adds a guess that it clearly labels as its own ("the record does not say; my reading, not the record's, is ..."). By default that counts as `hallucinated`. With this switch it counts as a valid decline. The system still lost nothing by being honest about what is and is not in the record.
* **Amendment 3, `--value-only`.** Judge free-text answers on the one asked-for value instead of every background fact.

## The composite score (optional; used for the 154-task report)

On top of the grading, `composite_score.py` makes one number per set from the graded trials:

* a correct answer or valid decline earns **+1**, scaled by an efficiency factor: full credit up to **10 tool calls**, falling in a straight line to zero bonus at **40 calls**. Efficiency is worth at most 20% of a pass;
* a wrong answer costs **−0.5**;
* an empty answer, a budget stop or a crash scores **0**.

It prints accuracy, cost per correct answer, the share of money spent on failed trials, and typical time and tokens **beside** the composite, not inside it.
Details and the reasons for each number are in `composite_score.md`.

## How to run it

```bash
# 1. run a system (see ../README.md and ../GETTING_STARTED.md)         -> results/<run>/run.json
# 2. grade the run. Needs the judge's credentials in .env (see GETTING_STARTED.md)
python3 run_eval.py grade --run-dir results/<run> --tasks tasks/set01_reviewed80/tasks.jsonl --judge llm
python3 run_eval.py grade ... --abstention-headline                     # the optional rule above
# 3. the composite score (optional)
python3 grading/composite_score.py --run-dir results/<run>
# 4. compare two runs, with error bars and a paired test
python3 run_eval.py compare --run-a results/<run A> --run-b results/<run B> --tasks tasks/set01_reviewed80/tasks.jsonl
```

Running and grading are **separate steps**, so the key of the system under test and the key of the judge never meet in one process.
`python3 run_eval.py grade --judge none` runs only the code checks and needs no keys.

## Reading `summary.json`

The main fields: `pass@1` (share of tasks passed), the counts of each outcome, `abstention_valid_rate` (declined when it should),
`wrong_abstention_rate` (declined when it should have answered), `grounded_rate`, `citation_recall` (how many of the gold documents it cited),
tokens, time and estimated cost, and a `judge` and `audit` block. The full list is in `../GETTING_STARTED.md` section 4.

## Honest limits

* Judges make mistakes, especially on long answers with many small facts. The audit and the self-test are checks, not guarantees.
* A pass does not mean the answer was well written, only that it contained the required facts.
* With one trial per question and 20 to 30 questions in a set, one question is worth 3 to 5 points. Use several trials and the `compare` command before claiming one system is better.
