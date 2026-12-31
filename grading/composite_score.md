# bench400 grading: how the score is made (decided 24 Dec 2026)

Used ONLY for the bench400 sets. The benchmark's own grader (`grading/`, `run_eval.py grade`) is unchanged; this score is computed afterwards from a graded run by `grading/composite_score.py`.

## Step 1: grade the run as usual
`run_eval.py grade ...` with the official judge (Sonnet 5.5, 20% audited by gpt-5-mini). For the "not documented" questions use `--abstention-headline` (grading_spec Amendment 4): a decline with a clearly labelled guess still counts as declining. Both scores of a trial are kept; the composite takes the Amendment 4 verdicts where they exist.

## Step 2: the composite (per question, then the average x 100)
| What happened | Points |
|---|---|
| Correct answer, or a correct "not documented" | +1, times the efficiency factor below |
| Not attempted, ran out of budget, crashed | 0 |
| Wrong answer (outcome incorrect or hallucinated) | -0.5 |

Efficiency factor, only for a question that passed: `(1 - 0.2) + 0.2 x e`, where e = 1 up to 10 tool calls, falling in a straight line to 0 at 40 calls. So efficiency is worth at most 20% of a correct answer's credit, and it never changes a wrong or empty answer.

Parameters (written into every result, never left out): wrong-answer penalty 0.5, efficiency weight 0.2, full credit to 10 calls, none at 40. They were chosen on principle by the user (24 Dec 2026), before any bench400 run other than set01, and they do not change between sets.

## Step 3: always report beside it
Plain accuracy (share passed), the counts (passed, wrong, zero), median tool calls on passed questions, and, added 26 Dec 2026 at the user's request, **cost and time**: cost per correct answer (INR, estimated from tokens and the price table; failed trials count in the cost), the share of the money spent on trials that did not pass, the median time and the median tokens of a passed trial. `composite_score.py` prints all of these. **Cost and time are reported BESIDE the composite, not inside it**: the formula above is unchanged (efficiency is tool calls only), so the composite numbers did not move. A trial with an unknown cost or time is left out of that figure and counted, never treated as 0. Reason for keeping them outside: they depend on the model's price and the machine's speed, which are not properties of the system's behaviour, and a blended score would be harder to defend.

## Run it
```
python3 grading/composite_score.py --run-dir results/raw_reviewed98/crew_sonnet --override-dir results/raw_reviewed98/crew_sonnet_headline
```
Tests: `python3 -m unittest tests.test_composite_score`.

## Honest limits
- Calls are not equal units across systems (one Atlas call can return a list; one search returns a few snippets). Tokens and cost are reported beside the calls.
- The penalty applies to "incorrect" as well as "hallucinated"; an incorrect long answer can have missed one fact without being a confident wrong claim.
- The rule (and Amendment 4) was written after seeing set01 results; set01 numbers are therefore always shown with plain accuracy and the original rule's score.
- set01 numbers (one trial each, 80 tasks, Amendment 4 for the 32 "not documented"): bare Sonnet on raw 70.0% plain / 66.7 composite; Crew+DeepSeek on Atlas 90.0% / 85.9; Crew+Sonnet on Atlas 90.0% / 87.4.
- set01, beside the composite (same Amendment 4 verdicts, so more passes than under the old rule; these differ from the cost figures quoted earlier under the old rule): cost per correct answer INR 12.5 / 3.7 / 7.7 (bare Sonnet / Crew+DeepSeek / Crew+Sonnet); share of money on trials not passed 67% / 28% / 16%; median time on passed 6.5 / 16.3 / 18.1 s; median tokens on passed 13k / 116k / 66k. So Crew costs less per correct answer, mostly because bare Sonnet spends two thirds of its money on abstention questions it runs out of budget on; Crew is slower per answer.
- set02_atlas_level numbers (one trial each, 20 tasks; default rule, Amendment 4 changed nothing): bare Sonnet on raw 90.0% plain / 84.6 composite; Crew+Sonnet on Atlas 95.0% / 91.4 (after re-judging 2 trials whose judge call timed out). Answerable 15/16 each; not documented 3/4 vs 4/4.
- set03_crew_strengths numbers (one trial each, 30 tasks chosen for Crew's structure, so NOT a general score; default rule): bare Sonnet on raw 80.0% / 79.1 (6 of 30 stopped at the 400k token cap; 1 judge failure re-judged); Crew+Sonnet on Atlas 90.0% / 84.2, and under Amendment 4 93.3% / 89.0. Answerable 19/20 vs 18/20; not documented 5/10 vs 9/10 (10/10 under Amendment 4). Beside it: cost per correct answer INR 10.2 vs 9.6; share of money on failed trials 55% vs 11%; median time on passed 8.4 s vs 19.2 s. See bench400/sets/set03_crew_strengths/KNOWN_ISSUES.md.
- The three sets are reported separately and are not pooled.
- set04_status_sequence numbers (one trial each, 30 tasks; default rule): bare Sonnet on raw 80.0% / 71.0 (2 of 30 stopped at the 400k token cap); Crew+Sonnet on Atlas 93.3% / 89.3, and under Amendment 4 96.7% / 94.3. Without the invalid s4_030: bare 82.8% / 75.1, Crew 93.1% / 89.1. Answerable 18: bare 16, Crew 17. Not documented 12: bare 8, Crew 11 (12 under Amendment 4). Beside it: cost per correct answer INR 10.2 vs 9.0; share of money on failed trials 28% vs 12%; median time on passed 9.8 s vs 19.6 s. Four sets, reported separately, not pooled.
