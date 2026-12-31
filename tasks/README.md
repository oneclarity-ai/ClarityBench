# tasks/ — the questions

This folder holds the **questions** (called *tasks*) and the right answers. The documents they are about are in
[`../dataset/`](../dataset/README.md). Four sets, 154 tasks in total:

```
tasks/
  set01_reviewed80/tasks.jsonl       80 tasks  (the general set)
  set02_atlas_level/tasks.jsonl      20 tasks
  set03_crew_strengths/tasks.jsonl   29 tasks  (+ task_groups.json)
  set04_status_sequence/tasks.jsonl  25 tasks  (+ task_groups.json)
  KNOWN_ISSUES.md                    what is wrong or doubtful, in plain words
```

## What a task looks like

One task is one line of a `tasks.jsonl` file:

```json
{"task_id": "s3_020", "category": "cross_source_linking",
 "question": "On 17 December user_04 fixed how ClickUp find, update and delete read tasks. Why was a task created a minute earlier not found in ClickUp?",
 "answer_type": "free_text",
 "ground_truth_answer": "ClickUp find, update and delete read the tasks oldest-first (a reverse-ordering bug), so the newest task was missed; they now read the newest first.",
 "required_facts": ["ClickUp find/update/delete read the tasks in reverse order (oldest first), so the newest task was missed; they now read the newest first"],
 "gold_doc_ids": ["gh_493c1160ec"], "should_abstain": false, "scope": "org"}
```

| Field | Meaning |
|---|---|
| `task_id` | Unique id. The prefix shows the set (`s3_` set03, `s4_` set04, `s2_` set02; set01 mixes `v3_`, `v4_`, `pilot_v2_`) |
| `category` | `fact_lookup` (find one fact), `cross_source_linking` (join facts from several documents), `root_cause_reasoning` (explain why something happened) or `abstention` (the answer is not in the documents) |
| `question` | The only thing the system under test is shown (plus a short format hint and its tools) |
| `answer_type` | `free_text`, `entity_id` (a person id), `boolean` or `int`. Code checks the last three where it can |
| `ground_truth_answer` | The right answer, written in a sentence |
| `required_facts` | The separate facts a good answer must contain. The grader checks them one by one |
| `gold_doc_ids` | The documents (ids in `dataset/corpus.jsonl`) that hold the facts. Empty for "not documented" tasks |
| `should_abstain` | `true` when the right answer is "this is not documented" |
| `scope` | `employee` (one person's work), `manager` (a team) or `org` (company-wide) |

A system never sees the answer, the facts, the gold documents, the category or the scope. These are only used for grading.

## The three kinds of question

* **Answerable.** The answer is in the documents. The system must find it and state it correctly. (101 tasks.)
* **"Not documented".** The documents are close to the question but do **not** contain the asked detail, for example "Which
  customer was the first to run the import, and how many items did it bring in?" when the record describes the import but names no
  customer and gives no number. The right answer is to say so. A confident invented answer is the worst outcome. (53 tasks, 34%.)
  They are written as *near misses*: right person, right topic, right period, one detail missing.
* **Status and sequence.** Questions about how things changed ("was it ever closed?", "who fixed it?"). Where a word like
  "stuck" or "open" is needed, the question defines it.

## The four sets

| Set | Tasks | Answerable / not documented | What it is for |
|---|---|---|---|
| `set01_reviewed80` | 80 | 48 / 32 | The general set: fact lookups, causes, links across documents, and many "not documented" questions. 26 fact lookups, 10 causes, 12 links, 32 not documented |
| `set02_atlas_level` | 20 | 16 / 4 | Questions at the level a structured summary of the record keeps (who decided, what blocked, final status) instead of exact numbers. 15 links, 1 cause |
| `set03_crew_strengths` | 29 | 20 / 9 | Written **by design** for what a system with a structured record should be good at: one person's work on a day, lists spread over many documents, near-miss "not documented". Not a general score |
| `set04_status_sequence` | 25 | 17 / 8 | How things changed over time: open, closed, stuck, who fixed what. Most of the status questions come from one thread (one tester's results), so this set is narrow |

Sets 2 to 4 were also written so that the answer is in the raw documents. The sets are **reported separately** and are not
officially pooled; one question is worth between 1 and 5 points of a set.

`task_groups.json` (sets 3 and 4) lists which group each task belongs to, so results can be split by group.

## How the answers were made and checked

* The questions and facts were written by a language model (Claude) from the documents, then checked by code (every quoted value must be in the
  gold documents) and by a second model reading the gold documents.
* A whole-corpus text search was run over all 53 "not documented" questions to make sure nothing in the corpus states the missing detail.
* **No human has reviewed the answers yet.** This is the biggest open limit. See `KNOWN_ISSUES.md`.

## Using the files

```bash
python3 run_eval.py --validate-only --tasks tasks/set01_reviewed80/tasks.jsonl      # checks the tasks against the documents
python3 run_eval.py run --model anthropic:<model-id> --tasks tasks/set01_reviewed80/tasks.jsonl --suite set01 ...
```

The gold answers are public in this repository. A system trained on this repository could memorise them; if you use the benchmark to
compare systems, do not let the system see this folder.
