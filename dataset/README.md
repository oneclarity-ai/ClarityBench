# dataset/ — the raw documents

This folder holds **one file**: `corpus.jsonl`, the 13,905 raw documents that an AI system reads when it answers the benchmark's
questions. It holds the documents only. The questions are in [`../tasks/`](../tasks/README.md).

| | |
|---|---|
| File | `corpus.jsonl` (13.2 MB, one JSON object per line) |
| Checksum | `SHA256SUMS` (check with `shasum -a 256 -c SHA256SUMS`); the checksum is also recorded in every run's manifest |
| Documents | 13,905 |
| Period | 1 July 2026 to 17 December 2026 |
| Average length | about 600 characters (meeting transcripts are much longer) |

## What the documents are

The documents are the working record of one small software company over about five and a half months: what people wrote to each
other, what they committed, what was ticketed and what was said in meetings. They are **signals**, not summaries. Nobody cleaned them
up, so they are messy in the way real company data is messy: half sentences, mixed English and Hindi, pasted logs and repeated
messages.

| `source_type` | Count | What it is |
|---|---|---|
| `teams_message` | 8,597 | A chat message (private DM, group DM or meeting chat), or a short run of messages from one person |
| `github_commit` | 4,146 | A commit message with its repository and author |
| `meeting_transcript` | 764 | A transcript of a recorded meeting (machine transcription, so names and words are often garbled) |
| `jira_signal` | 398 | A Jira ticket in one state, for example "PRJ-66 ... status To Do" |

## The fields of one document

```json
{"doc_id": "gh_493c1160ec", "source_type": "github_commit", "timestamp": "2026-12-17T12:45:00Z",
 "author": ["user_04"], "channel_or_project": "...", "text": "..."}
```

| Field | Meaning |
|---|---|
| `doc_id` | A stable id. Tasks point at documents with these ids. The prefix tells the kind: `tm_` Teams, `gh_` commit, `mt_` meeting transcript, `jr_` Jira |
| `source_type` | One of the four kinds above |
| `timestamp` | When it was written (ISO 8601, UTC) |
| `author` | A list of pseudonyms: `user_01` to `user_20`, plus `[guest]` and `[contributor]` for people outside the team |
| `channel_or_project` | The kind of chat, or the repository or Jira project |
| `text` | The document itself |

## How the data was made safe to share

The documents come from real work, so they were cleaned before release. The steps are in the scripts of this repository
(`scripts/scrub_corpus.py` and `scripts/mask_corpus.py`). The scripts contain no real names or secrets;
the list of real names, the amount factor and the original data stay private.

1. **People are pseudonyms** (`user_01` … `user_20`). Names that appear in free text are replaced by `[name]`.
2. **Secrets are replaced** by random strings of the same shape (storage keys, passwords, tokens, API keys, client secrets).
3. **The company, its tenant and its infrastructure** (server, virtual machine and storage names) are masked. The company appears as
   "Lumina" in repository and product names.
4. **Money is scaled.** Every currency amount, and the plain pricing figures, was multiplied by one private factor. Ratios,
   percentages and orderings still hold; the real amounts are not recoverable.
5. **Personal emails** became `[EMAIL]`. Contact lists of outside people were replaced by `Contact NN`, `Company NN`.
6. **Descriptions of specific security weaknesses of the product** were rewritten into generic wording. Finding numbers, statuses,
   dates and owners were kept.
7. **Three documents** with personal remarks about colleagues were removed.
8. **Network addresses and cloud resource names** are masked. IPv4 addresses were already `[IP]` in the exported documents; IPv6 addresses are now
   `[IP]` too, one partial address (its last number) was removed, and the name of a container registry was replaced. Server and virtual-machine
   names are generic names, not real ones.
9. **Outside companies and people** named in a few chat messages, meeting titles and transcripts (business partners, resellers, prospects, a person
   from a deal call) were replaced by invented company names or `[name]`.

Every task was re-checked after the cleaning: no fact that a task needs was lost.

**Version note (31 Dec 2026).** Steps 8 and 9 changed 27 documents (text only). No task and no gold document was touched, and the other 13,878 documents
are byte-for-byte the same. The checksum of `corpus.jsonl` changed from `24a47cfe58329e66` to `37e63ec09ccec87c`. A run recorded with the old checksum read the old
text of those 27 documents.

## Known limits of the data

* It is **one company**. Results say how a system copes with this kind of record; they do not prove anything about other companies.
* A language model may find a few lower-case first names inside Hindi-English chat that the cleaning missed. Tell us and we will remove them
  (see `SECURITY.md` once it exists).
* The documents are a **record of what was written**, not of what happened. Many things that happened were never written down, and that is
  on purpose: it is what the "not documented" questions test.
* Meeting transcripts are machine-made and garbled in places.

## Loading it

```python
import json
docs = [json.loads(line) for line in open("dataset/corpus.jsonl", encoding="utf-8")]
print(len(docs), docs[0]["source_type"])
```

The benchmark's own loader (`run_eval.py`) checks the file against a strict schema (`schemas.py`) and refuses unknown fields.
