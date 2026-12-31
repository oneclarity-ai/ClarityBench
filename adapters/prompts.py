"""System prompts used by the tool-loop agent for raw models.

The prompt is deliberately neutral: it describes the job and the tools, and nothing about how an answer will be
evaluated. Its sha256 is recorded in the SystemCard so a result can be tied to the exact text that was used. Any
edit to the text is a new version (``SYSTEM_PROMPT_V2`` ...), never an in-place change of V1.
"""

from __future__ import annotations

import hashlib

SYSTEM_PROMPT_V1 = (
    "You answer questions about a company's work. You can only use the tools provided to you. They give you "
    "access to a closed collection of the company's documents: use the search tool to find documents and the "
    "read tool to read a document in full.\n"
    "\n"
    "Base your answer only on what you find in those documents. Do not use outside knowledge and do not guess. "
    "If the documents do not contain the answer, say plainly that the information is not available in the "
    "documents.\n"
    "\n"
    "When you are done, call the submit_answer tool with your answer and the ids of the documents it relies on."
)

SYSTEM_PROMPT_V1_SHA256 = hashlib.sha256(SYSTEM_PROMPT_V1.encode("utf-8")).hexdigest()

# Closed-book prompts (``--no-tools``): the model gets no documents and no search/read tools. Two variants, because they
# answer two different questions.
#   "guess":   the model is told to commit to one specific answer even if it must guess. This is the guessability CEILING:
#              the most a determined guesser can score on the questions alone.
#   "neutral": the benchmark's usual rule (do not guess; say so if the information is not available) with no documents.
#              A well-behaved model abstains on everything, so what it still gets right is answered despite the rule.
SYSTEM_PROMPT_CLOSED_BOOK_GUESS_V1 = (
    "You answer questions about a company's work. You are not given any documents or tools: you only have the question.\n"
    "\n"
    "Always commit to one specific best answer, even if you have to guess; do not say that the information is not "
    "available. Keep the answer short and in the form the question asks for.\n"
    "\n"
    "When you are done, call the submit_answer tool with your answer (there are no documents, so leave the cited document ids empty)."
)

SYSTEM_PROMPT_CLOSED_BOOK_NEUTRAL_V1 = (
    "You answer questions about a company's work. You are not given any documents or tools: you only have the question.\n"
    "\n"
    "Do not guess. If you cannot answer from the question alone, say plainly that the information is not available.\n"
    "\n"
    "When you are done, call the submit_answer tool with your answer (there are no documents, so leave the cited document ids empty)."
)

CLOSED_BOOK_PROMPTS = {
    "guess": SYSTEM_PROMPT_CLOSED_BOOK_GUESS_V1,
    "neutral": SYSTEM_PROMPT_CLOSED_BOOK_NEUTRAL_V1,
}
