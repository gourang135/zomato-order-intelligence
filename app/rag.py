"""Grounded answers (Part D, task 4): retrieve the best policies, put them into the prompt, and let the
local model answer from them.

answer(question) first applies the similarity guardrail: if the question's best dense cosine similarity
to any policy is below THRESHOLD, it returns REFUSAL without generating. Otherwise it retrieves with
the re-ranked retriever chosen in task 3 (decision D15), puts the CONTEXT_K best policies into
prompts/rag_answer.txt, best first, and generates with the local model (app/llm.py, greedy decoding).
Each policy goes into the context as its indexed string "<doc_id>: <text>", the same string every
retriever and the guardrail search.
"""
import re
from pathlib import Path

from app import retrievers

PROMPT_PATH = "prompts/rag_answer.txt"

# The brief's instruction, word for word; the template must contain it.
INSTRUCTION = ("Answer only using the context below. If the answer is not in the context, "
               "say you do not know")

CONTEXT_K = 3  # policies put into the context (decision D16)
MAX_NEW_TOKENS = 96  # a reply that reaches this limit is reported as cut off

# The guardrail (task 4.2): the exact refusal, and the similarity below which it is returned.
REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.25  # chosen by the sweep in scripts/partD_rag.py (report section 4.3); the script checks it

_PLACEHOLDER = re.compile(r"\{(context|question)\}")


def load_prompt(path: str = PROMPT_PATH) -> str:
    """Read the template; it must contain the instruction, and {context} and {question} exactly once."""
    text = Path(path).read_text(encoding="utf-8")
    for name in ("context", "question"):
        if text.count("{" + name + "}") != 1:
            raise ValueError(f"{path}: expected the placeholder {{{name}}} exactly once")
    if INSTRUCTION not in text:
        raise ValueError(f"{path}: the instruction of the brief is missing")
    return text


def fill_prompt(template: str, context: str, question: str) -> str:
    """Put the context and the question into the template, in one pass: text put in is never searched
    again for placeholders, so a question that contains "{context}" stays as the customer wrote it."""
    values = {"context": context, "question": question}
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def top_similarity(question: str) -> float:
    """The cosine similarity between the question and its nearest policy (1 - distance in the cosine
    Chroma collection), from dense retrieval, whichever retriever answer() uses for the context."""
    return float(retrievers.dense(question, k=1)["score"].iloc[0])


def refuses(similarity: float, threshold: float) -> bool:
    """The guardrail's rule: refuse when the best similarity is below the threshold (equal passes)."""
    return similarity < threshold


def retrieve(question: str, k: int = CONTEXT_K) -> list[str]:
    """The doc_ids of the k best policies for the question, best first (the re-ranked retriever)."""
    return retrievers.rerank(question)["doc_id"].head(k).tolist()


def build_context(doc_ids: list[str]) -> str:
    """One line per policy, in the given order: its indexed string "<doc_id>: <text>"."""
    indexed = retrievers.corpus().set_index("doc_id")["indexed"]
    return "\n".join(indexed[doc_id] for doc_id in doc_ids)


def build_prompt(question: str, k: int = CONTEXT_K, template: str | None = None) -> tuple[str, list[str]]:
    """The filled prompt for the question, and the doc_ids of the policies in its context."""
    doc_ids = retrieve(question, k)
    prompt = fill_prompt(template or load_prompt(), build_context(doc_ids), question)
    return prompt, doc_ids


def answer_with_details(question: str, k: int = CONTEXT_K, threshold: float | None = None) -> dict:
    """Everything answer() does, kept for the report: the best dense similarity, whether the guardrail
    refused, the policies in the context, the prompt, and the model's reply with its length and whether
    the model ended it itself. A refused question gets REFUSAL and no retrieval for context, no prompt
    and no generation."""
    from app import llm  # imported here so that building prompts does not load the model

    threshold = THRESHOLD if threshold is None else threshold
    if threshold is None:
        raise RuntimeError("THRESHOLD is not set: run scripts/partD_rag.py and set the value it names")
    similarity = top_similarity(question)
    if refuses(similarity, threshold):
        return {"question": question, "similarity": similarity, "refused": True, "context_ids": [],
                "prompt": None, "answer": REFUSAL, "tokens": 0, "ended": True}
    prompt, doc_ids = build_prompt(question, k)
    reply = llm.generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS)
    return {"question": question, "similarity": similarity, "refused": False, "context_ids": doc_ids,
            "prompt": prompt, "answer": reply.text, "tokens": reply.tokens, "ended": reply.ended}


def answer(question: str) -> str:
    """The assistant's answer to a customer question, from the help-centre policies only, or exactly
    REFUSAL when no policy is similar enough."""
    return answer_with_details(question)["answer"]
