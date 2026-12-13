"""Grounded answers (Part D, task 4): retrieve the best policies, put them into the prompt, and let the
local model answer from them.

answer(question) first applies two checks, and returns REFUSAL without generating if either fails:
1. the brief's similarity guardrail: the question's best dense cosine similarity to any policy must be
   at least THRESHOLD;
2. an extra check beyond the brief: the cross-encoder's score for the best policy of the re-ranked list
   must be at least RERANK_CUTOFF (None switches this check off).
Otherwise it puts the CONTEXT_K best policies of the re-ranked retriever chosen in task 3 (decision
D15) into prompts/rag_answer.txt, best first, and generates with the local model (app/llm.py, greedy
decoding). Each policy goes into the context as its indexed string "<doc_id>: <text>", the same string
every retriever and the guardrail search.

A fix beyond the brief (report section 6.4): the small model sometimes replies with a policy identifier
alone ("ZPOL-QL-01"). When ID_FALLBACK is on and the whole reply is one identifier of a policy in the
context, the answer becomes that policy's indexed string ("ZPOL-QL-01: Food quality complaints ...").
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

# The extra check (report section 4.4): the lowest cross-encoder score the best policy may have.
# Chosen in scripts/partD_rag.py on the development questions; None switches the check off.
RERANK_CUTOFF = None  # off (decision D17); the development questions chose -4 (section 4.4)

# The fix for replies that are a policy identifier alone, tested in report section 6.4.
ID_FALLBACK = True  # on (decision D19)
_ID_ONLY = re.compile(r"\s*(ZPOL-[A-Z]{2}-\d{2})\s*\.?\s*")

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


def guard(similarity: float, rerank_score: float | None, threshold: float, cutoff: float | None) -> str | None:
    """Which check refuses the question: "threshold", "cross-encoder", or None if it may be answered.
    The threshold is checked first; rerank_score is only needed when the threshold passes."""
    if refuses(similarity, threshold):
        return "threshold"
    if cutoff is not None and rerank_score < cutoff:
        return "cross-encoder"
    return None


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


def is_id_only(reply: str) -> bool:
    """True if the whole reply is one policy identifier (spaces and a final full stop aside)."""
    return _ID_ONLY.fullmatch(reply) is not None


def expand_id_only(reply: str, context_ids: list[str]) -> str | None:
    """If the whole reply is one policy identifier (spaces and a final full stop aside) of a policy in the
    context, that policy's indexed string "<doc_id>: <text>"; otherwise None (the reply is kept)."""
    match = _ID_ONLY.fullmatch(reply)
    if match and match.group(1) in context_ids:
        return build_context([match.group(1)])
    return None


def answer_with_details(question: str, k: int = CONTEXT_K, second_check: bool = True,
                        id_fallback: bool | None = None) -> dict:
    """Everything answer() does, kept for the report: the best dense similarity, the cross-encoder's
    best score, which check refused (if one did), the policies in the context, the prompt, and the
    model's reply with its length and whether the model ended it itself. A refused question gets REFUSAL,
    no prompt and no generation. second_check=False skips the extra check (report section 4.3 shows the
    brief's threshold alone). id_fallback=None follows ID_FALLBACK; True or False overrides it. model_reply
    is the model's own reply, and id_replaced says whether the fallback replaced it."""
    from app import llm  # imported here so that building prompts does not load the model

    cutoff = RERANK_CUTOFF if second_check else None
    similarity = top_similarity(question)
    rerank_score, ranked = None, None
    if not refuses(similarity, THRESHOLD):
        ranked = retrievers.rerank(question)
        rerank_score = float(ranked["score"].iloc[0])
    refused_by = guard(similarity, rerank_score, THRESHOLD, cutoff)
    if refused_by:
        return {"question": question, "similarity": similarity, "rerank_score": rerank_score,
                "refused": True, "refused_by": refused_by, "context_ids": [], "prompt": None,
                "answer": REFUSAL, "tokens": 0, "ended": True, "model_reply": None, "id_replaced": False}
    doc_ids = ranked["doc_id"].head(k).tolist()
    prompt = fill_prompt(load_prompt(), build_context(doc_ids), question)
    reply = llm.generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS)
    use_fallback = ID_FALLBACK if id_fallback is None else id_fallback
    expanded = expand_id_only(reply.text, doc_ids) if use_fallback else None
    return {"question": question, "similarity": similarity, "rerank_score": rerank_score, "refused": False,
            "refused_by": None, "context_ids": doc_ids, "prompt": prompt, "answer": expanded or reply.text,
            "tokens": reply.tokens, "ended": reply.ended, "model_reply": reply.text,
            "id_replaced": expanded is not None}


def answer(question: str) -> str:
    """The assistant's answer to a customer question, from the help-centre policies only, or exactly
    REFUSAL when a check finds no policy close enough."""
    return answer_with_details(question)["answer"]
