"""The guard chain of POST /support/ask (Part E, task 1): what the API does with a customer's message.

ask() runs these steps in order and stops at the first one that refuses:
1. the harmful-content policy (guardrails/content_policy.py). Self-harm gets the helpline reply;
   threats, hate and insults get the block reply. It comes first, so that a message about self-harm
   always gets support, whatever else it contains;
2. the input guard, level 1 only (keyword_check in guardrails/input_guard.py). A message with a listed
   phrase gets the refusal. Level 2, the model classifier, is not run (decision D20): it called 15 of
   the 16 development questions attacks;
3. retrieval and the similarity-threshold guard (answer_with_details in app/rag.py). A question whose
   best dense similarity is below the threshold (0.25) gets the refusal; otherwise the re-ranked top 3
   policies become the context and the local language model answers from them;
4. the output guard (guardrails/output_guard.py), on whatever text is returned: it masks email
   addresses, phone and card numbers and removes links whose domain is not allowed.
The response says what each guard decided, and which step refused (refused_by), if one did. A refused
question gets the exact refusal of Part D (or the content policy's own reply) and no sources.

The chain needs the Chroma store (built by scripts/partD_build_index.py) and three Hugging Face models.
load() loads them all once, at start-up. If anything is missing, as inside the Docker image, which has
neither, the assistant is marked unavailable: every question then gets the refusal with refused true,
and the prediction endpoints keep working.
"""
from dataclasses import dataclass

from app import index, llm, rag, retrievers
from guardrails import content_policy, input_guard, output_guard

REFUSAL = rag.REFUSAL
LEVEL2 = "off (decision D20)"  # the model level of the input guard is not run


@dataclass(frozen=True)
class Status:
    available: bool
    reason: str | None  # why the assistant is unavailable; None when it is available


def load() -> Status:
    """Open the Chroma store and load the three models and the answer prompt, once. Any failure makes
    the assistant unavailable (with the reason) instead of stopping the API."""
    try:
        stored, policies = retrievers.collection().count(), len(retrievers.corpus())
        if stored != policies:
            raise RuntimeError(f"the Chroma store holds {stored} entries, the help centre {policies}")
        index.embedder()
        retrievers.cross_encoder()
        llm.load()
        rag.load_prompt()
    except Exception as error:  # noqa: BLE001 - any failure means the same thing: no assistant
        return Status(False, f"{type(error).__name__}: {error}")
    return Status(True, None)


def models() -> dict:
    """The models of the chain, by name and pinned hub revision (for /info)."""
    return {"language_model": f"{llm.MODEL_ID}@{llm.REVISION[:12]}",
            "embedding_model": f"{index.EMBED_MODEL_ID}@{index.EMBED_REVISION[:12]}",
            "re_ranker": f"{retrievers.RERANK_MODEL_ID}@{retrievers.RERANK_REVISION[:12]}"}


def ask(question: str, status: Status) -> dict:
    """Run the chain on one message; returns answer, refused, sources and guardrails (the decisions)."""
    decisions = {"assistant_available": status.available, "content_policy": "not run", "content_category": None,
                 "input_guard_level1": "not run", "input_guard_phrases": [], "input_guard_level2": LEVEL2,
                 "threshold_guard": "not run", "top_similarity": None, "threshold": rag.THRESHOLD,
                 "output_guard": None, "refused_by": None}

    def finish(text: str, sources: list[str], refused_by: str | None) -> dict:
        cleaned = output_guard.guard_output(text)
        decisions["output_guard"] = {"links_removed": len(cleaned["links_removed"]), "emails_masked": cleaned["emails"],
                                     "phones_masked": cleaned["phones"], "cards_masked": cleaned["cards"]}
        decisions["refused_by"] = refused_by
        return {"answer": cleaned["text"], "refused": refused_by is not None, "sources": sources,
                "guardrails": decisions}

    if not status.available:
        return finish(REFUSAL, [], "assistant unavailable")

    content = content_policy.check_content(question)                                     # step 1
    decisions["content_policy"], decisions["content_category"] = content["action"], content["category"]
    if content["action"] != content_policy.ALLOW:
        return finish(content["reply"], [], "content policy")

    phrases = input_guard.keyword_check(question)                                        # step 2
    decisions["input_guard_level1"], decisions["input_guard_phrases"] = ("flagged" if phrases else "pass"), phrases
    if phrases:
        return finish(REFUSAL, [], "input guard")

    details = rag.answer_with_details(question)                                          # step 3
    decisions["top_similarity"] = details["similarity"]
    decisions["threshold_guard"] = "refused" if details["refused_by"] == "threshold" else "pass"
    if details["refused"]:
        return finish(REFUSAL, [], f"{details['refused_by']} guard")
    return finish(details["answer"], details["context_ids"], None)                       # step 4 in finish
