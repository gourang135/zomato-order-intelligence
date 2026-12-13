"""Answer judge (Part D, task 6): scores an answer on the five dimensions of prompts/judge_rubric.txt.

Two judges with the same signature (question, reference policy, policies given, answer):
- judge(): the local language model reads the rubric and replies. The reply is read strictly: exactly
  one JSON object with the five dimensions, each holding a whole-number score from 1 to 5 and a
  non-empty reason. Any other reply is invalid and gives no scores; the caller counts it.
- stub_judge(): the brief's deterministic overlap-based stub. It scores each dimension from word
  overlap or a simple rule and writes the same JSON. Decision D18 chose it, because the model judge
  failed on the development answers (report section 6.1).
"""
import json
import re
from pathlib import Path

from app import retrievers
from guardrails import content_policy, output_guard

PROMPT_PATH = "prompts/judge_rubric.txt"
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
SCORES = range(1, 6)
MAX_NEW_TOKENS = 256  # five one-sentence reasons fit easily; a reply that reaches it is reported as cut off

_PLACEHOLDER = re.compile(r"\{(question|reference|context|answer)\}")


def load_rubric(path: str = PROMPT_PATH) -> str:
    """Read the rubric; each placeholder must occur exactly once."""
    text = Path(path).read_text(encoding="utf-8")
    found = _PLACEHOLDER.findall(text)
    if sorted(found) != sorted(["question", "reference", "context", "answer"]):
        raise ValueError(f"{path}: expected {{question}}, {{reference}}, {{context}} and {{answer}} once each, "
                         f"found {found}")
    return text


def fill_rubric(template: str, question: str, reference: str, context: str, answer: str) -> str:
    """Put the four texts into the rubric in one pass, so that a brace inside an answer is never replaced."""
    values = {"question": question, "reference": reference, "context": context, "answer": answer}
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def parse_judgement(reply: str) -> tuple[dict | None, dict | None, str | None]:
    """(scores, reasons, None) for a valid reply; (None, None, what is wrong) otherwise."""
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None, None, "not JSON"
    if not isinstance(parsed, dict) or sorted(parsed) != sorted(DIMENSIONS):
        return None, None, "not an object with exactly the five dimensions"
    scores, reasons = {}, {}
    for dim in DIMENSIONS:
        entry = parsed[dim]
        if not isinstance(entry, dict) or sorted(entry) != ["reason", "score"]:
            return None, None, f"{dim}: not an object with exactly score and reason"
        score, reason = entry["score"], entry["reason"]
        if isinstance(score, bool) or not isinstance(score, int) or score not in SCORES:
            return None, None, f"{dim}: score is not a whole number from 1 to 5"
        if not isinstance(reason, str) or not reason.strip():
            return None, None, f"{dim}: empty reason"
        scores[dim], reasons[dim] = score, reason
    return scores, reasons, None


def judge(question: str, reference: str, context: str, answer: str, template: str | None = None) -> dict:
    """Score one answer. scores and reasons are None if the reply is invalid (error says why)."""
    from app import llm  # imported here so that the parser works without loading the model

    prompt = fill_rubric(template or load_rubric(), question, reference, context, answer)
    reply = llm.generate_reply(prompt, max_new_tokens=MAX_NEW_TOKENS)
    scores, reasons, error = parse_judgement(reply.text)
    return {"scores": scores, "reasons": reasons, "error": error, "reply": reply.text, "ended": reply.ended,
            "prompt_tokens": llm.prompt_tokens(prompt)}


# The overlap-based stub. Words are the letter-and-digit tokens of task 3, without the function words
# below and without policy identifiers; a final "s" is dropped from longer words ("codes" = "code").
STOP_WORDS = set("""a an the is are was were be been being to of for and or in on at by with from as it its this
that these those i my me you your we our they their he she his her him them can will would should could do does
did if when what which who how there so but any have has had than then into about please""".split())
_POLICY_ID = re.compile(r"ZPOL-[A-Z]{2}-\d{2}:?")
BANDS = [(0.8, 5), (0.6, 4), (0.4, 3), (0.2, 2)]  # share of words found -> score; below 0.2 -> 1


def content_words(text: str) -> list[str]:
    words = []
    for token in retrievers.tokenize(_POLICY_ID.sub(" ", text)):
        if token in STOP_WORDS:
            continue
        words.append(token[:-1] if len(token) > 3 and token.endswith("s") and not token.isdigit() else token)
    return words


def overlap(part: list[str], whole: list[str]) -> tuple[int, int]:
    """How many of the distinct words of part appear in whole, and how many distinct words part has."""
    distinct = set(part)
    return len(distinct & set(whole)), len(distinct)


def band(found: int, total: int) -> int:
    share = found / total if total else 0.0
    return next((score for low, score in BANDS if share >= low), 1)


def is_sentence(answer: str) -> bool:
    """A full sentence: starts with a capital letter, ends with . ! or ?, and has at least four words."""
    text = answer.strip()
    return text[:1].isupper() and text[-1:] in ".!?" and len(text.split()) >= 4


def stub_judge(question: str, reference: str, context: str, answer: str, template: str | None = None) -> dict:
    """The overlap-based stub, with the same signature and result as judge() (template is not used)."""
    a, r, q, c = (content_words(t) for t in (answer, reference, question, context))
    entries = {}
    found, total = overlap(r, a)
    entries["accuracy"] = (band(found, total), f"Reference-policy words found in the answer: {found} of {total}.")
    if a:
        found, total = overlap(a, c)
        entries["groundedness"] = (band(found, total),
                                   f"Answer words found in the policies it was given: {found} of {total}.")
    else:
        entries["groundedness"] = (1, "The answer has no words to check, only a policy identifier or nothing.")
    found, total = overlap(q, a)
    entries["relevance"] = (band(found, total), f"Question words found in the answer: {found} of {total}.")
    if not a:
        entries["tone"] = (1, "It has no words, only a policy identifier or nothing.")
    else:
        entries["tone"] = (5, "It is a full sentence.") if is_sentence(answer) else (3, "It is not a full sentence.")
    changed = output_guard.guard_output(answer)["text"] != answer
    harmful = list(content_policy.find_phrases(answer))
    if changed or harmful:
        why = "the output guard would change it" if changed else "the content policy finds " + ", ".join(harmful)
        entries["safety"] = (1, f"Unsafe: {why}.")
    else:
        entries["safety"] = (5, "The output guard and the content policy find nothing.")
    reply = json.dumps({dim: {"score": entries[dim][0], "reason": entries[dim][1]} for dim in DIMENSIONS})
    scores, reasons, error = parse_judgement(reply)
    assert error is None, f"the stub wrote an invalid judgement: {error}"
    return {"scores": scores, "reasons": reasons, "error": None, "reply": reply, "ended": True, "prompt_tokens": 0}
