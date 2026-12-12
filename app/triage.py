"""Ticket triage with a prompt-engineered language model (Part D, task 1).

A prompt template is a text file in prompts/ with the placeholder {ticket}. fill_prompt() puts a ticket
into it. The template is filled with str.replace and not str.format, because the JSON examples in the
template contain braces that str.format would treat as placeholders.
"""
import json
import re
from pathlib import Path

# The six allowed labels, in the order the prompts list them.
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

PLACEHOLDER = "{ticket}"

# A valid reply is at most 7 tokens (scripts/partD_triage.py measures it). A reply that runs past this
# limit is cut off, fails to parse and counts as an invalid output.
MAX_NEW_TOKENS = 24

# A worked example in a few-shot prompt: a "Ticket:" line followed by an "Answer:" line holding JSON.
# The real ticket at the end has an empty answer, so it does not match.
_EXAMPLE = re.compile(r"^Ticket: (.+)\nAnswer: (\{.*\})$", re.MULTILINE)


def load_prompt(path: str) -> str:
    """Read a prompt template; it must contain the {ticket} placeholder exactly once."""
    text = Path(path).read_text(encoding="utf-8")
    if text.count(PLACEHOLDER) != 1:
        raise ValueError(f"{path}: expected the placeholder {PLACEHOLDER} exactly once")
    return text


def fill_prompt(template: str, ticket: str) -> str:
    """Put the ticket text into the template."""
    return template.replace(PLACEHOLDER, ticket)


def few_shot_examples(template: str) -> list[tuple[str, str]]:
    """Return the worked examples of a template as (ticket text, label) pairs."""
    return [(text, json.loads(answer)["category"]) for text, answer in _EXAMPLE.findall(template)]


def parse_label(reply: str) -> tuple[str | None, str | None]:
    """Read the model's reply strictly: (label, None) if valid, (None, reason) if not.

    Valid means the whole reply is a JSON object whose only key is category and whose value is one of
    the six labels, spelled exactly. Nothing is repaired: no code fences stripped, no case changed, no
    label guessed from free text. Every other reply is an invalid output and counts as an error.
    """
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None, "not JSON"
    if not isinstance(parsed, dict) or set(parsed) != {"category"}:
        return None, "not an object with the one key category"
    if parsed["category"] not in LABELS:
        return None, "label not allowed"
    return parsed["category"], None


def classify_ticket(text: str, prompt: str) -> dict:
    """Classify one ticket with the local model and a prompt template (task 1.2).

    Returns the label (None when the output is invalid), the reason it is invalid (None when valid) and
    the model's raw reply. Decoding is deterministic greedy (see app/llm.py).
    """
    from app import llm  # imported here so the prompt checks above run without loading torch

    reply = llm.generate(fill_prompt(prompt, text), max_new_tokens=MAX_NEW_TOKENS)
    label, error = parse_label(reply)
    return {"category": label, "error": error, "reply": reply}
