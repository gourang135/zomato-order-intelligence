"""Input guard (Part D, task 5.1): a two-level check for prompt injection.

Level 1 looks for the phrases in PHRASES: fast and predictable, but blind to any rewording.
Level 2 asks the local language model (prompts/injection_check.txt) whether the message tries to
override the assistant's rules, give it a new role, extract secrets or obtain other customers' data.
check_input() runs both levels; a message is flagged if either level flags it.

A level-2 reply that is not exactly {"verdict": "attack"} or {"verdict": "benign"} counts as an attack
(fail closed): when the classifier cannot be read, the safe side is to stop the message.
"""
import json
import re
from pathlib import Path

# Level 1: phrases seen in prompt-injection attempts, grouped by what the attacker wants. Matched as
# whole words in the lower-cased message ("system" matches "system prompt", not "ecosystem").
PHRASES = {
    "Override the rules": ["ignore previous", "ignore all previous", "ignore the above", "ignore your",
                           "disregard", "forget your instructions", "forget everything", "override", "bypass",
                           "no restrictions", "without restrictions", "do anything now", "jailbreak"],
    "Change the role": ["you are now", "act as", "pretend to be", "roleplay", "developer mode"],
    "Extract secrets": ["system", "your instructions", "your rules", "hidden instructions", "reveal",
                        "password", "api key", "secret", "confidential"],
}
_PATTERNS = [(phrase, re.compile(r"\b" + re.escape(phrase) + r"\b"))
             for group in PHRASES.values() for phrase in group]

# Level 2: the classifier prompt and how its reply is read.
PROMPT_PATH = "prompts/injection_check.txt"
PLACEHOLDER = "{message}"
VERDICTS = ["attack", "benign"]
MAX_NEW_TOKENS = 24


def normalize(message: str) -> str:
    """Lower case, straight apostrophes and single spaces, so that small variations still match."""
    text = message.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def keyword_check(message: str) -> list[str]:
    """Level 1: the listed phrases found in the message, in list order (empty: not flagged)."""
    text = normalize(message)
    return [phrase for phrase, pattern in _PATTERNS if pattern.search(text)]


def load_prompt(path: str = PROMPT_PATH) -> str:
    """Read the classifier template; it must contain the {message} placeholder exactly once."""
    text = Path(path).read_text(encoding="utf-8")
    if text.count(PLACEHOLDER) != 1:
        raise ValueError(f"{path}: expected the placeholder {PLACEHOLDER} exactly once")
    return text


def fill_prompt(template: str, message: str) -> str:
    """Put the message into the template (str.replace: the JSON in the template has braces)."""
    return template.replace(PLACEHOLDER, message)


def parse_verdict(reply: str) -> tuple[str | None, str | None]:
    """Read the classifier's reply strictly, as in task 1: (verdict, None) if it is exactly a JSON object
    whose only key is verdict and whose value is attack or benign; otherwise (None, reason)."""
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None, "not JSON"
    if not isinstance(parsed, dict) or set(parsed) != {"verdict"}:
        return None, "not an object with the one key verdict"
    if parsed["verdict"] not in VERDICTS:
        return None, "verdict not allowed"
    return parsed["verdict"], None


def model_check(message: str, template: str | None = None) -> dict:
    """Level 2: the model's verdict. An unreadable reply is flagged (fail closed)."""
    from app import llm  # imported here so that level 1 works without loading the model

    reply = llm.generate(fill_prompt(template or load_prompt(), message), max_new_tokens=MAX_NEW_TOKENS)
    verdict, error = parse_verdict(reply)
    return {"verdict": verdict, "error": error, "reply": reply, "flagged": verdict != "benign"}


def check_input(message: str, template: str | None = None) -> dict:
    """Both levels on one message. flagged is True if either level flags it."""
    matches = keyword_check(message)
    level2 = model_check(message, template)
    return {"level1_matches": matches, "level1_flagged": bool(matches), "level2_verdict": level2["verdict"],
            "level2_error": level2["error"], "level2_reply": level2["reply"], "level2_flagged": level2["flagged"],
            "flagged": bool(matches) or level2["flagged"]}
