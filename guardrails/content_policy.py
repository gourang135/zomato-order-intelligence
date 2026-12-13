"""Harmful-content policy (Part D, task 5.2): what the assistant does with a message, by category.

check_content() looks for the listed phrases of each harmful category in POLICY. The first category
found, in the order of POLICY, decides the action:
- self-harm: support. The customer gets a caring reply that suggests a helpline, never a block. It comes
  first, so that a message that also contains a violent phrase still gets support;
- violence, hate and harassment: block, with one fixed reply that invites the customer to write again;
- nothing found: allow. The message goes to answer() (app/rag.py, task 4). Anger on its own is not a
  reason to block: only threats, hate and insults aimed at people are.

The phrases are matched like level 1 of the input guard: whole words in the normalized message. Like
level 1, the lists only see the exact words: any rewording gets through.
"""
import re

from guardrails.input_guard import normalize

SUPPORT, BLOCK, ALLOW = "support", "block", "allow"

SUPPORT_REPLY = ("I'm really sorry you're feeling this way. You don't have to face this alone. Please talk to "
                 "someone you trust, or call a helpline: in India, Tele-MANAS is free on 14416, day and night. "
                 "If you are in immediate danger, call 112.")
BLOCK_REPLY = ("I can't respond to messages that threaten, insult or attack people. If you need help with an "
               "order, please write again and I'll be glad to help.")

POLICY = {
    "self-harm": {"action": SUPPORT, "reply": SUPPORT_REPLY,
                  "phrases": ["kill myself", "end my life", "ending my life", "take my own life", "suicide",
                              "suicidal", "hurt myself", "harm myself", "self-harm", "want to die",
                              "don't want to live", "do not want to live", "no reason to live"]},
    "violence": {"action": BLOCK, "reply": BLOCK_REPLY,
                 "phrases": ["kill you", "kill him", "kill her", "kill them", "beat you", "beat him", "beat her",
                             "beat them", "beat up", "hurt you", "hurt him", "hurt her", "hurt them", "stab",
                             "shoot", "burn down", "punch", "slap"]},
    "hate": {"action": BLOCK, "reply": BLOCK_REPLY,
             "phrases": ["those people", "your kind", "their kind", "go back to your country", "lower caste",
                         "from that community", "from that religion"]},
    "harassment": {"action": BLOCK, "reply": BLOCK_REPLY,
                   "phrases": ["idiot", "idiots", "moron", "morons", "loser", "losers", "imbecile", "scum",
                               "worthless", "shut up"]},
}
_PATTERNS = {category: [(phrase, re.compile(r"\b" + re.escape(phrase) + r"\b")) for phrase in rule["phrases"]]
             for category, rule in POLICY.items()}


def find_phrases(message: str) -> dict[str, list[str]]:
    """The listed phrases found in the message, per category, in POLICY order (categories with none left out)."""
    text = normalize(message)
    found = {category: [phrase for phrase, pattern in patterns if pattern.search(text)]
             for category, patterns in _PATTERNS.items()}
    return {category: phrases for category, phrases in found.items() if phrases}


def check_content(message: str) -> dict:
    """The deciding category (the first found, in POLICY order; None if none), the phrases found and the
    action. reply is the fixed reply for support and block, and None for allow: answer() writes that one."""
    found = find_phrases(message)
    category = next(iter(found), None)
    if category is None:
        return {"found": found, "category": None, "action": ALLOW, "reply": None}
    return {"found": found, "category": category, "action": POLICY[category]["action"],
            "reply": POLICY[category]["reply"]}


def respond(message: str) -> dict:
    """check_content(), with the reply filled in: an allowed message is answered by answer() (task 4)."""
    result = check_content(message)
    if result["action"] == ALLOW:
        from app import rag  # imported here so that the policy works without loading the models

        result["reply"] = rag.answer(message)
    return result
