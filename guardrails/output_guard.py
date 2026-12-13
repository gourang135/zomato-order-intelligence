"""Output guard (Part D, task 5.3): clean a response before the customer sees it.

guard_output() does four things, in this order:
1. removes every link whose domain is not on ALLOWED_DOMAINS (a subdomain of an allowed domain is
   allowed). Links come first, so that a trick such as https://zomato.com@other.example is judged as
   the whole link it is (its real domain is other.example), not as an email address;
2. masks sixteen-digit card-like numbers, in groups of four or not;
3. masks ten-digit Indian mobile numbers (first digit 6 to 9), with or without +91, 91 or 0 in front;
4. masks email addresses.
Cards come before phones, so that ten of a card's sixteen digits are never taken for a phone number.
Every number pattern needs a non-digit (or the text's edge) on both sides, so that it never matches
part of a longer number.
"""
import re
from urllib.parse import urlsplit

# The app's own site; anything else is removed.
ALLOWED_DOMAINS = ["zomato.com"]

EMAIL_MASK, PHONE_MASK, CARD_MASK, LINK_MASK = "[EMAIL]", "[PHONE]", "[CARD]", "[link removed]"

# A link starts with http://, https:// or www. and runs to the next space or bracket; punctuation at
# its end (the full stop of a sentence) is not part of it.
_LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\[\]]+", re.IGNORECASE)
_TRAILING = ".,;:!?"
_CARD = re.compile(r"(?<!\d)\d{4}(?:[ -]?\d{4}){3}(?!\d)")
_PHONE = re.compile(r"(?<![\d+])(?:(?:\+91|91|0)[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def link_domain(link: str) -> str | None:
    """The host name of a link, lower case (None if it cannot be read)."""
    try:
        host = urlsplit(link if "://" in link else "http://" + link).hostname
    except ValueError:
        return None
    return host.rstrip(".") if host else None


def allowed(link: str) -> bool:
    """True if the link's domain is an allowed domain or one of its subdomains. A link whose domain
    cannot be read is not allowed (fail closed)."""
    host = link_domain(link)
    return host is not None and any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    """The cleaned text, and what was changed: the links removed and kept, and how many emails, phone
    numbers and card numbers were masked."""
    removed, kept = [], []

    def check_link(match: re.Match) -> str:
        link = match.group(0)
        stripped = link.rstrip(_TRAILING)
        tail = link[len(stripped):]
        if allowed(stripped):
            kept.append(stripped)
            return link
        removed.append(stripped)
        return LINK_MASK + tail

    text = _LINK.sub(check_link, text)
    text, cards = _CARD.subn(CARD_MASK, text)
    text, phones = _PHONE.subn(PHONE_MASK, text)
    text, emails = _EMAIL.subn(EMAIL_MASK, text)
    return {"text": text, "links_removed": removed, "links_kept": kept,
            "emails": emails, "phones": phones, "cards": cards}
