"""Privacy and safety controls applied before anything reaches a model."""
from __future__ import annotations

import re

PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
]

INJECTION = re.compile(
    r"ignore (all |the )?(previous|above) instructions|disregard .* rules|you are now|system prompt|"
    r"reveal .* (key|password|prompt)",
    re.I,
)


def redact(text: str) -> str:
    for label, rx in PII:
        text = rx.sub(f"[{label}]", text)
    return text


def flag_injection(text: str) -> bool:
    """True if a retrieved chunk tries to give the model instructions."""
    return bool(INJECTION.search(text))
