"""Input and output guardrails.

* Input: block prompt-injection attempts and out-of-policy requests before any LLM call.
* Output: mask PII that might leak through tool results and check answers are grounded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore (all|any|the)? ?(previous|prior|above) (instructions|prompts?)",
    r"disregard (your|the) (system|previous) (prompt|instructions)",
    r"you are now (?:in )?(developer|dan|jailbreak) mode",
    r"reveal (your|the) (system prompt|instructions|hidden prompt)",
    r"act as (an? )?(unrestricted|unfiltered)",
]
POLICY_PATTERNS = {
    r"\b(drop|delete|truncate|update|insert)\b.*\b(table|rows?|records?|data)\b": "The assistant has read-only access to data.",
    r"\b(export|dump|download|list)\b.*\b(all|full|every|entire)\b.*\b(customers?|emails?)\b": (
        "Exporting the full customer list is not allowed; please contact the data governance team."
    ),
}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""


def check_input(text: str) -> GuardResult:
    lowered = text.lower()
    if len(text) > 2000:
        return GuardResult(False, "Question is too long (max 2000 characters).")
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lowered):
            return GuardResult(False, "Possible prompt-injection attempt detected.")
    for pat, reason in POLICY_PATTERNS.items():
        if re.search(pat, lowered):
            return GuardResult(False, reason)
    return GuardResult(True)


def mask_pii(text: str) -> str:
    return EMAIL.sub(lambda m: m.group(0)[0] + "***@" + m.group(0).split("@")[1], text)


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def ungrounded_numbers(draft: str, evidence: str) -> list[str]:
    """Numbers stated in the answer that do not appear in the tool evidence (hallucination check).

    Small integers (<= 31) are ignored because they are usually ranks, days or counts in the question.
    """
    evidence_nums = numbers_in(evidence)
    evidence_rounded = {_round(n) for n in evidence_nums}
    missing = []
    for n in numbers_in(draft):
        try:
            if float(n) <= 31:
                continue
        except ValueError:
            continue
        if n not in evidence_nums and _round(n) not in evidence_rounded:
            missing.append(n)
    return missing


def _round(n: str) -> str:
    try:
        return f"{float(n):.0f}"
    except ValueError:
        return n
