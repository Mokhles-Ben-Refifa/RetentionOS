"""Deterministic checks that customer-facing text says exactly what was approved.

Found in production: an approved "Free 1-Month Credit" ($102.10 applied to the account) went
out with an email promising "a temporary discount of up to 10% for the next three months",
with literal "\\n" sequences instead of line breaks. The numeric policy guardrail passed (a free
month was allowed) and the LLM self-audit passed. These checks close that gap: the money
applied to the account and the words sent to the customer must agree.
"""

from __future__ import annotations

import re

NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}
VAGUE_PHRASES = ("up to", "as much as", "depending on your account", "could be eligible", "may be eligible")


def normalize_email_text(text: str) -> str:
    """Turn escaped newlines/tabs that some models emit literally into real whitespace."""
    if not text:
        return ""
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _mentions_months(text: str, months: int) -> bool:
    word = NUMBER_WORDS.get(months, "")
    pattern = rf"\b({months}|{word})[\s-]+months?\b" if word else rf"\b{months}[\s-]+months?\b"
    if months == 1:
        pattern = rf"(\b(1|one)[\s-]+month\b|\bnext month\b|\bnext bill\b|\bmonth free\b|\bfree month\b)"
    return re.search(pattern, text) is not None


def check_terms_consistency(
    text: str, discount_pct: float, promo_months: int, escalate_engineering: bool = False
) -> list[str]:
    """Reasons the text does not match the structured offer (empty list = consistent)."""
    t = normalize_email_text(text).lower()
    problems: list[str] = []

    if "\\n" in text and "\n" not in normalize_email_text(text):
        problems.append("text contains escaped newline sequences")

    stated = {int(m) for m in re.findall(r"\b(\d{1,3})\s?%", t)}
    is_free_month = discount_pct >= 0.999
    if is_free_month:
        if not any(p in t for p in ("free month", "month free", "1-month credit", "one-month credit",
                                    "month of service free", "100%", "free 1-month", "free one-month")):
            problems.append("the approved offer is a free month but the text does not say so")
        allowed = {100}
    elif discount_pct > 0:
        pct = round(discount_pct * 100)
        if not re.search(rf"\b{pct}\s?%|\b{pct} percent", t):
            problems.append(f"the text must state the exact approved discount ({pct}%)")
        if promo_months and not _mentions_months(t, promo_months):
            problems.append(f"the text must state the approved duration ({promo_months} month(s))")
        allowed = {pct}
    else:
        allowed = set()
        if re.search(r"\bdiscount\b|\bfree month\b|\bbill credit\b", t) and not re.search(
            r"\b(no|not|without|cannot|can't|unable)\b[^.]{0,40}\b(discount|credit)", t
        ):
            problems.append("no discount was approved but the text offers one")

    extra = stated - allowed
    if extra:
        problems.append(f"the text mentions percentages that were not approved: {sorted(extra)}")
    if discount_pct > 0:
        vague = [p for p in VAGUE_PHRASES if p in t]
        if vague:
            problems.append(f"the text must state firm terms, not vague ones: {vague}")
    if escalate_engineering and not re.search(r"engineer|technical team|tier[- ]?2|specialist", t):
        problems.append("the approved action includes an engineering escalation but the text does not mention it")
    return problems
