"""Conservative salary parsing for Project 2 (Person 1).

Design rule: when the text is ambiguous we do NOT guess. We return a record
with ``reason`` set so the preparation step can count and report the
exclusion. Nothing here converts currencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

CURRENCY_PATTERNS = [
    ("PKR", re.compile(r"\bPKR\b|\bRs\.?\s?(?=\d)|₨", re.I)),
    ("GBP", re.compile(r"£|\bGBP\b", re.I)),
    ("EUR", re.compile(r"€|\bEUR\b|\bEuro?s?\b", re.I)),
    ("USD", re.compile(r"\$|\bUSD\b", re.I)),
]
# NOTE: "$" is mapped to USD. It could be CAD/AUD; this is a documented
# assumption and the audit reports how many rows rely on a symbol.

PERIOD_PATTERNS = [
    ("hour", re.compile(r"per\s*hour|/\s*h(ou)?r\b|\bhourly\b|\ban\s+hour\b|pro\s+stunde|stündlich", re.I)),
    ("month", re.compile(r"per\s*month|/\s*mo(nth)?\b|\bmonthly\b|\bp\.?m\.?\b|monatlich|pro\s+monat|\bmonat\b", re.I)),
    ("year", re.compile(r"per\s*(year|annum)|/\s*(yr|year)\b|\bannual(ly)?\b|\byearly\b|\bp\.?a\.?\b|jährlich|pro\s+jahr", re.I)),
]

VARIABLE_PAY = re.compile(r"\bOTE\b|on[- ]target|commission|bonus|stipend|equity only|tips", re.I)
MALFORMED_NUMBER = re.compile(r"\d,\d{1,2}(?!\d)(?!,\d)")  # e.g. "35,3k"
NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*([kK])?")
RANGE_SEP = re.compile(r"\s*(?:-|–|—|to|bis)\s*", re.I)


@dataclass
class ParsedSalary:
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    currency: Optional[str] = None
    period: Optional[str] = None
    currency_from_symbol: bool = False
    reason: Optional[str] = None  # None means "parsed cleanly"
    flags: list = field(default_factory=list)


def detect_currency(text: str) -> Optional[str]:
    for code, pat in CURRENCY_PATTERNS:
        if pat.search(text):
            return code
    return None


def detect_period(text: str) -> Optional[str]:
    for name, pat in PERIOD_PATTERNS:
        if pat.search(text):
            return name
    return None


def _to_number(m: re.Match) -> float:
    value = float(m.group(1).replace(",", "") + (m.group(2) or ""))
    if m.group(3):
        value *= 1000
    return value


def parse_salary_text(text) -> ParsedSalary:
    """Parse strings such as '$20k -$35k' or 'EUR 3,800–4,500 per month'."""
    out = ParsedSalary()
    if text is None or (isinstance(text, float) and text != text) or not str(text).strip():
        out.reason = "no_salary_text"
        return out
    text = str(text)

    if VARIABLE_PAY.search(text):
        out.reason = "variable_compensation"  # OTE / commission is not base salary
        return out
    if MALFORMED_NUMBER.search(text):
        out.reason = "malformed_number"
        return out

    out.currency = detect_currency(text)
    out.currency_from_symbol = bool(out.currency) and bool(re.search(r"[$£€₨]", text))
    out.period = detect_period(text)

    nums = [_to_number(m) for m in NUMBER.finditer(text)]
    if not nums:
        out.reason = "no_number_found"
        return out
    if len(nums) > 2:
        out.reason = "too_many_numbers"
        return out
    if len(nums) == 2 and not RANGE_SEP.search(text):
        out.reason = "ambiguous_numbers"
        return out
    out.salary_min, out.salary_max = (nums[0], nums[-1])
    return out
