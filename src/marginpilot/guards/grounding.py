"""Checks that every number in an answer appears in a tool result the model was shown.

A number matches when it is within half a unit of its last displayed digit of some tool value
("1.2M" matches 1,234,567; "3.5%" matches a ratio of 0.035). Signs are ignored ("fell 1,234" vs -1234).
Dates, years, small counts, result ids and numbers the user typed are not checked.
Known limits: a correct number attached to the wrong label passes, and a number the model derives from two
tool values fails by design (tools should return it).
"""

import re
from dataclasses import dataclass

import numpy as np

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
    r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_NOISE = [
    re.compile(r"\[R[0-9a-f]{5}\]"),  # result ids
    re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b"),  # ISO dates and months
    re.compile(rf"(?:\b{_DAY}\s{_MONTH}|\b{_MONTH}\s{_DAY}\b)(?:,?\s\d{{4}}\b)?"),  # "27 July 2026", "Sep 14"
    re.compile(r"\b\d{4}\s?-?Q[1-4]\b|\bQ[1-4]\s?\d{4}\b", re.IGNORECASE),  # quarters
    re.compile(r"\b(?:week|wk|W)\s?\d{1,2}\b", re.IGNORECASE),  # week numbers
]
# Units: K/k, M/m, B/b, mn, bn and the words. The \b keeps "12 months" from reading as 12 million.
_NUMBER = re.compile(
    r"(?<![\w.])(?P<digits>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s?(?P<unit>[KMBkmb]|mn|bn|thousand|million|billion)\b)?"
)
_SCALE = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}
_CITATION = re.compile(r"\[(R[0-9a-f]{5})\]")


@dataclass(frozen=True)
class Grounding:
    ok: bool
    unsupported: list[str]
    unknown_citations: list[str]


def extract_numbers(text: str) -> list[tuple[str, float, float]]:
    """(as written, value, tolerance) for each number in the text."""
    for pattern in _NOISE:
        text = pattern.sub(" ", text)
    found = []
    for match in _NUMBER.finditer(text):
        raw = match.group().strip()
        scale = _SCALE.get((match["unit"] or "").lower(), 1.0)
        number = match["digits"].replace(",", "")
        decimals = len(number.split(".")[1]) if "." in number else 0
        found.append((raw, float(number) * scale, 0.5 * 10**-decimals * scale))
    return found


def check_grounding(answer: str, results: list[dict], question: str = "") -> Grounding:
    known = []
    for result in results:
        values = [*result.get("numbers", []), *_numeric_args(result.get("args", {}))]
        known.extend(abs(v) for v in values)
        known.extend(abs(v) * 100 for v in values if abs(v) <= 1.5)  # ratios written as percentages
    known_values = np.asarray(known, dtype=float)
    typed_by_user = {abs(value) for _, value, _ in extract_numbers(question)}

    unsupported = []
    for raw, value, tolerance in extract_numbers(answer):
        value = abs(value)
        if value in typed_by_user or (value.is_integer() and (value <= 10 or 1900 <= value <= 2100)):
            continue
        if not np.any(np.abs(known_values - value) <= tolerance + 1e-9):
            unsupported.append(raw)

    ids = {result["id"] for result in results}
    unknown = sorted(set(_CITATION.findall(answer)) - ids)
    return Grounding(ok=not unsupported and not unknown, unsupported=unsupported, unknown_citations=unknown)


def _numeric_args(args: dict) -> list[float]:
    return [float(v) for v in args.values() if isinstance(v, int | float) and not isinstance(v, bool)]
