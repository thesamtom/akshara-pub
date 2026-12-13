"""Comparison-only Malayalam forms. Never rewrite passage or dictionary text."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz


# Keep the browser implementation and shared cases in tests/reading_cases.json
# in sync. No score, including 99% similarity, establishes equivalence.
PARTIAL_THRESHOLD = 0.70
SHORT_ONSET_THRESHOLD = 0.85
MIN_CLUSTER_OVERLAP = 0.40
PREFIX_CLUSTERS = 4
SUBSTITUTION_COST = 100

# Unicode §12.9. A bare ൻറ is ambiguous and is deliberately left alone.
# The last two spelling variants only apply in the indicated clusters.
_VARIANTS = (
    ("nta", re.compile("ന്റ"), "ൻ്റ"),
    ("au", re.compile("(?<=[ക-ഺ])ൌ"), "ൗ"),
    ("dot-reph", re.compile("ൎ(?=[ക-ഺ])"), "ർ"),
    ("half-u", re.compile("(?<=[ക-ഺ])ു്$"), "്"),
    ("rtha", re.compile("ർത്ഥ"), "ർഥ"),
    ("dhyap", re.compile("^അദ്ധ്യാപ"), "അധ്യാപ"),
    # Two attested forms of the same verb. Preserve the full following
    # inflection. This is not a general rule interchanging ക and വ.
    ("povuka", re.compile("^പോവുക(?=യ|$)"), "പോകുക"),
)


def comparison_form(token: str, rules: list[str] | None = None) -> str:
    for name, pattern, replacement in _VARIANTS:
        changed = pattern.sub(replacement, token)
        if rules is not None and changed != token:
            rules.append(name)
        token = changed
    return token


def graphemes(token: str) -> tuple[str, ...]:
    """Malayalam orthographic clusters, with matching boundaries in the browser."""
    parts = []
    start = 0
    for i, char in enumerate(token):
        if i and unicodedata.category(char)[0] != "M" and not (
            token[i - 1] == "്" and "ക" <= char <= "ഺ"
        ):
            parts.append(token[start:i])
            start = i
    if token:
        parts.append(token[start:])
    return tuple(parts)


def ratio(a, b) -> float:
    return round(fuzz.ratio(a, b) / 100, 10)


def mismatch_cost(left: str, right: str, clusters: dict, threshold: float) -> int:
    """Return a partial or substitution cost, never the cost of a match."""
    fuzzy = ratio(left, right)
    a, b = clusters[left], clusters[right]
    if fuzzy < threshold:
        # A long unchanged stem followed by a different ending can still
        # earn partial credit. Compare whole clusters, not a common byte prefix.
        if (0.9 * fuzzy + 0.1 < threshold or min(len(a), len(b)) <= PREFIX_CLUSTERS
                or a[:PREFIX_CLUSTERS] != b[:PREFIX_CLUSTERS]):
            return SUBSTITUTION_COST
    # An identical ending can dominate short words with a different onset.
    if max(len(a), len(b)) <= 3 and left[0] != right[0] and fuzzy < SHORT_ONSET_THRESHOLD:
        return SUBSTITUTION_COST
    overlap = ratio(a, b)
    if overlap < MIN_CLUSTER_OVERLAP:
        return SUBSTITUTION_COST
    # A skip (33) plus a partial must cost more than a substitution (100).
    # An approximate token alone cannot justify skipping the current word.
    return 68 + int((1 - (fuzzy + overlap) / 2) * 30 + 0.5)


def directional_sandhi(left: str, right: str, following: str) -> bool:
    """Only directional endings before the same consonant-initial word."""
    return ("ക" <= following[0] <= "ഺ" and len(left) >= 6 and left[:-1] == right[:-1]
            and left[:-1].endswith(("ോട്ട", "േക്ക")) and {left[-1], right[-1]} == {"ു", "്"})


_VOWELS = dict(zip("അആഇഈഉഊഎഏഐഒഓഔ", ("", "ാ", "ി", "ീ", "ു", "ൂ", "െ", "േ", "ൈ", "ൊ", "ോ", "ൗ")))
_STEMS = {"്": "", "ം": "മ", "ൻ": "ന", "ർ": "ര", "ൾ": "ള", "ൽ": "ല", "ൺ": "ണ", "ൿ": "ക"}


def joins(left: str, right: str) -> dict[str, str]:
    """Generate *exact* boundary candidates, never fuzzy compound matches."""
    forms = {left + right: "word-boundary"}
    if not left or not right:
        return forms
    first, last = right[0], left[-1]
    if first in _VOWELS:
        ending = _VOWELS[first] + right[1:]
        if last in _STEMS:
            forms[left[:-1] + _STEMS[last] + ending] = "vowel-join"
        elif last in "ാിീെേൈോ" or "ക" <= last <= "ഺ":
            forms[left + "യ" + ending] = "ya-glide"
        elif last in "ുൂ":
            forms[left + "വ" + ending] = "va-glide"
            if right == "ഇല്ല" and left.endswith(("ന്നു", "ത്തു", "ച്ചു", "ഞ്ഞു", "ണ്ടു", "യ്തു")):
                forms[left[:-1] + ending] = "negative-verb"
    # Require an actual boundary, a full stem and an undoubled initial.
    # Never remove an internal geminate from a stand-alone word.
    if (first in "കചടതപശ" and len(left) >= 2 and len(right) >= 2
            and right[1] != "്" and ("ക" <= last <= "ഺ" or last in "ാിീെേൈോൺൻർൽൾം")):
        stem = left[:-1] if last == "ം" else left
        if len(stem) >= 2:
            forms[stem + first + "്" + right] = "boundary-doubling"
    return forms
