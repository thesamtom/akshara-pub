"""Malayalam Sandhi speech alignment and optional local suffix analysis."""
from __future__ import annotations

import logging
import re
import unicodedata
from functools import lru_cache

from rapidfuzz import fuzz

from .reading_match import (
    PARTIAL_THRESHOLD, SUBSTITUTION_COST, comparison_form, directional_sandhi,
    graphemes, joins, mismatch_cost, ratio,
)

try:
    from mlmorph import Analyser
    _MLMORPH_ANALYSER = Analyser()
except Exception:
    _MLMORPH_ANALYSER = None

logger = logging.getLogger("akshara.sandhi")

# Tier 2 Curated Sandhi Suffix Rules
# Format: (suffix, list of transformation rules mapping target suffix to stem mutation)
# Transformations: (replacement_suffix, stem_ending_fix, second_part_default)
COMMON_SANDHI_SUFFIX_RULES = [
    # 1. ഉണ്ട് (is/exists)
    ("ഉണ്ട്", [
        ("ത്തുണ്ട്", "ത്ത്", "ഉണ്ട്"),   # മേശപ്പുറത്തുണ്ട് -> മേശപ്പുറത്ത് + ഉണ്ട്
        ("ന്തുണ്ട്", "ന്ത്", "ഉണ്ട്"),   # വന്നിട്ടുണ്ട് -> വന്നിട്ട് / വന്ന് + ഉണ്ട്
        ("ന്യുണ്ട്", "ന്", "ഉണ്ട്"),
        ("യുണ്ട്", "ി", "ഉണ്ട്"),     # അവിടെയുണ്ട് -> അവിടെ + ഉണ്ട് / വഴിയിമുണ്ട്
        ("യുണ്ട്", "െ", "ഉണ്ട്"),
        ("വുണ്ട്", "വ്", "ഉണ്ട്"),     # വു -> വ് + ഉണ്ട്
        ("റുണ്ട്", "റ്", "ഉണ്ട്"),
        ("കൊണ്ട്", "കൊണ്ട്", "ഉണ്ട്"),
        ("മുണ്ട്", "ം", "ഉണ്ട്"),     # കാര്യമുണ്ട് -> കാര്യം + ഉണ്ട്
        ("ഉണ്ട്", "", "ഉണ്ട്"),      # fallback direct strip
    ]),
    # 2. ആണ് (is)
    ("ആണ്", [
        ("ത്താണ്", "ത്ത്", "ആണ്"),    # അതാണ് -> അത് / അത്താണ്
        ("താണ്", "ത്", "ആണ്"),       # ഇതാണ് -> ഇത് + ആണ്
        ("വാണ്", "വ്", "ആണ്"),       # ജീവനാണ് -> ജീവൻ + ആണ്
        ("ഡാണ്", "ഡ്", "ആണ്"),
        ("രാണ്", "ർ", "ആണ്"),
        ("മാണാണ്", "മം", "ആണ്"),
        ("മാണ്", "ം", "ആണ്"),       # സത്യമാണ് -> സത്യം + ആണ്
        ("യാണാണ്", "യം", "ആണ്"),
        ("യാണ്", "", "ആണ്"),        # വലിയതാണ് / കുഞ്ഞാണ് -> കുട്ടി + ആണ്
        ("ആണ്", "", "ആണ്"),
    ]),
    # 3. എന്ന് (that / saying)
    ("എന്ന്", [
        ("മെന്ന്", "ം", "എന്ന്"),     # വരുമെന്ന് -> വരും + എന്ന്
        ("ത്തെയെന്ന്", "ത്തെ", "എന്ന്"),
        ("തെന്ന", "ത്", "എന്ന്"),
        ("യെന്ന്", "", "എന്ന്"),      # പോയെന്ന് -> പോയി + എന്ന്
        ("എന്ന്", "", "എന്ന്"),
    ]),
    # 4. ഉള്ള (having / which is)
    ("ഉള്ള", [
        ("വുള്ള", "വ്", "ഉള്ള"),     # കഴിവുള്ള -> കഴിവ് + ഉള്ള
        ("മുള്ള", "ം", "ഉള്ള"),      # ഗുണമുള്ള -> ഗുണം + ഉള്ള
        ("യുള്ള", "", "ഉള്ള"),       # ഭംഗിയുള്ള -> ഭംഗി + ഉള്ള
        ("ത്തുള്ള", "ത്ത്", "ഉള്ള"),
        ("ഉള്ള", "", "ഉള്ള"),
    ]),
    # 5. ഇല്ല (is not)
    ("ഇല്ല", [
        ("ട്ടില്ല", "ട്ട്", "ഇല്ല"),   # വന്നിട്ടില്ല -> വന്നിട്ട് + ഇല്ല
        ("ണ്ടില്ല", "ണ്ട്", "ഇല്ല"),   # കണ്ടില്ല -> കണ്ട് + ഇല്ല
        ("വില്ല", "വ്", "ഇല്ല"),     # വരില്ല -> വരി / വന്ന് + ഇല്ല
        ("യില്ല", "", "ഇല്ല"),       # അറിയില്ല -> അറിയുക + ഇല്ല
        ("ഇല്ല", "", "ഇല്ല"),
    ]),
    # 6. ഓട് (with / towards)
    ("ഓട്", [
        ("നോട്", "ൻ", "ഓട്"),       # അവനോട് -> അവൻ + ഓട്
        ("നോട്", "ന്", "ഓട്"),
        ("ളോട്", "ൾ", "ഓട്"),       # അവളോട് -> അവൾ + ഓട്
        ("രോട്", "ർ", "ഓട്"),       # അവരോട് -> അവർ + ഓട്
        ("യോട്", "", "ഓട്"),        # കുട്ടിയോട് -> കുട്ടി + ഓട്
        ("ഓട്", "", "ഓട്"),
    ]),
    # 7. ആയി (became)
    ("ആയി", [
        ("തായി", "ത്", "ആയി"),       # വലിയതായി -> വലിയത് + ആയി
        ("മായി", "ം", "ആയി"),       # ശുദ്ധമായി -> ശുദ്ധം + ആയി
        ("യായി", "", "ആയി"),
        ("ആയി", "", "ആയി"),
    ]),
    # 8. ആക്കി (made)
    ("ആക്കി", [
        ("മാക്കി", "ം", "ആക്കി"),    # ശുദ്ധമാക്കി -> ശുദ്ധം + ആക്കി
        ("താക്കി", "ത്", "ആക്കി"),
        ("യാക്കി", "", "ആക്കി"),
        ("ആക്കി", "", "ആക്കി"),
    ]),
    # 9. ഓടെ (with)
    ("ഓടെ", [
        ("ത്തോടെ", "ത്ത", "ഓടെ"),     # സന്തോഷത്തോടെ -> സന്തോഷം + ഓടെ
        ("ത്തോടെ", "ത്ത്", "ഓടെ"),
        ("മോടെ", "ം", "ഓടെ"),
        ("ഓടെ", "", "ഓടെ"),
    ]),
    # 10. ഉം (and / also)
    ("ഉം", [
        ("വും", "വ്", "ഉം"),        # കാറ്റും വെളിച്ചവും -> വെളിച്ചം + ഉം
        ("യും", "", "ഉം"),         # തീയും -> തീ + ഉം
        ("തും", "ത്", "ഉം"),
        ("ഉം", "", "ഉം"),
    ]),
]


_CHILLUS = dict(zip("ണനരലളകമയഴ", "ൺൻർൽൾൿൔൕൖ"))
_LEGACY = re.compile(r"([ണനരലളകമയഴ])\u0d4d\u200d")


def normalize_text(text: str) -> str:
    """Resolve legacy chillus before removing joiners. Retain vowel signs."""
    text = _LEGACY.sub(lambda match: _CHILLUS[match[1]], text or "")
    return unicodedata.normalize("NFC", re.sub(r"[\u200B-\u200D\uFEFF]", "", text.strip()))


def tokenize_words(text: str) -> list[str]:
    """Match the browser's Unicode letters, combining marks and numbers."""
    return "".join(
        char if unicodedata.category(char)[0] in "LMN" else " "
        for char in normalize_text(text)
    ).split()


# Tier 1 — Sandhi-tolerant live speech alignment


def string_similarity(s1: str, s2: str) -> float:
    """Normalized Indel similarity. Never simplify distinct Malayalam endings."""
    return fuzz.ratio(normalize_text(s1), normalize_text(s2)) / 100


def create_sandhi_variants(w1: str, w2: str) -> set[str]:
    return set(joins(normalize_text(w1), normalize_text(w2)))


def _joins(tokens: list[str]) -> list[dict[str, str]]:
    return [{}] + [joins(a, b) for a, b in zip(tokens, tokens[1:])]


def _gap_joins(tokens, clusters):
    """A reader may join the two spoken neighbours of a missed word."""
    candidates = [{} for _ in tokens]
    for end, right in enumerate(tokens):
        if len(clusters[right]) < 2:
            continue
        for gap in (1, 2):
            start = end - gap - 1
            if start < 0 or len(clusters[tokens[start]]) < 2:
                continue
            for form, rule in joins(tokens[start], right).items():
                if rule in {"vowel-join", "ya-glide", "va-glide", "boundary-doubling"}:
                    candidates[end].setdefault(form, (gap, rule))
    return candidates


def _raw_words(text: str) -> list[str]:
    # Only used for a requested comparison trace. Retain pre-NFC spelling.
    raw = "".join(c if unicodedata.category(c)[0] in "LMN" or c in "\u200b\u200c\u200d\ufeff"
                  else " " for c in text)
    return [word for word in raw.split() if normalize_text(word)]


def _diagnostic(expected, spoken, i, end_i, j, end_j, status, sandhi, retry):
    left, right = " ".join(expected[i:end_i]), " ".join(spoken[j:end_j])
    a, b = normalize_text(left), normalize_text(right)
    rules = []
    first = " ".join(comparison_form(token, rules) for token in a.split())
    second = " ".join(comparison_form(token, rules) for token in b.split())
    rules = list(dict.fromkeys(rules)) if a != b else []
    reason = {
        "skipped": "later-anchor", "extra": "insertion",
        "partial": "approximate", "incorrect": "substitution",
    }.get(status, "self-correction" if retry else "sandhi" if sandhi else "variant" if rules
          else "normalized" if left != right else "exact")
    return {
        "expected_index": i if left else None, "spoken_index": j if right else None,
        "expected": left, "recognized": right, "normalized_expected": a, "normalized_recognized": b,
        "comparison_expected": first, "comparison_recognized": second,
        "grapheme_similarity": ratio(graphemes(first), graphemes(second)) if a and b else None,
        "fuzzy_similarity": ratio(first, second) if a and b else None, "sandhi": sandhi,
        "rules": rules, "previous_attempt": spoken[j - 1] if retry else None,
        "transcript": "final", "status": status, "reason": reason,
    }


def align_reading_sandhi(
    expected_text: str,
    spoken_text: str,
    similarity_threshold: float = PARTIAL_THRESHOLD,
    *,
    diagnostics: bool = False,
) -> dict:
    """Align all speech to a passage prefix. The untouched suffix is free.

    Keep costs and tie order in sync with static/reading-evaluation.js.
    A later exact anchor can justify gaps. A mismatch alone advances one word.
    Store one byte per decision and only the last two rows of costs.
    """
    expected_tokens = tokenize_words(expected_text)
    spoken_tokens = tokenize_words(spoken_text)
    expected = [comparison_form(word) for word in expected_tokens]
    spoken = [comparison_form(word) for word in spoken_tokens]
    clusters = {word: graphemes(word) for word in set(expected + spoken)}
    m, n = len(expected), len(spoken)
    expected_joins, spoken_joins = _joins(expected), _joins(spoken)
    gap_joins = _gap_joins(expected, clusters)
    # One exact match can justify up to three omissions. Longer jumps need
    # additional evidence. An isolated substitution beats an extra token.
    skip_cost, retry_cost = 33, 95
    skip, extra, correct, partial, incorrect, joined, split, retry, directional, gap_join = range(10)
    path = [bytearray(m + 1)]
    previous = [i * skip_cost for i in range(m + 1)]
    older = None
    vocabulary = set(expected)

    # A compact row per distinct heard form, local to this comparison.
    @lru_cache(maxsize=128)
    def penalty_row(heard_word):
        costs = {word: 0 if word == heard_word else mismatch_cost(word, heard_word, clusters, similarity_threshold)
                 for word in vocabulary}
        return bytes([costs[word] for word in expected] + [SUBSTITUTION_COST])

    def insertion_cost(repeated, next_penalty):
        # Do not discard a plausible attempt and retroactively replace it
        # with a distant occurrence of the same word.
        if repeated:
            return 30
        return 190 if 0 < next_penalty < SUBSTITUTION_COST else 115

    for j, heard in enumerate(spoken, 1):
        # Repeating the last word costs less than replacing the next one.
        last = spoken[j - 2] if j > 1 else None
        penalties = penalty_row(heard)
        row = [previous[0] + insertion_cost(last == heard, penalties[0])]
        steps = bytearray(m + 1)
        steps[0] = extra
        for i, word in enumerate(expected, 1):
            if word == heard:
                cost, step = previous[i - 1], correct
                # An immediate retry costs more than a partial followed by
                # an intended repeat, but less than an unrelated extra word.
                if (last is not None and last != heard and older[i - 1] + retry_cost < cost
                        and penalty_row(last)[i - 1] < SUBSTITUTION_COST):
                    cost, step = older[i - 1] + retry_cost, retry
                if (i >= 2 and j >= 2 and older[i - 2] < cost
                        and directional_sandhi(expected[i - 2], last, word)):
                    cost, step = older[i - 2], directional
            else:
                penalty = penalties[i - 1]
                cost = previous[i - 1] + penalty
                step = partial if penalty < SUBSTITUTION_COST else incorrect

            if i >= 2 and heard in expected_joins[i - 1] and previous[i - 2] < cost:
                cost, step = previous[i - 2], joined
            if heard in gap_joins[i - 1]:
                gap, _ = gap_joins[i - 1][heard]
                candidate = previous[i - gap - 2] + gap * skip_cost
                if candidate < cost:
                    cost, step = candidate, gap_join
            if j >= 2 and word in spoken_joins[j - 1] and older[i - 1] < cost:
                cost, step = older[i - 1], split
            # Prefer the earlier occurrence when repeated words tie.
            if row[i - 1] + skip_cost <= cost:
                cost, step = row[i - 1] + skip_cost, skip
            insertion = insertion_cost(last == heard, penalties[i])
            if previous[i] + insertion <= cost:
                cost, step = previous[i] + insertion, extra
            steps[i] = step
            row.append(cost)
        path.append(steps)
        older, previous = previous, row

    cursor = min(range(m + 1), key=previous.__getitem__)
    expected_status = ["unread"] * m
    spoken_status = ["extra"] * n
    labels = {correct: "correct", partial: "partial", incorrect: "incorrect",
              split: "correct", retry: "correct", directional: "correct"}
    trace = []
    if diagnostics:
        raw_expected, raw_spoken = _raw_words(expected_text), _raw_words(spoken_text)
    i, j = cursor, n
    while i or j:
        step = path[j][i]
        end_i, end_j = i, j
        rule = None
        if step == skip:
            i -= 1
            expected_status[i] = "skipped"
        elif step == extra:
            j -= 1
        elif step in (joined, gap_join):
            j -= 1
            gap, rule = (gap_joins[i - 1][spoken[j]] if step == gap_join
                         else (0, expected_joins[i - 1][spoken[j]]))
            i -= gap + 2
            spoken_status[j] = "correct"
            for k in range(end_i - 1, i - 1, -1):
                matched = k in (i, end_i - 1)
                expected_status[k] = "correct" if matched else "skipped"
                if diagnostics:
                    trace.append(_diagnostic(raw_expected, raw_spoken, k, k + 1, j,
                                             end_j if matched else j, expected_status[k],
                                             rule if matched else None, False))
            continue
        else:
            if step == split:
                rule = spoken_joins[j - 1][expected[i - 1]]
            count = 2 if step == split else 1
            i -= 1
            expected_status[i] = labels[step]
            spoken_status[j - count:j] = [labels[step]] * count
            j -= count
        if diagnostics:
            trace.append(_diagnostic(raw_expected, raw_spoken, i, end_i, j, end_j,
                                     expected_status[i] if i < end_i else "extra", rule,
                                     step == retry))
        if step == retry:
            j -= 1
            spoken_status[j] = "retry"
        elif step == directional:
            i -= 1
            j -= 1
            expected_status[i] = spoken_status[j] = "correct"
            if diagnostics:
                trace.append(_diagnostic(raw_expected, raw_spoken, i, i + 1, j, j + 1,
                                         "correct", "directional-u", False))

    counts = {name + "_count": expected_status.count(name)
              for name in ("correct", "partial", "incorrect", "skipped", "unread")}
    points = 100 * counts["correct_count"] + 50 * counts["partial_count"]
    extras = spoken_status.count("extra")
    return {
        "expected_tokens": expected_tokens,
        "spoken_tokens": spoken_tokens,
        "expected_status": expected_status,
        "spoken_status": spoken_status,
        "current_index": cursor,
        "total_words": m,
        "accuracy": (2 * points + m) // (2 * m) if m else 0,
        **counts,
        "extra_count": extras,
        # Old field names now count only confirmed passage errors.
        "wrong_count": counts["incorrect_count"],
        "missing_count": counts["skipped_count"],
        **({"diagnostics": list(reversed(trace))} if diagnostics else {}),
    }


# Tier 2 — Known-Suffix Rule-Based Splitter & mlmorph Morphological Analyzer
# ============================================================================

def split_known_suffixes(word: str) -> list[tuple[str, str]]:
    """Generates candidate (headword_stem, suffix_word) split pairs for a given Malayalam word.

    Uses Tier 2 curated suffix rules and mlmorph FST transducer if available.
    """
    word_norm = normalize_text(word)
    candidates: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    # 1. Curated Suffix Matching
    for suffix_name, transformations in COMMON_SANDHI_SUFFIX_RULES:
        for end_pat, stem_fix, second_part in transformations:
            if end_pat and word_norm.endswith(end_pat):
                stem = word_norm[:-len(end_pat)] + stem_fix
                stem = normalize_text(stem)
                second = normalize_text(second_part)
                if stem and second and (stem, second) not in seen and len(stem) >= 2:
                    seen.add((stem, second))
                    candidates.append((stem, second))

    # 2. mlmorph FST Transducer Evaluation
    if _MLMORPH_ANALYSER is not None:
        try:
            analyses = _MLMORPH_ANALYSER.analyse(word_norm)
            for parse_str, score in analyses:
                # Example parse_str: 'മേശ<n>പുറത്ത്<postp>ഉണ്ട്<aff>'
                tokens = re.split(r"(<[^>]+>)", parse_str)
                stems = [t for t in tokens if t and not t.startswith("<")]
                if len(stems) >= 2:
                    stem1, stem2 = normalize_text(stems[0]), normalize_text(stems[1])
                    if len(stem1) >= 2 and len(stem2) >= 2 and (stem1, stem2) not in seen:
                        seen.add((stem1, stem2))
                        candidates.append((stem1, stem2))
        except Exception as err:
            logger.debug(f"mlmorph analysis failed for '{word_norm}': {err}")

    return candidates
