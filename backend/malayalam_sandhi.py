"""Malayalam Sandhi speech alignment and optional local suffix analysis."""
from __future__ import annotations

import logging
import re
import unicodedata

try:
    from rapidfuzz import fuzz, distance
except ImportError:
    fuzz = None
    distance = None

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


def normalize_text(text: str) -> str:
    """Normalize Malayalam unicode characters and remove zero-width joiners/spaces."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text.strip())
    # Normalize explicit legacy ZWJ chillu sequences to atomic chillus
    normalized = re.sub(r"\u0D28\u0D4D\u200D", "\u0D7B", normalized)
    normalized = re.sub(r"\u0D30\u0D4D\u200D", "\u0D7C", normalized)
    normalized = re.sub(r"\u0D32\u0D4D\u200D", "\u0D7D", normalized)
    normalized = re.sub(r"\u0D33\u0D4D\u200D", "\u0D7E", normalized)
    normalized = re.sub(r"\u0D23\u0D4D\u200D", "\u0D7F", normalized)
    # Remove other joiners
    cleaned = re.sub(r"[\u200B-\u200D\uFEFF]", "", normalized)
    return cleaned


def tokenize_words(text: str) -> list[str]:
    """Tokenize Malayalam text into sanitized word tokens."""
    clean = normalize_text(text)
    # Split on whitespace or non-Malayalam/non-word characters
    words = re.split(r"[^\w\u0D00-\u0D7F]+", clean)
    tokens = []
    for w in words:
        w_sanitized = re.sub(r"[^\w\u0D00-\u0D7F]", "", w)
        if w_sanitized:
            tokens.append(w_sanitized)
    return tokens


# ============================================================================
# Tier 1 — Sandhi-Tolerant Live Speech Alignment Engine
# ============================================================================

def phonetic_simplify(s: str) -> str:
    """Simplifies Malayalam chillus and trailing vowels for similarity comparison."""
    # Replace chillus with basic consonants
    s = s.replace("ൻ", "ന").replace("ർ", "ര").replace("ൽ", "ല").replace("ൾ", "ള").replace("ൺ", "ണ")
    # Remove trailing samvruthokaram (്) and u vowel (ു)
    s = re.sub(r"[്ു]+$", "", s)
    return s


def string_similarity(s1: str, s2: str) -> float:
    """Calculates similarity score (0.0 to 1.0) between two Malayalam strings."""
    s1_norm = phonetic_simplify(normalize_text(s1))
    s2_norm = phonetic_simplify(normalize_text(s2))
    if not s1_norm or not s2_norm:
        return 1.0 if s1_norm == s2_norm else 0.0
    if s1_norm == s2_norm:
        return 1.0

    if fuzz is not None:
        # RapidFuzz similarity ratio (0 to 100) converted to float
        return fuzz.ratio(s1_norm, s2_norm) / 100.0

    # Custom Levenshtein fallback if RapidFuzz is missing
    m, n = len(s1_norm), len(s2_norm)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1_norm[i - 1] == s2_norm[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    dist = dp[m][n]
    max_len = max(m, n)
    return 1.0 - (dist / max_len) if max_len > 0 else 1.0


def create_sandhi_variants(w1: str, w2: str) -> list[str]:
    """Generates common sandhi phonetic compound variants for 2 adjacent words."""
    w1_clean = normalize_text(w1)
    w2_clean = normalize_text(w2)
    variants = [
        f"{w1_clean}{w2_clean}",
        f"{w1_clean} {w2_clean}",
    ]
    # Handle euphonic vowel joins: e.g. മേശപ്പുറത്ത് + ഉണ്ട് -> മേശപ്പുറത്തുണ്ട്
    if w1_clean.endswith("ത്ത്") and w2_clean.startswith("ഉ"):
        variants.append(w1_clean[:-2] + "ത്തു" + w2_clean[1:])
    elif w1_clean.endswith("്") and w2_clean.startswith("ഉ"):
        variants.append(w1_clean[:-1] + "ു" + w2_clean[1:])
    elif w1_clean.endswith("്") and w2_clean.startswith("ആ"):
        variants.append(w1_clean[:-1] + "ാ" + w2_clean[1:])
    elif w1_clean.endswith("്") and w2_clean.startswith("ഇ"):
        variants.append(w1_clean[:-1] + "ി" + w2_clean[1:])
    elif w1_clean.endswith("ം") and w2_clean.startswith("ഉ"):
        variants.append(w1_clean[:-1] + "മു" + w2_clean[1:])
    return variants


def align_reading_sandhi(
    expected_text: str,
    spoken_text: str,
    similarity_threshold: float = 0.70
) -> dict:
    """Performs sequence alignment of spoken transcript against expected textbook text,
    handling deletions, insertions, and 1-2 word sliding windows with Sandhi tolerance.
    Uses dynamic programming (edit distance) for global alignment sequence recovery.
    """
    expected_tokens = tokenize_words(expected_text)
    spoken_tokens = tokenize_words(spoken_text)

    m = len(expected_tokens)
    n = len(spoken_tokens)

    if m == 0:
        return {
            "expected_tokens": [],
            "spoken_tokens": spoken_tokens,
            "expected_status": [],
            "spoken_status": ["extra"] * n,
            "accuracy": 0,
            "correct_count": 0,
            "wrong_count": n,
            "missing_count": 0
        }

    if n == 0:
        return {
            "expected_tokens": expected_tokens,
            "spoken_tokens": [],
            "expected_status": ["missing"] * m,
            "spoken_status": [],
            "accuracy": 0,
            "correct_count": 0,
            "wrong_count": 0,
            "missing_count": m
        }

    # Helper function to get match cost (1-to-1)
    def get_match_cost(w1: str, w2: str) -> float:
        sim = string_similarity(w1, w2)
        if sim >= similarity_threshold:
            return 1.0 - sim
        return 1.0  # Mismatch penalty

    # Helper function to get 2-to-1 sandhi max similarity
    def get_sandhi_similarity(w1: str, w2: str, target: str) -> float:
        variants = create_sandhi_variants(w1, w2)
        return max(string_similarity(var, target) for var in variants)

    # Initialize DP table
    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    for i in range(1, m + 1):
        dp[i][0] = dp[i-1][0] + 1.0
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j-1] + 1.0

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # Option 1: Deletion of expected word (missing in spoken)
            cost_del = dp[i-1][j] + 1.0

            # Option 2: Insertion of spoken word (extra in spoken)
            cost_ins = dp[i][j-1] + 1.0

            # Option 3: 1-to-1 Match/Substitution
            cost_match_1to1 = dp[i-1][j-1] + get_match_cost(expected_tokens[i-1], spoken_tokens[j-1])

            # Option 4: 2 Expected -> 1 Spoken (Sandhi compound in spoken)
            cost_match_2to1 = inf
            if i >= 2:
                sim_2exp = get_sandhi_similarity(expected_tokens[i-2], expected_tokens[i-1], spoken_tokens[j-1])
                if sim_2exp >= similarity_threshold:
                    cost_match_2to1 = dp[i-2][j-1] + (1.0 - sim_2exp)

            # Option 5: 1 Expected -> 2 Spoken (Spoken split sandhi compound)
            cost_match_1to2 = inf
            if j >= 2:
                sim_2spk = get_sandhi_similarity(spoken_tokens[j-2], spoken_tokens[j-1], expected_tokens[i-1])
                if sim_2spk >= similarity_threshold:
                    cost_match_1to2 = dp[i-1][j-2] + (1.0 - sim_2spk)

            dp[i][j] = min(cost_del, cost_ins, cost_match_1to1, cost_match_2to1, cost_match_1to2)

    # Backtracking to reconstruct the alignment status
    expected_status = ["missing"] * m
    spoken_status = ["extra"] * n

    i, j = m, n
    while i > 0 or j > 0:
        # Check 1-to-1 Match/Substitution
        if i > 0 and j > 0:
            match_cost = get_match_cost(expected_tokens[i-1], spoken_tokens[j-1])
            if abs(dp[i][j] - (dp[i-1][j-1] + match_cost)) < 1e-5:
                sim = string_similarity(expected_tokens[i-1], spoken_tokens[j-1])
                status = "correct" if sim >= similarity_threshold else "wrong"
                expected_status[i-1] = status
                spoken_status[j-1] = status
                i -= 1
                j -= 1
                continue

        # Check 2-to-1 Sandhi Match
        if i >= 2 and j > 0:
            sim = get_sandhi_similarity(expected_tokens[i-2], expected_tokens[i-1], spoken_tokens[j-1])
            if sim >= similarity_threshold and abs(dp[i][j] - (dp[i-2][j-1] + (1.0 - sim))) < 1e-5:
                expected_status[i-1] = "correct"
                expected_status[i-2] = "correct"
                spoken_status[j-1] = "correct"
                i -= 2
                j -= 1
                continue

        # Check 1-to-2 Sandhi Match
        if i > 0 and j >= 2:
            sim = get_sandhi_similarity(spoken_tokens[j-2], spoken_tokens[j-1], expected_tokens[i-1])
            if sim >= similarity_threshold and abs(dp[i][j] - (dp[i-1][j-2] + (1.0 - sim))) < 1e-5:
                expected_status[i-1] = "correct"
                spoken_status[j-1] = "correct"
                spoken_status[j-2] = "correct"
                i -= 1
                j -= 2
                continue

        # Check Deletion
        if i > 0 and abs(dp[i][j] - (dp[i-1][j] + 1.0)) < 1e-5:
            expected_status[i-1] = "missing"
            i -= 1
            continue

        # Check Insertion
        if j > 0 and abs(dp[i][j] - (dp[i][j-1] + 1.0)) < 1e-5:
            spoken_status[j-1] = "extra"
            j -= 1
            continue

        # Fallback to greedy decrement to prevent infinite loop
        if i > 0 and j > 0:
            i -= 1
            j -= 1
        elif i > 0:
            i -= 1
        elif j > 0:
            j -= 1

    # Calculate statistics
    correct_count = expected_status.count("correct")
    wrong_count = expected_status.count("wrong") + spoken_status.count("extra")
    missing_count = expected_status.count("missing")
    accuracy = round((correct_count / m) * 100) if m > 0 else 0

    return {
        "expected_tokens": expected_tokens,
        "spoken_tokens": spoken_tokens,
        "expected_status": expected_status,
        "spoken_status": spoken_status,
        "accuracy": accuracy,
        "correct_count": correct_count,
        "wrong_count": wrong_count,
        "missing_count": missing_count,
    }


# ============================================================================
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
