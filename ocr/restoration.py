"""Text-only Malayalam restoration safeguards, independent of speech tokenization."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import unicodedata

from rapidfuzz.distance import Levenshtein

OCR_CLEANUP_PROMPT = Path(__file__).with_name("restoration_prompt.txt").read_text(encoding="utf-8")
_CHILLUS = dict(zip("ണനരലളകമയഴ", "ൺൻർൽൾൿൔൕൖ"))
_LEGACY = re.compile(r"([ണനരലളകമയഴ])\u0d4d\u200d")
_NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")
_LATIN = re.compile(r"[a-zA-Z]+")
_MARKUP = re.compile(r"(?m)^[ \t]*(?:#{1,6}\s|[-+*>]\s|~~~)|`|\*\*|__|\[[^\]\n]*\]\(|</?[a-zA-Z][^>\n]*>")
_PARAGRAPH = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
# Malayalam has no uppercase marker. Protect explicit names and route endpoints.
_NAMES = re.compile(
    r"(?<![\u0d00-\u0d7f])(?:"
    r"(?:ശ്രീമതി|ശ്രീ|ഡോ|പ്രൊഫ|കുമാരി)\.?\s+([\u0d00-\u0d7f]+)"
    r"|([\u0d00-\u0d7f]+)\s+(?:ജില്ല|നഗരം|ഗ്രാമം)"
    r"|([\u0d00-\u0d7f]{3,})[ \t]*[-–—][ \t]*([\u0d00-\u0d7f]{3,}))"
)


def normalize_ocr_text(text: str) -> str:
    """Normalize only known chillu sequences. Other joiners carry shaping information."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _LEGACY.sub(lambda match: _CHILLUS[match[1]], text)
    return unicodedata.normalize("NFC", text)


def format_restoration(text: str, draft: str) -> str:
    """Tidy horizontal spacing without flattening paragraphs or answer indentation."""
    text = normalize_ocr_text(text).strip("\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"[ \t]+([.,!?;:।॥])", r"\1", text)
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
    # Recover a spaced separator between Malayalam names when OCR or the
    # model collapses one side. Leave internal hyphens and dates alone.
    for left, right in re.findall(
        r"([\u0d00-\u0d7f]+)\u200c?(?:[ \t]+-[ \t]*|-[ \t]+)([\u0d00-\u0d7f]+)", draft
    ):
        text = re.sub(re.escape(left) + r"\u200c?[ \t]*-[ \t]*" + re.escape(right),
                      f"{left} - {right}", text)
    # Preserve explicit dialogue turns when the model reflows them into prose.
    turns = re.findall(r"\n[ \t]*([“‘])", draft)
    if turns and turns == re.findall(r"\s+([“‘])", text.strip()):
        text = re.sub(r"(?<=\S)[ \t]+(?=[“‘])", "\n", text)
    return re.sub(r"([,!?;:])(?=[\u0d05-\u0d3a])", r"\1 ", text)


def _content(text: str) -> str:
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


def restoration_issue(raw: str, cleaned: str) -> str | None:
    """Return a safe retry instruction. Both arguments are normalized passages."""
    if not cleaned.strip() or len(cleaned) > len(raw) * 1.35 + 16:
        return "Return the complete passage without additions."
    new_markup = Counter(_MARKUP.findall(cleaned)) - Counter(_MARKUP.findall(raw))
    if new_markup or Counter(_LATIN.findall(cleaned)) - Counter(_LATIN.findall(raw)):
        return "Omit Markdown and English commentary."
    for opening, closing in (('"', '"'), ("“", "”"), ("‘", "’")):
        if cleaned.strip().startswith(opening) and cleaned.strip().endswith(closing) and opening not in raw:
            return "Do not wrap the passage in quotation marks."
    if _NUMBERS.findall(raw) != _NUMBERS.findall(cleaned):
        return "Copy all dates and numbers exactly."
    names = Counter(name for match in _NAMES.finditer(raw) for name in match.groups() if name)
    if names and names - Counter(re.findall(r"[\u0d00-\u0d7f]+", cleaned)):
        return "Preserve names and place names exactly."

    source, result = _content(raw), _content(cleaned)
    if not source or Levenshtein.normalized_similarity(source, result, score_cutoff=0.78) < 0.78:
        return "Make only small, well-supported OCR repairs."

    # A page-wide similarity score alone can miss a lost sentence or relocated paragraph.
    # Map original content positions into the result, ignoring punctuation and spacing.
    operations = Levenshtein.opcodes(source, result)
    # A short wrapped verb ending can disappear even on a nearly identical page.
    # Protect content immediately before each sentence terminator.
    endings = set()
    position = 0
    for sentence in re.split(r"[.!?।॥]", raw)[:-1]:
        position += len(_content(sentence))
        endings.add(position)
    for tag, i, j, a, b in operations:
        if tag != "equal" and max(j - i, b - a) >= 8:
            return "Do not insert, replace or delete whole stretches of text."
        if tag == "delete" and j in endings and j - i >= 3:
            return "Preserve sentence endings, including words split across lines."

    if _PARAGRAPH.search(raw):
        def breaks(passage):
            position = 0
            for part in _PARAGRAPH.split(passage.strip())[:-1]:
                position += len(_content(part))
                yield position

        boundaries = set(breaks(cleaned))
        spans = iter(operations)
        span = next(spans)
        for position in breaks(raw):
            while position > span.src_end:
                span = next(spans)
            expected = span.dest_end - (span.src_end - position)
            if not boundaries.intersection((expected - 1, expected, expected + 1)):
                return "Keep blank lines at the original paragraph boundaries."
    return None
