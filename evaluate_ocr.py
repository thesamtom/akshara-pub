"""Compare recorded transcriptions offline. Use --live to call the local cleanup API."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata
from urllib.request import Request, urlopen

from rapidfuzz.distance import Levenshtein

from ocr.restoration import normalize_ocr_text


def measure(reference: str, candidate: str) -> Counter:
    ref, text = map(normalize_ocr_text, (reference, candidate))
    if not ref.strip():
        raise ValueError("Each sample needs a nonempty reference.")
    counts = Counter(edit.tag for edit in Levenshtein.editops(ref, text))
    counts["characters"] = len(ref)
    counts["words"] = len(ref.split())
    counts["word_errors"] = Levenshtein.distance(ref.split(), text.split())
    counts["punctuation"] = sum(n for c, n in (Counter(text) - Counter(ref)).items()
                               if unicodedata.category(c).startswith("P"))
    return counts


def report(name: str, variant: str, counts: Counter) -> None:
    errors = counts["insert"] + counts["delete"] + counts["replace"]
    print(f"{name:28} {variant:10} {errors / counts['characters']:7.2%} "
          f"{counts['word_errors'] / counts['words']:7.2%} "
          f"{counts['insert']:4} {counts['delete']:4} {counts['replace']:4} {counts['punctuation']:5}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="?", type=Path,
                        default=Path(__file__).parent / "tests" / "ocr_samples.json")
    parser.add_argument("--live", action="store_true", help="Send raw samples to local Akshara. Uses OpenAI credits.")
    args = parser.parse_args()
    rows = json.loads(args.samples.read_text(encoding="utf-8"))
    totals = {variant: Counter() for variant in ("raw", "previous", "improved")}
    print(f"{'Sample':28} {'Output':10}     CER     WER  Ins  Del  Sub ExtraP")
    for row in rows:
        if args.live:
            request = Request("http://127.0.0.1:8000/api/clean",
                              data=json.dumps({"text": row["raw"]}).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=105) as response:
                result = json.load(response)
            row.update(improved=result["cleaned_text"], improved_accepted=result["formatted"])
        for variant, total in totals.items():
            if row.get(variant + "_accepted") is False:
                print(f"{row['name']} {variant} used fallback")
            counts = measure(row["reference"], row[variant])
            total.update(counts)
            report(row["name"], variant, counts)
    for variant, total in totals.items():
        report("Overall", variant, total)


if __name__ == "__main__":
    main()
