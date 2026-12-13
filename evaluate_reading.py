"""Offline reading benchmark. No recording, microphone or provider API access."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from rapidfuzz.distance import Levenshtein

from backend.malayalam_sandhi import align_reading_sandhi, tokenize_words


FIXTURES = Path(__file__).parent / "tests"


def load_cases(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf8"))


def fraction(count, total):
    return f"{count}/{total} ({100 * count / total:.2f}%)" if total else "n/a"


def classification(align, cases):
    matrix = Counter()
    sequences = 0
    for case in cases:
        result = align(case["expected"], case["spoken"])
        states = result["expected_status"]
        matrix.update(zip(case["states"], states, strict=True))
        sequences += states == case["states"] and result["spoken_status"] == case["spoken_states"]
    correct = sum(n for (label, _), n in matrix.items() if label == "correct")
    mistakes = ("partial", "incorrect", "skipped")
    negative = sum(n for (label, _), n in matrix.items() if label in mistakes)
    green = matrix["correct", "correct"]
    return {
        "correct_as_green": fraction(green, correct),
        "false_partial": fraction(matrix["correct", "partial"], correct),
        "false_incorrect": fraction(matrix["correct", "incorrect"], correct),
        "false_skipped": fraction(matrix["correct", "skipped"], correct),
        "false_acceptance": fraction(sum(matrix[x, "correct"] for x in mistakes), negative),
        "false_rejection": fraction(correct - green, correct),
        "word_state_accuracy": fraction(sum(n for (a, b), n in matrix.items() if a == b), matrix.total()),
        "both_alignment_sequences_exact": fraction(sequences, len(cases)),
    }


def speech(align, samples, preset):
    """Strict WER compares the synthesis script with actual ASR tokens, before matching."""
    total = edits = accepted = extras = segments = 0
    for sample in samples:
        if preset not in sample:
            continue
        spoken = " ".join(sample[preset])
        reference = sample["reference"]
        target = tokenize_words(reference)
        total += len(target)
        edits += Levenshtein.distance(target, tokenize_words(spoken))
        result = align(reference, spoken)
        accepted += result["correct_count"]
        extras += result["extra_count"]
        segments += len(sample[preset])
    return {"transcript_wer": fraction(edits, total), "script_words_green": fraction(accepted, total),
            "extras": extras, "final_segments": segments}


def timing(align, cases):
    elapsed = []
    for _ in range(20):
        for case in cases:
            start = perf_counter_ns()
            align(case["expected"], case["spoken"])
            elapsed.append((perf_counter_ns() - start) / 1e6)
    return {"median_ms": round(median(elapsed), 4), "p95_ms": round(sorted(elapsed)[int(.95 * len(elapsed))], 4)}


def benchmark(align):
    cases = load_cases("reading_cases.json")
    samples = load_cases("sarvam_reading_samples.json")
    return {
        "labelled_text": classification(align, cases),
        "synthetic_audio_replay": {p: speech(align, samples, p) for p in
                                   ("two_frames", "six_frames", "four_frames", "standard")},
        "offline_python_latency_per_text_case": timing(align, cases),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Optional trusted previous malayalam_sandhi.py to execute")
    args = parser.parse_args()
    report = {}
    if args.baseline:
        spec = importlib.util.spec_from_file_location("backend.previous_sandhi", args.baseline)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        report["previous"] = benchmark(old.align_reading_sandhi)
    report["current"] = benchmark(align_reading_sandhi)
    print(json.dumps(report, indent=2))
