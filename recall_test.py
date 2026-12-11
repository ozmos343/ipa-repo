"""Round-trip recall test (slices 1+2 milestone).

The milestone: submit a given thing, and the original submission must
be amongst the candidates in the response. This test makes that a
measurement: for each pronunciation in a test set, submit it through
the HAL + decoder and check the original word is among the returned
candidates.

Per language (English, German): 200 words, deterministic (seeded).
150 drawn at random from the lexicon, 50 drawn from words with
multiple pronunciations (the variant case is the interesting one —
every variant must round-trip). Each pronunciation of each sampled
word is tested separately, so the per-pronunciation recall is the
headline number, reported per language and overall.

Also tested: stream segmentation. 10 two-word streams per language,
plus 10 mixed English/German streams (5 in each direction) — the
cross-language case the whole design exists for: a stream that
switches languages mid-way must contain the original mixed pair
among its segmentations.

The test rebuilds the database if it is missing. Results print to
stdout and are saved to recall_results.json. Exit code 0 only if
recall is 1.0 in every part; anything less means something in the
chain lost the original, and the failures print with full detail.

Usage:
    python3 recall_test.py [--db repo.db] [--dict ../ipa/cmudict.dict]
                           [--german-dict data/de-ipa-dict.txt]
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build
import decoder
from hal import default_hal
from store import open_store

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "repo.db"
DEFAULT_DICT = HERE.parent / "ipa" / "cmudict.dict"
DEFAULT_GERMAN_DICT = HERE / "data" / "de-ipa-dict.txt"
SEED = 20261120
DE_SEED = 20261121
N_RANDOM = 150
N_MULTI = 50
N_STREAMS = 10
N_MIXED_STREAMS = 10


def sample_test_set(store, language, seed):
    """Deterministic test set for one language: (random words,
    multi-pronunciation words). Returns a sorted list of words."""
    rng = random.Random(seed)
    words = store.all_words(language=language)
    multi = store.multi_pronunciation_words(language=language)
    chosen = set(rng.sample(words, N_RANDOM))
    chosen.update(rng.sample(multi, N_MULTI))
    return sorted(chosen)


def recall_for_words(store, hal, words, language):
    """Round-trip recall for one language's words. Returns
    (per_pronunciation_rows, failures)."""
    per_pron, failures = [], []
    for word in words:
        for row in store.lookup_word(word, language=language):
            ipa = "".join(row["phonemes"])
            hal_result = hal.translate(ipa)
            hits = decoder.decode(store, hal_result)
            found = word in {h["word"] for h in hits}
            per_pron.append((word, row["variant"], ipa, found,
                             len(hits)))
            if not found:
                failures.append({
                    "word": word, "variant": row["variant"],
                    "ipa": ipa, "candidates": len(hits),
                })
    return per_pron, failures


def stream_cases_for(store, hal, words, language, seed, label):
    """Two-word streams for one language: the original pair must be
    among the segmentations. Returns (cases, failures)."""
    rng = random.Random(seed)
    cases, failures = [], []
    pairs = [(words[i], words[i + 1]) for i in
             rng.sample(range(len(words) - 1), N_STREAMS)]
    for w1, w2 in pairs:
        r1 = store.lookup_word(w1, language=language)[0]
        r2 = store.lookup_word(w2, language=language)[0]
        stream = "".join(r1["phonemes"]) + "".join(r2["phonemes"])
        hal_result = hal.translate(stream)
        segs = decoder.segment_stream(store, hal_result)
        found = any([s["word"] for s in seg] == [w1, w2] for seg in segs)
        cases.append((w1, w2, found, len(segs)))
        if not found:
            failures.append({
                "words": [w1, w2], "stream": stream,
                "segmentations": len(segs),
            })
    return cases, failures


def mixed_stream_cases(store, hal, en_words, de_words, seed):
    """Mixed English/German two-word streams, 5 in each direction.
    The original mixed pair must be among the segmentations — and
    the segmentations must visibly contain both languages."""
    rng = random.Random(seed)
    cases, failures = [], []
    for i in range(N_MIXED_STREAMS):
        if i % 2 == 0:
            w1 = rng.choice(en_words)
            w2 = rng.choice(de_words)
            l1, l2 = "en", "de"
        else:
            w1 = rng.choice(de_words)
            w2 = rng.choice(en_words)
            l1, l2 = "de", "en"
        r1 = store.lookup_word(w1, language=l1)[0]
        r2 = store.lookup_word(w2, language=l2)[0]
        stream = "".join(r1["phonemes"]) + "".join(r2["phonemes"])
        hal_result = hal.translate(stream)
        segs = decoder.segment_stream(store, hal_result)
        found = any([s["word"] for s in seg] == [w1, w2] for seg in segs)
        mixed = any({s["language"] for s in seg} == {"en", "de"}
                    for seg in segs)
        cases.append((w1, w2, found, len(segs), mixed))
        if not found:
            failures.append({
                "words": [w1, w2], "languages": [l1, l2],
                "stream": stream, "segmentations": len(segs),
            })
    return cases, failures


def _recall(rows):
    n = len(rows)
    hits = sum(1 for *_, found, _ in rows if found)
    return hits, n, (hits / n if n else 0.0)


def run(db_path, dict_path, german_path):
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"{db_path} missing — building first.")
        build.build(dict_path, db_path, german_path)
    store = open_store(db_path)
    hal = default_hal(store)

    results = {"by_language": {}}
    all_rows, all_failures = [], []
    all_stream_cases, all_stream_failures = [], []
    for language, seed in (("en", SEED), ("de", DE_SEED)):
        words = sample_test_set(store, language, seed)
        rows, failures = recall_for_words(store, hal, words, language)
        cases, sfailures = stream_cases_for(store, hal, words, language,
                                            seed + 1, language)
        hits, n, recall = _recall(rows)
        shits = sum(1 for *_, found, _ in cases if found)
        srecall = shits / len(cases) if cases else 0.0
        results["by_language"][language] = {
            "test_set_words": len(words),
            "pronunciations_tested": n,
            "pronunciations_found": hits,
            "recall": recall,
            "stream_cases": len(cases),
            "stream_cases_found": shits,
            "stream_recall": srecall,
            "failures": failures,
            "stream_failures": sfailures,
        }
        all_rows.extend(rows)
        all_failures.extend(failures)
        all_stream_cases.extend(cases)
        all_stream_failures.extend(sfailures)

    # mixed streams
    en_words = sample_test_set(store, "en", SEED)
    de_words = sample_test_set(store, "de", DE_SEED)
    mixed_cases, mixed_failures = mixed_stream_cases(
        store, hal, en_words, de_words, SEED + 2)
    m_found = sum(1 for *_, found, _, _ in mixed_cases if found)
    m_mixed = sum(1 for *_, _, mixed in mixed_cases if mixed)
    results["mixed_streams"] = {
        "stream_cases": len(mixed_cases),
        "stream_cases_found": m_found,
        "stream_recall": m_found / len(mixed_cases) if mixed_cases else 0.0,
        "segmentations_with_both_languages": m_mixed,
        "failures": mixed_failures,
        "cases": [
            {"words": [w1, w2], "found": found,
             "segmentations": n, "mixed": mixed}
            for w1, w2, found, n, mixed in mixed_cases
        ],
    }
    store.close()

    hits, n, recall = _recall(all_rows)
    shits = sum(1 for *_, found, _ in all_stream_cases if found)
    srecall = shits / len(all_stream_cases) if all_stream_cases else 0.0
    results.update({
        "test_set_words": sum(
            v["test_set_words"] for v in results["by_language"].values()),
        "pronunciations_tested": n,
        "pronunciations_found": hits,
        "recall": recall,
        "stream_cases": len(all_stream_cases),
        "stream_cases_found": shits,
        "stream_recall": srecall,
        "failures": all_failures,
        "stream_failures": all_stream_failures,
    })
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Round-trip recall test for the repository.")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--dict", default=str(DEFAULT_DICT))
    parser.add_argument("--german-dict", default=str(DEFAULT_GERMAN_DICT))
    args = parser.parse_args(argv)
    results = run(args.db, args.dict, args.german_dict)
    for lang, part in results["by_language"].items():
        print(f"[{lang}] test set: {part['test_set_words']} words, "
              f"{part['pronunciations_tested']} pronunciations")
        print(f"[{lang}] recall: {part['pronunciations_found']}/"
              f"{part['pronunciations_tested']} = "
              f"{part['recall']:.4f}")
        print(f"[{lang}] stream recall: {part['stream_cases_found']}/"
              f"{part['stream_cases']} = {part['stream_recall']:.4f}")
    print(f"overall recall: {results['pronunciations_found']}/"
          f"{results['pronunciations_tested']} = "
          f"{results['recall']:.4f}")
    print(f"overall stream recall: {results['stream_cases_found']}/"
          f"{results['stream_cases']} = {results['stream_recall']:.4f}")
    mixed = results["mixed_streams"]
    print(f"mixed streams: {mixed['stream_cases_found']}/"
          f"{mixed['stream_cases']} = {mixed['stream_recall']:.4f} "
          f"({mixed['segmentations_with_both_languages']} with both "
          f"languages among their segmentations)")
    for f in results["failures"]:
        print(f"  FAIL {f['word']} (v{f['variant'] + 1}) /{f['ipa']}/ — "
              f"{f['candidates']} candidates, original absent")
    for f in results["stream_failures"]:
        print(f"  STREAM FAIL {f['words']} — {f['segmentations']} "
              "segmentations, original pair absent")
    for f in mixed["failures"]:
        print(f"  MIXED FAIL {f['words']} {f['languages']} — "
              f"{f['segmentations']} segmentations, original pair absent")
    out = HERE / "recall_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"results saved to {out}")
    ok = (results["recall"] == 1.0
          and results["stream_recall"] == 1.0
          and mixed["stream_recall"] == 1.0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
