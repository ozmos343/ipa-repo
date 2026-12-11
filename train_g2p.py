#!/usr/bin/env python3
"""Train the G2P models (one per language) from the lexicon.

The lexicon itself is the training data: every (word, pronunciation)
pair in repo.db becomes a training example. The script:

1. loads (word, phonemes, stress) per language from the store;
2. holds out a seeded test set (2,000 words per language, split by
   word so no variant of a test word leaks into training);
3. subsamples the German training pool to 150,000 pairs (seeded —
   German orthography is regular enough that more data buys nothing
   measurable, and the full 839k would make training an afternoon);
4. trains the joint-sequence model (see g2p.train_model);
5. evaluates on the held-out set at orders 6 and 5 — word accuracy,
   phoneme error rate, rime accuracy, coverage — and saves the
   better order (ties within 0.5 points go to the smaller model);
6. writes g2p_models/g2p-<lang>-1.0.json, words-<lang>.txt (the FULL
   known-word list, not the subsample — the dictionary-first gate
   must know every word in the repository), and train_report.json.

Deterministic: fixed seeds throughout; the same repo.db gives the
same models every run. Retraining is this one command:

    python3 train_g2p.py [--db repo.db] [--out g2p_models]
                         [--lang en|de] [--limit N]

--limit N trains on the first N pairs per language (benchmarking).
"""

import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from english_ipa import is_vowel as en_is_vowel
from german_ipa import is_nucleus as de_is_nucleus
from g2p import (G2pModel, NGramModel, parse_graphone, units_from_entry,
                 segments_of, stress_of, train_model, MODEL_DIR,
                 MODEL_VERSION)

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "repo.db"

SEED = 20261120
N_TEST_WORDS = 2000
DE_TRAIN_MAX = 150000
ORDER_HIGH = 6
ORDER_LOW = 5
ALIGN_ITERATIONS = 3
BEAM = 50

# The nucleus test per language: English nuclei are the vowels
# (english_ipa.is_vowel); German nuclei are vowels plus syllabic
# consonants (german_ipa.is_nucleus).
IS_NUCLEUS = {"en": en_is_vowel, "de": de_is_nucleus}


def load_pairs(db_path, language):
    """(word, phoneme units) pairs + the full known-word list.

    Reads the store directly (this is a build-time tool, not the
    runtime path). One pair per entry — every variant is a valid
    example. Pairs whose stress field does not line up with their
    nuclei are skipped and counted, never guessed at.
    """
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT word, phoneme_str, stress FROM entries "
        "WHERE language = ? ORDER BY word, variant",
        (language,)).fetchall()
    con.close()
    is_nucleus = IS_NUCLEUS[language]
    pairs, skipped = [], 0
    seen = set()
    for word, phoneme_str, stress in rows:
        phonemes = phoneme_str.split(" ")
        units = units_from_entry(phonemes, stress, is_nucleus)
        if units is None:
            skipped += 1
            continue
        key = (word.lower(), tuple(units))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((word.lower(), units))
    return pairs, skipped


def load_words(db_path, language):
    con = sqlite3.connect(str(db_path))
    words = {r[0] for r in con.execute(
        "SELECT DISTINCT word FROM entries WHERE language = ?",
        (language,))}
    con.close()
    return words


def levenshtein(a, b):
    """Edit distance between two segment sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (x != y)))
        prev = cur
    return prev[len(b)]


def rime(segments, stress):
    """The rime: from the last stressed vowel onward. Falls back to
    the last vowel when nothing is marked stressed (the German
    monosyllable convention — stress 0 means unmarked, not
    unstressed). Returns a tuple of segments."""
    idx = None
    for i, s in enumerate(stress):
        if s in ("1", "2"):
            idx = i
    if idx is None:
        for i, s in enumerate(stress):
            if s is not None:
                idx = i
    if idx is None:
        return tuple(segments)
    return tuple(segments[idx:])


def evaluate(g2p_model, test_pairs, order):
    """Held-out evaluation at one model order. Returns a dict with
    word accuracy, phoneme error rate, rime accuracy, and coverage.
    A word the model cannot guess counts as wrong everywhere (no
    silent skips) — coverage is reported alongside so the split is
    visible."""
    g2p_model.model.order = order
    dec = g2p_model._decoder
    n = len(test_pairs)
    correct = rime_ok = 0
    per_sum = 0.0
    guessed = 0
    for word, units in test_pairs:
        true_seg = segments_of(units)
        true_stress = stress_of(units)
        seq, _, _ = dec.decode(word, lattice=False)
        if seq is None:
            per_sum += 1.0
            continue
        guessed += 1
        pred_units = []
        for gid in seq:
            _, p = parse_graphone(g2p_model.model.graphones[gid])
            pred_units.extend(p)
        pred_seg = segments_of(pred_units)
        pred_stress = stress_of(pred_units)
        if pred_seg == true_seg:
            correct += 1
        per_sum += levenshtein(pred_seg, true_seg) / max(len(true_seg), 1)
        if rime(pred_seg, pred_stress) == rime(true_seg, true_stress):
            rime_ok += 1
    return {
        "order": order,
        "test_words": n,
        "word_accuracy": correct / n if n else 0.0,
        "phoneme_error_rate": per_sum / n if n else 0.0,
        "rime_accuracy": rime_ok / n if n else 0.0,
        "coverage": guessed / n if n else 0.0,
    }


def train_language(db_path, language, out_dir, limit=None):
    print(f"[{language}] loading pairs from {db_path} ...", flush=True)
    t0 = time.time()
    pairs, skipped = load_pairs(db_path, language)
    words = load_words(db_path, language)
    print(f"[{language}] {len(pairs)} pairs, {skipped} skipped "
          f"(stress mismatch), {len(words)} distinct words "
          f"({time.time() - t0:.1f}s)", flush=True)
    rng = random.Random(SEED)
    by_word = {}
    for word, units in pairs:
        by_word.setdefault(word, []).append(units)
    test_words = set(rng.sample(sorted(by_word), N_TEST_WORDS))
    test_pairs = [(w, u) for w in sorted(test_words)
                  for u in by_word[w]]
    train_pairs = [(w, u) for w, us in by_word.items()
                   if w not in test_words for u in us]
    if language == "de" and len(train_pairs) > DE_TRAIN_MAX:
        train_pairs = rng.sample(train_pairs, DE_TRAIN_MAX)
        print(f"[{language}] subsampled training pool to "
              f"{len(train_pairs)} pairs (seeded)", flush=True)
    if limit:
        # A random subsample (seeded), not the first N: the pairs
        # arrive in alphabetical order, and the first N would only
        # ever see words starting with a-c.
        train_pairs = rng.sample(train_pairs,
                                 min(limit, len(train_pairs)))
        test_pairs = test_pairs[:limit]
    print(f"[{language}] train {len(train_pairs)}, "
          f"test {len(test_pairs)}", flush=True)

    t0 = time.time()
    model, align_skipped = train_model(
        train_pairs, order=ORDER_HIGH,
        align_iterations=ALIGN_ITERATIONS, beam=BEAM)
    print(f"[{language}] trained in {time.time() - t0:.1f}s "
          f"({len(model.graphones)} graphones, {align_skipped} "
          f"unaligned in training)", flush=True)

    g2p_model = G2pModel(language, model, words, provenance(language,
                                                           len(pairs)))
    results = {}
    for order in (ORDER_HIGH, ORDER_LOW):
        t0 = time.time()
        results[order] = evaluate(g2p_model, test_pairs, order)
        r = results[order]
        print(f"[{language}] order {order}: word acc "
              f"{r['word_accuracy']:.4f}, PER "
              f"{r['phoneme_error_rate']:.4f}, rime acc "
              f"{r['rime_accuracy']:.4f}, coverage "
              f"{r['coverage']:.4f} ({time.time() - t0:.1f}s)",
              flush=True)
    hi, lo = results[ORDER_HIGH], results[ORDER_LOW]
    chosen = ORDER_HIGH
    if lo["word_accuracy"] >= hi["word_accuracy"] - 0.005:
        chosen = ORDER_LOW
    print(f"[{language}] chosen order {chosen}", flush=True)
    if chosen < ORDER_HIGH:
        # drop the higher-order counts: the artifact carries only
        # the order it decodes at.
        model.counts = {k: v for k, v in model.counts.items()
                        if k <= chosen}
        model.totals = {k: v for k, v in model.totals.items()
                        if k < chosen}
        model.order = chosen
    g2p_model.save(out_dir)
    print(f"[{language}] saved to {out_dir}", flush=True)
    return {
        "language": language,
        "train_pairs": len(train_pairs),
        "test_pairs": len(test_pairs),
        "stress_skipped": skipped,
        "align_skipped": align_skipped,
        "graphones": len(model.graphones),
        "chosen_order": chosen,
        "evaluation": results,
    }


def provenance(language, n_pairs):
    source = {"en": "cmudict", "de": "ipa-dict/de"}[language]
    return {
        "model": "g2p-joint-ngram",
        "version": MODEL_VERSION,
        "language": language,
        "trained_on": {
            "source": source,
            "pairs": n_pairs,
            "lexicon": "repo.db entries",
        },
        "method": ("joint-sequence graphone M-gram, stupid backoff; "
                   "alignment by cost DP then hard-EM bigram "
                   "re-alignment; see g2p.py"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the G2P models from the lexicon.")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(MODEL_DIR))
    parser.add_argument("--lang", default=None,
                        help="en or de (default: both)")
    parser.add_argument("--limit", type=int, default=None,
                        help="train on the first N pairs per language")
    args = parser.parse_args(argv)
    langs = [args.lang] if args.lang else ["en", "de"]
    report = {"seed": SEED, "languages": {}}
    for lang in langs:
        report["languages"][lang] = train_language(
            args.db, lang, Path(args.out), limit=args.limit)
    out = Path(args.out) / "train_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"report saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
