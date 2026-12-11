#!/usr/bin/env python3
"""Pronunciation-by-analogy evaluation for the G2P module.

Oz's direction (2026-12-11): the wuh/cuh/pluh miss is about
invented spellings / personal variants working properly in
general, not just those three sounds. This script evaluates —
it does not ship a mechanism change. The shipped module
(g2p.py / hal.G2pModule) is untouched; every variant here is a
prototype inside this file.

Variants evaluated:

a. graphone      — the shipped joint-sequence model (baseline).
b. analogy       — full mechanism swap for unseen words:
                   segmentation analogy. The lexicon's
                   letter->phoneme alignments (g2p.align_cost)
                   are cut into every contiguous chunk; an
                   unseen spelling is segmented into chunks
                   copied from lexicon words, preferring long
                   chunks (score = letters^2 + a small frequency
                   term). Pieces are position-aware (prefix /
                   suffix / medial / whole), so word-final "uh"
                   copies from word-final evidence (duh/huh/suh
                   -> /ʌ/) instead of medial "uh" (/u/+/h/).
c. fallback      — graphone, unless its mean per-segment
                   confidence is below a threshold, in which
                   case analogy. Threshold swept and reported;
                   the chosen value is tuned on the held-out
                   set and flagged as such (optimistic).
d. hybrid        — graphone onset/consonants, analogy rime:
                   splice the analogy prediction's rime (last
                   stressed vowel onward) onto the graphone
                   prediction's pre-rime. Rhymecrafter families
                   key on the rime, so this aims the analogy
                   at the part that decides family membership.
e. uh-rule       — graphone plus the narrow patch: word-final
                   consonant+"uh" forces the rime to /ʌ/.
                   Cheap comparison point: what the patch alone
                   buys vs a general mechanism.

Test sets:

1. held-out — the exact Nov 20 split, recovered from
   train_g2p.py (seed 20261120, 2,000 test words sampled from
   sorted lexicon words; 2,151 pairs with variants). The
   analogy index for this set is built from TRAIN pairs only,
   so no test word can copy itself.
2. invented — eval_invented_set.json: oz's sounds, lyric
   reductions, dropped-g forms, respellings, elongations.
   The analogy index is the full lexicon minus the target
   word itself. Entries already in CMUdict are marked
   in_lexicon; the unknown-only subset is primary, because
   dictionary-first means the guesser never sees known words
   in production.

Metrics per variant per set: coverage (guess recall — the
dictionary recall in recall_results.json is untouched by
construction, since dictionary-first is not modified),
word accuracy, rime accuracy (repo rime(): last stressed
vowel onward), phoneme error rate, and family matching on
the invented set's variant groups (all spellings in a group
landing on one predicted rime, and that rime being the
expected one).

Usage: python3 eval_analogy.py [--quick N]
  --quick N evaluates only the first N held-out pairs
  (smoke test; numbers are not the real ones).
Writes eval_results.json next to this file and prints tables.
Graphone predictions are cached in eval_cache.json (the
lattice posterior pass is ~0.25s/word); delete the cache to
force recomputation. The cache is a local artifact, not
committed.
"""

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from english_ipa import is_vowel
from g2p import G2pModel, MODEL_DIR, align_cost, segments_of, stress_of
from train_g2p import SEED, N_TEST_WORDS, load_pairs, levenshtein, rime

HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / "eval_cache.json"
RESULTS_PATH = HERE / "eval_results.json"
INVENTED_PATH = HERE / "eval_invented_set.json"

# Analogy chunk limits: pieces longer than this are whole-word
# copies in disguise; the point is subword analogy.
MAX_PIECE_LETTERS = 8
FREQ_WEIGHT = 0.0  # piece-frequency term weight; --freq-weight.
# Sensitivity (Dec 11 eval): 0.0 beat 0.05/0.1 on both test
# sets and 0.5+ collapsed (common short pieces outscore honest
# long chunks). Pure length^2 segmentation; frequency still
# chooses the best units for each piece. Selected after seeing
# the sensitivity table — disclosed in ANALOGY-EVAL.md.
MAX_PIECE_GRAPHONES = 5


# -- analogy prototype ---------------------------------------------------


class AnalogyIndex:
    """Substring -> phoneme-chunk index built from lexicon
    alignments, plus the segmentation-analogy predictor.

    Every (word, units) pair is aligned into graphones with
    g2p.align_cost (the same cost DP that seeds graphone
    training). Every contiguous run of graphones becomes a
    candidate piece: its letters map to its phoneme units.
    Pieces are position-aware — prefix / suffix / medial /
    whole-word — because a chunk's reading depends on where
    it sits: word-final "uh" is /ʌ/ in duh/huh/suh/ruh (6 of
    the 14 -uh-final lexicon words, the largest bloc), while
    medial "uh" mostly reads /u/+/h/ (muhammad-style). A
    position-blind index lets the medial evidence outvote
    the final evidence, which is the graphone model's
    original sin in miniature. For each (letters, position)
    we keep the most frequent unit tuple (ties broken
    deterministically), so the eval reports what the lexicon
    actually supports rather than assuming it.
    """

    def __init__(self, pairs):
        counts = defaultdict(Counter)
        for word, units in pairs:
            seq = align_cost(word, units)
            if not seq:
                continue
            offsets = []
            pos = 0
            for g, _ in seq:
                offsets.append(pos)
                pos += len(g)
            for i in range(len(seq)):
                letters = ""
                chunk = []
                for j in range(i, min(len(seq),
                                       i + MAX_PIECE_GRAPHONES)):
                    g, p = seq[j]
                    letters += g
                    if len(letters) > MAX_PIECE_LETTERS:
                        break
                    chunk.extend(p)
                    start = offsets[i]
                    end = start + len(letters)
                    if start == 0 and end == len(word):
                        cls = "whole"
                    elif start == 0:
                        cls = "prefix"
                    elif end == len(word):
                        cls = "suffix"
                    else:
                        cls = "medial"
                    counts[(letters, cls)][tuple(chunk)] += 1
        self.best = {}
        self.best_count = {}
        for key, counter in counts.items():
            # most frequent; tie -> lexicographically smallest
            # unit tuple, so the index is deterministic.
            units, n = sorted(counter.items(),
                              key=lambda kv: (-kv[1], kv[0]))[0]
            self.best[key] = units
            self.best_count[key] = n

    def _lookup(self, piece, cls):
        """Best units for a piece in a position class.

        Exact class first. The only fallback is medial
        evidence for a prefix/suffix piece (a chunk seen
        mid-word but never at that edge). There is no
        cross-edge fallback and no substring-as-whole-word
        copy: position is the point of the index, and a
        permissive fallback lets one long substring copy
        outscore honest segmentation (wuh copying a medial
        "wuh" chunk whole instead of w + final "uh")."""
        if (piece, cls) in self.best:
            return (self.best[(piece, cls)],
                    self.best_count[(piece, cls)])
        if cls in ("prefix", "suffix") \
                and (piece, "medial") in self.best:
            return (self.best[(piece, "medial")],
                    self.best_count[(piece, "medial")])
        return None

    def predict(self, word):
        """Segment `word` into copied chunks, maximizing
        sum(len(piece)^2 + FREQ_WEIGHT*log1p(piece frequency)).

        The quadratic term is the analogy pressure: one long
        copied chunk beats several short ones covering the
        same letters. Letters with no piece at all (never
        seen in the lexicon) are skipped with a penalty, so
        coverage stays 1.0 unless the word is empty.
        Returns {segments, stress, pieces} or None.
        """
        word = word.lower()
        if not word:
            return None
        n = len(word)
        # dp[i] = (score, pieces) for word[:i]; pieces are
        # (letters, units) so position class is baked in.
        dp = [None] * (n + 1)
        dp[0] = (0.0, [])
        for i in range(n):
            if dp[i] is None:
                continue
            score, pieces = dp[i]
            for j in range(i + 1,
                           min(n, i + MAX_PIECE_LETTERS) + 1):
                piece = word[i:j]
                if i == 0 and j == n:
                    cls = "whole"
                elif i == 0:
                    cls = "prefix"
                elif j == n:
                    cls = "suffix"
                else:
                    cls = "medial"
                found = self._lookup(piece, cls)
                if found is None:
                    continue
                units, count = found
                s = (score + len(piece) ** 2
                     + FREQ_WEIGHT * math.log1p(count))
                if dp[j] is None or s > dp[j][0]:
                    dp[j] = (s, pieces + [(piece, units)])
            # skip an unseen letter (silent, penalized)
            s = score - 2.0
            if dp[i + 1] is None or s > dp[i + 1][0]:
                dp[i + 1] = (s, pieces + [(word[i:i + 1] + "∅",
                                            ())])
        if dp[n] is None:
            return None
        units = []
        for _, chunk in dp[n][1]:
            units.extend(chunk)
        if not units:
            return None
        units = normalize_stress(units)
        return {"segments": segments_of(units),
                "stress": stress_of(units),
                "pieces": [p for p, _ in dp[n][1]]}


def normalize_stress(units):
    """Copied chunks carry their source stress; a chunk copied
    from an unstressed position can leave the whole guess
    with no stressed vowel. Promote the first vowel to
    primary in that case (monosyllable chunks are the common
    case). Multiple primaries are left as copied — rime()
    reads the last stressed vowel either way, and inventing
    a demotion rule would be tuning by hand."""
    stresses = stress_of(units)
    if any(s in ("1", "2") for s in stresses):
        return units
    out = []
    promoted = False
    for u in units:
        seg = u[:-1] if u and u[-1] in "012" else u
        if not promoted and is_vowel(seg):
            out.append(seg + "1")
            promoted = True
        else:
            out.append(u)
    return out


# -- variant constructors -------------------------------------------------


def rime_start(segments, stress):
    """Index where rime() starts, or None. Mirrors train_g2p.rime:
    last 1/2-stressed segment, else last segment carrying any
    stress digit."""
    idx = None
    for i, s in enumerate(stress):
        if s in ("1", "2"):
            idx = i
    if idx is None:
        for i, s in enumerate(stress):
            if s is not None:
                idx = i
    return idx


def hybrid_predict(graphone, analogy):
    """Graphone pre-rime + analogy rime. Falls back to the
    graphone prediction when either side has no rime."""
    if graphone is None:
        return analogy
    if analogy is None:
        return graphone
    gi = rime_start(graphone["segments"], graphone["stress"])
    ai = rime_start(analogy["segments"], analogy["stress"])
    if gi is None or ai is None:
        return graphone
    return {
        "segments": graphone["segments"][:gi]
        + analogy["segments"][ai:],
        "stress": graphone["stress"][:gi] + analogy["stress"][ai:],
    }


UH_RULE = re.compile(r"[bcdfghjklmnpqrstvwxyz]uh$")


def uh_rule_predict(word, graphone):
    """The narrow patch: consonant-final -uh forces rime /ʌ/,
    onset kept from the graphone guess."""
    if graphone is None or not UH_RULE.search(word.lower()):
        return graphone
    gi = rime_start(graphone["segments"], graphone["stress"])
    if gi is None:
        return graphone
    return {
        "segments": graphone["segments"][:gi] + ["ʌ"],
        "stress": graphone["stress"][:gi] + ["1"],
    }


# -- metrics ---------------------------------------------------------------


def score_predictions(items):
    """items: list of (expected_segments, expected_stress,
    prediction-or-None). Returns coverage / word / rime
    accuracy / PER. A missing guess counts wrong everywhere."""
    n = len(items)
    guessed = word_ok = rime_ok = 0
    per_sum = 0.0
    for exp_seg, exp_stress, pred in items:
        if pred is None:
            per_sum += 1.0
            continue
        guessed += 1
        if pred["segments"] == exp_seg:
            word_ok += 1
        per_sum += (levenshtein(pred["segments"], exp_seg)
                    / max(len(exp_seg), 1))
        if (rime(pred["segments"], pred["stress"])
                == rime(exp_seg, exp_stress)):
            rime_ok += 1
    return {
        "n": n,
        "coverage": guessed / n if n else 0.0,
        "word_accuracy": word_ok / n if n else 0.0,
        "rime_accuracy": rime_ok / n if n else 0.0,
        "phoneme_error_rate": per_sum / n if n else 0.0,
    }


def family_matching(entries, predictions):
    """entries: invented-set dicts; predictions: word -> pred.
    For each group with >=2 spellings: consistent = every
    spelling lands on the same predicted rime; correct = that
    rime is the expected rime (groups are built so members
    share an expected rime; probly/uv-style arguable members
    are reported, not hidden)."""
    groups = defaultdict(list)
    for e in entries:
        groups[e["group"]].append(e)
    out = {}
    for group, members in sorted(groups.items()):
        # pairwise/member rates are computed by the caller from
        # predicted_rimes; see family_summary().
        if len(members) < 2:
            continue
        pred_rimes = {}
        for e in members:
            pred = predictions.get(e["word"])
            pred_rimes[e["word"]] = (
                list(rime(pred["segments"], pred["stress"]))
                if pred else None)
        distinct = {tuple(v) for v in pred_rimes.values() if v}
        expected = {tuple(rime(e["segments"], e["stress"]))
                    for e in members}
        out[group] = {
            "members": [e["word"] for e in members],
            "predicted_rimes": pred_rimes,
            "consistent": len(distinct) == 1
            and all(pred_rimes.values()),
            "correct": len(distinct) == 1
            and distinct == expected,
            "expected_rimes": [list(r) for r in sorted(expected)],
        }
    return out


def family_summary(fam, entries, predictions):
    """Aggregate family metrics beyond all-or-nothing group
    consistency (which one stray spelling sinks): pairwise
    same-rime rate within groups, and member rime correctness
    against each entry's own expected rime."""
    pairs = same = 0
    for g in fam.values():
        rimes = [tuple(v) if v else None
                 for v in g["predicted_rimes"].values()]
        for i in range(len(rimes)):
            for j in range(i + 1, len(rimes)):
                pairs += 1
                if rimes[i] is not None and rimes[i] == rimes[j]:
                    same += 1
    member_ok = member_n = 0
    for e in entries:
        if len([x for x in entries
                if x["group"] == e["group"]]) < 2:
            continue
        member_n += 1
        pred = predictions.get(e["word"])
        if pred and (rime(pred["segments"], pred["stress"])
                     == rime(e["segments"], e["stress"])):
            member_ok += 1
    return {
        "pairwise_same_rime": same / pairs if pairs else 0.0,
        "pairs": pairs,
        "member_rime_correct": (member_ok / member_n
                                if member_n else 0.0),
        "members": member_n,
    }


# -- graphone predictions, cached ------------------------------------------


def graphone_predictions(model, words, cache):
    """predict() with an on-disk cache: the lattice posterior
    pass costs ~0.25s/word and the held-out set is 2,151
    words, so reruns must not repay it."""
    out = {}
    dirty = False
    for i, word in enumerate(words):
        if word in cache:
            out[word] = cache[word]
            continue
        pred = model.predict(word)
        entry = None
        if pred is not None:
            entry = {"segments": pred["segments"],
                     "stress": pred["stress"],
                     "confidence": pred["confidence"]}
        cache[word] = entry
        out[word] = entry
        dirty = True
        if i % 200 == 0:
            print(f"  graphone {i}/{len(words)}", flush=True)
    if dirty:
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False),
                              encoding="utf-8")
    return out


def mean_confidence(pred):
    if not pred or not pred.get("confidence"):
        return 0.0
    return sum(pred["confidence"]) / len(pred["confidence"])


# -- main -------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Analogy vs graphone G2P evaluation.")
    parser.add_argument("--quick", type=int, default=None,
                        help="only first N held-out pairs (smoke)")
    parser.add_argument("--freq-weight", type=float, default=0.0,
                        help="analogy piece-frequency weight "
                             "(sensitivity check)")
    parser.add_argument("--no-write", action="store_true",
                        help="print tables only, do not overwrite "
                             "eval_results.json")
    args = parser.parse_args(argv)
    global FREQ_WEIGHT
    FREQ_WEIGHT = args.freq_weight
    t0 = time.time()

    pairs, skipped = load_pairs(HERE / "repo.db", "en")
    by_word = {}
    for word, units in pairs:
        by_word.setdefault(word, []).append(units)
    rng = random.Random(SEED)
    test_words = set(rng.sample(sorted(by_word), N_TEST_WORDS))
    test_pairs = [(w, u) for w in sorted(test_words)
                  for u in by_word[w]]
    train_pairs = [(w, u) for w, us in by_word.items()
                   if w not in test_words for u in us]
    if args.quick:
        test_pairs = test_pairs[:args.quick]
    print(f"pairs {len(pairs)} (skipped {skipped}), "
          f"train {len(train_pairs)}, test {len(test_pairs)}",
          flush=True)

    invented = json.loads(
        INVENTED_PATH.read_text(encoding="utf-8"))["entries"]
    known = set((MODEL_DIR / "words-en.txt")
                .read_text(encoding="utf-8").split())
    for e in invented:
        e["in_lexicon"] = e["word"] in known
    invented_unknown = [e for e in invented if not e["in_lexicon"]]
    print(f"invented {len(invented)} "
          f"({len(invented_unknown)} unknown to lexicon)",
          flush=True)

    model = G2pModel.load(MODEL_DIR, "en")
    cache = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    words_needed = sorted({w for w, _ in test_pairs}
                          | {e["word"] for e in invented})
    graphone = graphone_predictions(model, words_needed, cache)
    print(f"graphone predictions ready ({time.time()-t0:.0f}s)",
          flush=True)

    print("building analogy index (train pairs)...", flush=True)
    analogy_train = AnalogyIndex(train_pairs)
    print(f"  {len(analogy_train.best)} pieces; "
          f"final 'uh' -> {analogy_train.best.get(('uh', 'suffix'))} "
          f"(count {analogy_train.best_count.get(('uh', 'suffix'))})",
          flush=True)
    print("building analogy index (full lexicon)...", flush=True)
    analogy_full = AnalogyIndex(pairs)
    print(f"  {len(analogy_full.best)} pieces; "
          f"final 'uh' -> {analogy_full.best.get(('uh', 'suffix'))} "
          f"(count {analogy_full.best_count.get(('uh', 'suffix'))})",
          flush=True)

    # Per-word predictions for every variant. Analogy on the
    # invented set must not copy the target word itself: the
    # full index contains whole-word pieces for lexicon words,
    # so for in-lexicon invented entries the analogy could
    # trivially copy itself. Guard: if the segmentation is a
    # single piece equal to the word, re-run with that piece
    # banned. (Unknown words cannot self-copy by construction.)
    def analogy_predict(word, index):
        pred = index.predict(word)
        if pred and pred["pieces"] == [word.lower()]:
            key = (word.lower(), "whole")
            saved = index.best.pop(key, None)
            saved_n = index.best_count.pop(key, None)
            try:
                pred = index.predict(word)
            finally:
                if saved is not None:
                    index.best[key] = saved
                    index.best_count[key] = saved_n
        return pred

    def variants_for(word, index):
        g = graphone.get(word)
        a = analogy_predict(word, index)
        return {
            "graphone": g,
            "analogy": a,
            "hybrid": hybrid_predict(g, a),
            "uh_rule": uh_rule_predict(word, g),
            "_mean_confidence": mean_confidence(g),
        }

    held = [(w, segments_of(u), stress_of(u),
             variants_for(w, analogy_train))
            for w, u in test_pairs]
    inv = [(e, variants_for(e["word"], analogy_full))
           for e in invented]
    print(f"variant predictions ready ({time.time()-t0:.0f}s)",
          flush=True)

    # Fallback threshold sweep on held-out rime accuracy.
    sweep = []
    for threshold in [round(0.30 + 0.05 * i, 2) for i in range(14)]:
        items = []
        for w, seg, stress, v in held:
            pred = (v["analogy"]
                    if v["_mean_confidence"] < threshold
                    else v["graphone"])
            items.append((seg, stress, pred))
        m = score_predictions(items)
        fired = sum(1 for _, _, _, v in held
                    if v["_mean_confidence"] < threshold)
        sweep.append({"threshold": threshold,
                      "fired_fraction": fired / len(held),
                      **m})
    best = max(sweep, key=lambda s: (s["rime_accuracy"],
                                     s["word_accuracy"]))
    threshold = best["threshold"]
    print(f"fallback threshold sweep best: {threshold} "
          f"(rime {best['rime_accuracy']:.4f}, fires "
          f"{best['fired_fraction']:.1%})", flush=True)

    def with_fallback(v):
        return (v["analogy"] if v["_mean_confidence"] < threshold
                else v["graphone"])

    variant_names = ["graphone", "analogy", "fallback",
                     "hybrid", "uh_rule"]

    def pick(v, name):
        return with_fallback(v) if name == "fallback" else v[name]

    results = {
        "seed": SEED,
        "held_out_pairs": len(test_pairs),
        "train_pairs": len(train_pairs),
        "invented_entries": len(invented),
        "invented_unknown": len(invented_unknown),
        "analogy_pieces_train": len(analogy_train.best),
        "analogy_pieces_full": len(analogy_full.best),
        "uh_piece_train": {
            "units": list(analogy_train.best.get(
                ("uh", "suffix"), ())),
            "count": analogy_train.best_count.get(
                ("uh", "suffix"))},
        "uh_piece_full": {
            "units": list(analogy_full.best.get(
                ("uh", "suffix"), ())),
            "count": analogy_full.best_count.get(
                ("uh", "suffix"))},
        "fallback_threshold": threshold,
        "fallback_sweep": sweep,
        "sets": {},
    }

    sets = {
        "held_out": [(seg, stress, v) for _, seg, stress, v in held],
        "invented_all": [(e["segments"], e["stress"], v)
                         for e, v in inv],
        "invented_unknown": [(e["segments"], e["stress"], v)
                             for e, v in inv
                             if not e["in_lexicon"]],
        "invented_arguable_excluded": [
            (e["segments"], e["stress"], v) for e, v in inv
            if not e["in_lexicon"] and not e["arguable"]],
    }
    for set_name, rows in sets.items():
        results["sets"][set_name] = {}
        for name in variant_names:
            results["sets"][set_name][name] = score_predictions(
                [(seg, stress, pick(v, name))
                 for seg, stress, v in rows])

    # Family matching per variant (invented set, all entries:
    # family membership is about spellings oz writes, known
    # or not — but predictions are the guesser's, so known
    # words show what the guesser would do unaided).
    results["family_matching"] = {}
    for name in variant_names:
        preds = {e["word"]: pick(v, name) for e, v in inv}
        fam = family_matching(invented, preds)
        results["family_matching"][name] = {
            "groups": fam,
            "consistent": sum(1 for g in fam.values()
                              if g["consistent"]),
            "correct": sum(1 for g in fam.values() if g["correct"]),
            "total_groups": len(fam),
            **family_summary(fam, invented, preds),
        }

    # The motivating case, explicitly.
    results["wuh_cuh_pluh"] = {}
    for word in ("suh", "wuh", "cuh", "pluh"):
        v = variants_for(word, analogy_full)
        results["wuh_cuh_pluh"][word] = {
            name: ({"segments": pick(v, name)["segments"],
                    "rime": list(rime(pick(v, name)["segments"],
                                      pick(v, name)["stress"]))}
                   if pick(v, name) else None)
            for name in variant_names}
        results["wuh_cuh_pluh"][word]["graphone_mean_confidence"] \
            = v["_mean_confidence"]
        results["wuh_cuh_pluh"][word]["analogy_pieces"] \
            = v["analogy"]["pieces"] if v["analogy"] else None

    # Per-entry invented detail, for the write-up's error table.
    results["invented_detail"] = []
    for e, v in inv:
        row = {"word": e["word"], "in_lexicon": e["in_lexicon"],
               "arguable": e["arguable"], "group": e["group"],
               "expected": e["segments"],
               "expected_rime": list(rime(e["segments"],
                                          e["stress"])),
               "graphone_mean_confidence": v["_mean_confidence"],
               "analogy_pieces": (v["analogy"]["pieces"]
                                  if v["analogy"] else None)}
        for name in variant_names:
            pred = pick(v, name)
            row[name] = ({"segments": pred["segments"],
                          "rime": list(rime(pred["segments"],
                                            pred["stress"]))}
                         if pred else None)
        results["invented_detail"].append(row)

    # Confidence distribution on held-out (for the fallback
    # justification): deciles of mean confidence, split by
    # whether the graphone rime was right.
    confs = sorted(v["_mean_confidence"] for _, _, _, v in held)
    results["confidence_deciles_held_out"] = [
        confs[min(len(confs) - 1, int(q * len(confs)))]
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)]

    results["freq_weight"] = FREQ_WEIGHT
    if not args.no_write:
        RESULTS_PATH.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8")

    for set_name in sets:
        print(f"\n== {set_name} "
              f"(n={results['sets'][set_name]['graphone']['n']})")
        print(f"{'variant':<10} {'cover':>6} {'word':>7} "
              f"{'rime':>7} {'PER':>7}")
        for name in variant_names:
            m = results["sets"][set_name][name]
            print(f"{name:<10} {m['coverage']:>6.3f} "
                  f"{m['word_accuracy']:>7.4f} "
                  f"{m['rime_accuracy']:>7.4f} "
                  f"{m['phoneme_error_rate']:>7.4f}")
    print("\n== family matching (invented groups)")
    for name in variant_names:
        f = results["family_matching"][name]
        print(f"{name:<10} consistent {f['consistent']}/"
              f"{f['total_groups']}  correct {f['correct']}/"
              f"{f['total_groups']}  pairwise "
              f"{f['pairwise_same_rime']:.3f}  member-rime "
              f"{f['member_rime_correct']:.3f}")
    print("\n== wuh/cuh/pluh")
    for word, row in results["wuh_cuh_pluh"].items():
        print(word, {k: (v["segments"] if v else None)
                     for k, v in row.items()
                     if k in variant_names},
              "pieces", row["analogy_pieces"])
    print(f"\nresults -> {RESULTS_PATH} "
          f"({time.time()-t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
