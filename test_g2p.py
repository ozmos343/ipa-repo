#!/usr/bin/env python3
"""Tests for the G2P HAL module (g2p.py + hal.G2pModule).

Runs against the trained models in g2p_models/ and repo.db. The
contract under test:

1. dictionary first — known words are never guessed (suh IS in
   CMUdict; cat and Haus are too);
2. unknown words are guessed with per-segment confidence below 1.0
   and a stress pattern of matching length;
3. wuh/cuh/pluh share a rime with suh, as oz expects;
4. deterministic — the same input twice gives the same output;
5. IPA input never triggers g2p (the gate is letters-only);
6. the HAL's existing behavior for known words is unchanged
   (decode haʊs -> the same 8 candidates; lookup cartilage ->
   both variants).

German checks run only when the German model is present
(g2p-de-1.0.json); German G2P is deferred (oz, 2026-11-20),
so a run without it skips those checks with a note instead of
failing them.

Usage: python3 test_g2p.py [--db repo.db]
Exit code 0 only if every check passes.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decoder
from hal import CannotTranslate, G2pModule, default_hal
from store import open_store
from train_g2p import rime

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "repo.db"
MODEL_DIR = HERE / "g2p_models"

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name
          + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="G2P module tests.")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    args = parser.parse_args(argv)
    store = open_store(args.db)
    module = G2pModule()
    has_de = (MODEL_DIR / "g2p-de-1.0.json").exists()
    if not has_de:
        print("NOTE: no German model (g2p-de-1.0.json) — "
              "German G2P deferred, German checks skipped")

    # 1. dictionary first: known words are never guessed.
    # Haus/Nacht are German; they are only checked when the
    # German model is present (otherwise the module has no
    # German word list to know them by).
    known = ["cat", "suh"] + (["Haus", "Nacht"] if has_de else [])
    for word in known:
        try:
            module.translate(word, None)
            check(f"known word not guessed: {word}", False,
                  "module guessed for a lexicon word")
        except CannotTranslate as e:
            check(f"known word not guessed: {word}",
                  "in the lexicon" in str(e), str(e))

    # 2. unknown words are guessed, with confidence < 1.0 and
    # matching-length stress.
    guesses = {}
    for word in ("wuh", "cuh", "pluh", "yeet", "rizz"):
        try:
            results = module.translate(word, None)
        except CannotTranslate as e:
            check(f"unknown word guessed: {word}", False, str(e))
            continue
        check(f"unknown word guessed: {word}", len(results) >= 1)
        for r in results:
            check(f"  {word} [{r.language}] confidence < 1.0",
                  all(0.0 < c < 1.0 for c in r.confidence),
                  str(r.confidence))
            check(f"  {word} [{r.language}] stress matches segments",
                  r.stress is not None
                  and len(r.stress) == len(r.segments))
            check(f"  {word} [{r.language}] module is g2p",
                  r.module == "g2p")
        guesses[word] = {r.language: r for r in results}

    # 3. wuh/cuh/pluh share a rime with suh (whose real
    # pronunciation is /sʌ/ from the lexicon).
    from english_ipa import is_vowel
    from g2p import stress_of, units_from_entry
    suh = store.lookup_word("suh", language="en")[0]
    suh_units = units_from_entry(suh["phonemes"], suh["stress"],
                                 is_vowel)
    suh_rime = rime(suh["phonemes"], stress_of(suh_units))
    for word in ("wuh", "cuh", "pluh"):
        r = guesses.get(word, {}).get("en")
        if r is None:
            check(f"{word} shares suh's rime", False, "no en guess")
            continue
        got = rime(r.segments, r.stress)
        check(f"{word} shares suh's rime (/ʌ/)", got == suh_rime,
              f"got {got}, want {suh_rime}")

    # 4. deterministic: same input twice, same output.
    a = module.translate("wuh", None)
    b = module.translate("wuh", None)
    check("deterministic: wuh twice identical",
          [(r.segments, r.confidence, r.language) for r in a]
          == [(r.segments, r.confidence, r.language) for r in b])

    # 5. IPA input never triggers g2p.
    for ipa in ("kæt", "/kɑɹtələdʒ/", "haʊs", "k æ t"):
        try:
            module.translate(ipa, None)
            check(f"IPA not guessed: {ipa}", False,
                  "g2p translated IPA input")
        except CannotTranslate:
            check(f"IPA not guessed: {ipa}", True)

    # 6. existing HAL behavior for known words is unchanged.
    # The store is passed so the g2p gate's stored-pronunciation
    # check is active, as in the real call sites.
    hal = default_hal(store)
    hits = decoder.decode(store, hal.translate("haʊs"))
    got = sorted((h["word"], h["language"]) for h in hits)
    want = sorted([("Haus", "de"), ("House", "de"), ("haus", "de"),
                   ("haus", "en"), ("hause", "en"), ("hauss", "en"),
                   ("hauß", "de"), ("house", "en")])
    check("decode haʊs still returns the same 8 candidates",
          got == want, f"got {got}")
    rows = store.lookup_word("cartilage")
    check("lookup cartilage still shows both variants",
          len(rows) == 2
          and {tuple(r["phonemes"]) for r in rows}
          == {("k", "ɑ", "ɹ", "t", "ə", "l", "ə", "dʒ"),
              ("k", "ɑ", "ɹ", "t", "ə", "l", "ɪ", "dʒ")})

    # German: a known word is not guessed; an invented German word
    # is guessed in German. Skipped when the German model is
    # absent (German G2P deferred).
    if has_de:
        try:
            module.translate("Straße", None)
            check("known German word not guessed: Straße", False)
        except CannotTranslate as e:
            check("known German word not guessed: Straße",
                  "in the lexicon" in str(e))
        try:
            results = module.translate("Schmusepuh", None)
            de = [r for r in results if r.language == "de"]
            check("invented German word guessed: Schmusepuh",
                  len(de) == 1 and len(de[0].segments) > 0)
            if de:
                print(f"  Schmusepuh [de] /{''.join(de[0].segments)}/ "
                      f"conf {[round(c, 2) for c in de[0].confidence]}")
        except CannotTranslate as e:
            check("invented German word guessed: Schmusepuh", False,
                  str(e))

    store.close()
    print(f"{len(FAILURES)} failures" if FAILURES else "ALL PASS")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
