#!/usr/bin/env python3
"""CLI for the repository (slices 1+2).

Usage:
    python3 cli.py build [--dict ../ipa/cmudict.dict]
                         [--german-dict data/de-ipa-dict.txt] [--db repo.db]
    python3 cli.py decode <ipa> [--limit N] [--lang en|de]
    python3 cli.py lookup <word> [--lang en|de]
    python3 cli.py recall [--db repo.db]

decode submits an IPA string through the HAL (exact-IPA passthrough)
and prints ALL matching candidates, language-tagged — completeness
over relevance, so the total is always shown even when the display
is truncated. Candidates are language-tagged; a decode runs across
languages unless --lang restricts it.

Examples:
    python3 cli.py decode kæt
    python3 cli.py decode /kɑɹtələdʒ/
    python3 cli.py decode "k æ t"
    python3 cli.py decode haʊs
    python3 cli.py decode suh     # unknown word -> g2p guess, then decode
    python3 cli.py lookup cartilage
    python3 cli.py lookup Haus --lang de
    python3 cli.py g2p wuh        # guess a pronunciation for an unknown word
    python3 cli.py g2p cat        # known word: shows the real entries instead
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build
import decoder
import recall_test
from hal import CannotTranslate, G2pModule, default_hal
from store import open_store

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "repo.db"
DEFAULT_DICT = HERE.parent / "ipa" / "cmudict.dict"
DEFAULT_GERMAN_DICT = HERE / "data" / "de-ipa-dict.txt"


def fmt(entry):
    variants = f" (v{entry['variant'] + 1})" if entry["variant"] else ""
    return (f"{entry['word']}{variants}  [{entry['language']}]  "
            f"{entry['normalized_ipa']}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Repository: HAL -> decoder over CMUdict + ipa-dict/de.")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="build repo.db from all sources")
    p_build.add_argument("--dict", default=str(DEFAULT_DICT))
    p_build.add_argument("--german-dict", default=str(DEFAULT_GERMAN_DICT))
    p_build.add_argument("--no-german", action="store_true",
                         help="build English only (slice 1)")

    p_decode = sub.add_parser(
        "decode", help="submit IPA through the HAL, list all matches")
    p_decode.add_argument("ipa")
    p_decode.add_argument("--limit", type=int, default=50)
    p_decode.add_argument("--lang", default=None,
                          help="restrict candidates to a language")

    p_lookup = sub.add_parser("lookup", help="show a word's entries")
    p_lookup.add_argument("word")
    p_lookup.add_argument("--lang", default=None,
                          help="restrict to a language")

    p_g2p = sub.add_parser(
        "g2p", help="guess a pronunciation for an unknown word")
    p_g2p.add_argument("word")
    p_g2p.add_argument("--lang", default=None,
                       help="guess in this language only (en|de)")

    sub.add_parser("recall", help="run the round-trip recall test")

    args = parser.parse_args(argv)

    if args.cmd == "build":
        counts, by_source = build.build(
            args.dict, args.db,
            None if args.no_german else args.german_dict)
        print(f"built {args.db}: {counts['entries']} entries, "
              f"{counts['words']} words, {counts['syllables']} syllables, "
              f"{counts['segments']} segments")
        for lang, (n, skipped) in by_source.items():
            print(f"  {lang}: {n} entries"
                  + (f", {skipped} skipped" if skipped else ""))
        return 0

    if args.cmd == "recall":
        return recall_test.main(["--db", args.db,
                                 "--dict", str(DEFAULT_DICT),
                                 "--german-dict", str(DEFAULT_GERMAN_DICT)])

    store = open_store(args.db)
    if store.counts()["entries"] == 0:
        print(f"database {args.db} is empty — run `cli.py build` first.",
              file=sys.stderr)
        return 1

    if args.cmd == "decode":
        hal = default_hal(store)
        try:
            hal_result = hal.translate(args.ipa)
        except CannotTranslate as e:
            print(f"HAL could not translate that input:\n{e}",
                  file=sys.stderr)
            return 2
        # G2P guesses are shown with their provenance: the guessed
        # IPA, the language, the per-segment confidence, and the
        # mark that this is a prediction, not a dictionary entry.
        # Exact-IPA output is unchanged (byte-identical to before).
        for r in hal_result:
            if r.module == "g2p":
                ipa = "/" + "".join(r.segments) + "/"
                conf = " ".join(f"{c:.2f}" for c in r.confidence)
                stress = "".join(s or "-" for s in (r.stress or []))
                print(f"-- HAL: g2p guessed {ipa} [{r.language}] "
                      f"(predicted, not a dictionary entry)")
                print(f"   confidence: {conf}")
                print(f"   stress:     {stress}")
        hits = decoder.decode(store, hal_result)
        if len(hal_result) > 1:
            print(f"-- HAL: {len(hal_result)} segmentations of the "
                  f"input; candidates are the union")
        if args.lang:
            hits = [h for h in hits if h["language"] == args.lang]
        for row in hits[:args.limit]:
            print(fmt(row))
        print(f"-- {len(hits)} candidate{'s' if len(hits) != 1 else ''}"
              + (f" (showing {min(len(hits), args.limit)})"
                 if len(hits) > args.limit else ""))
        return 0

    if args.cmd == "g2p":
        # dictionary first: a known word is looked up, never guessed.
        rows = store.lookup_word(args.word, language=args.lang)
        if rows:
            print(f"{args.word!r} is in the lexicon — "
                  f"no guess, the real entries:")
            for row in rows:
                print(f"  {fmt(row)}")
            return 0
        module = G2pModule(languages=(args.lang,) if args.lang
                           else ("en", "de"))
        try:
            results = module.translate(args.word, None)
        except CannotTranslate as e:
            print(f"could not guess a pronunciation:\n{e}",
                  file=sys.stderr)
            return 2
        for r in results:
            model = module._load()[r.language]
            prov = model.provenance
            ipa = "/" + "".join(r.segments) + "/"
            conf = " ".join(f"{c:.2f}" for c in r.confidence)
            stress = "".join(s or "-" for s in (r.stress or []))
            print(f"{args.word} [{r.language}]  {ipa}")
            print(f"  confidence: {conf}")
            print(f"  stress:     {stress}")
            print(f"  provenance: g2p-prediction, model "
                  f"{prov['model']} {prov['version']}, trained on "
                  f"{prov['trained_on']['source']} "
                  f"({prov['trained_on']['pairs']} pairs)")
            hits = decoder.decode(store, [r])
            if hits:
                print(f"  pronounced like: "
                      + ", ".join(f"{h['word']} [{h['language']}]"
                                  for h in hits[:10])
                      + (f" (+{len(hits) - 10} more)"
                         if len(hits) > 10 else ""))
            else:
                print("  pronounced like: (no dictionary word "
                      "has this pronunciation)")
        return 0

    if args.cmd == "lookup":
        rows = store.lookup_word(args.word, language=args.lang)
        if not rows:
            print(f"no entry for {args.word!r}", file=sys.stderr)
            return 1
        for row in rows:
            full = store.entry(row["id"])
            syl = " · ".join(
                "".join(s["onset"]) + s["nucleus"] + "".join(s["coda"])
                for s in full["syllables"])
            print(f"{full['word']} (variant {full['variant'] + 1}) "
                  f"[{full['language']}]")
            print(f"  ipa:        {full['normalized_ipa']}")
            print(f"  verbatim:   {full['verbatim']} "
                  f"[{full['verbatim_convention']}]")
            print(f"  syllables:  {syl}")
            print(f"  derivation: {len(full['derivation']['steps'])} "
                  f"steps via {full['derivation']['adapter']} "
                  f"{full['derivation']['adapter_version']}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
