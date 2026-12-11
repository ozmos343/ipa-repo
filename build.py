"""Build the repository database from its sources (slices 1+2).

Write side: one source per language through its adapter into the
store. For each line: convert the verbatim source transcription to
normalized IPA (both kept, derivation linking them), derive the
syllable level (per-language versioned heuristic) and the segment
level, store all three under the entry. All variants kept as separate
entries.

The derivation is recorded once per (source, adapter version) in
the derivation-patterns table — the pattern is registered when the
source is, and each entry carries only the pattern id. The per-entry
derivation is reconstructed on read (see derivation.py).

- English: CMUdict via adapter_cmudict (slice 1).
- German: ipa-dict/de via adapter_german (slice 2).

Usage:
    python3 build.py [--dict ../ipa/cmudict.dict]
                     [--german-dict data/de-ipa-dict.txt] [--db repo.db]
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapter_cmudict
import adapter_german
from english_ipa import is_vowel
from german_ipa import is_nucleus
from store import open_store
from syllabify import ANALYSIS_NAME as EN_ANALYSIS_NAME
from syllabify import ANALYSIS_VERSION as EN_ANALYSIS_VERSION
from syllabify import syllabify as syllabify_en
from syllabify_german import ANALYSIS_NAME as DE_ANALYSIS_NAME
from syllabify_german import ANALYSIS_VERSION as DE_ANALYSIS_VERSION
from syllabify_german import syllabify as syllabify_de

HERE = Path(__file__).resolve().parent
DEFAULT_DICT = HERE.parent / "ipa" / "cmudict.dict"
DEFAULT_GERMAN_DICT = HERE / "data" / "de-ipa-dict.txt"
DEFAULT_DB = HERE / "repo.db"

# Provenance for the German source, recorded at build time.
GERMAN_SOURCE_NOTES = (
    "ipa-dict, German data (data/de.txt), compiled from Wiktionary "
    "(German) via devio-at/german-ipa-dict; CC BY-SA 4.0. "
    "File commit 43c3570eb355 (2025-05-24), "
    "sha256 d36d11dbcc226468a22f0fb3a0794ee0ce142bf277e26e517a8bfd0de1ec2653. "
    "787,104 lines."
)


def segments_for(entry, nucleus_fn):
    """Segment level for one entry: one row per phoneme occurrence,
    with stress attached to nuclei (vowels and, for German, syllabic
    consonants). The stress digits are per nucleus, in order."""
    segments = []
    stress_iter = iter(entry["stress"])
    for pos, symbol in enumerate(entry["phonemes"]):
        nucleus = nucleus_fn(symbol)
        segments.append({
            "position": pos,
            "symbol": symbol,
            "is_vowel": nucleus,
            "stress": next(stress_iter) if nucleus else None,
        })
    return segments


def build_english(store, dict_path):
    """Ingest CMUdict. Returns (entries, skipped)."""
    source_id = store.add_source(
        name=adapter_cmudict.SOURCE_NAME,
        convention=adapter_cmudict.SOURCE_CONVENTION,
        adapter=adapter_cmudict.ADAPTER_NAME,
        adapter_version=adapter_cmudict.ADAPTER_VERSION,
        imported_at=datetime.now(timezone.utc).isoformat(),
        notes="CMU Pronouncing Dictionary, cmusphinx mirror; "
              "English (General American). Slice 1: English only.",
    )
    pattern_id = store.add_derivation_pattern(
        source_id, adapter_cmudict.derivation_pattern())
    entries = skipped = 0
    with open(dict_path, encoding="utf-8") as f:
        for line in f:
            parsed = adapter_cmudict.parse_line(line)
            if parsed is None:
                continue
            word, variant, tokens = parsed
            try:
                entry = adapter_cmudict.entry_for(word, variant, tokens)
            except ValueError:
                skipped += 1
                continue
            entry["source_id"] = source_id
            entry["derivation_pattern_id"] = pattern_id
            syllables = syllabify_en(entry["phonemes"], entry["stress"],
                                     is_vowel)
            for syl in syllables:
                syl["analysis_name"] = EN_ANALYSIS_NAME
                syl["analysis_version"] = EN_ANALYSIS_VERSION
            store.add_entry(entry, syllables,
                            segments_for(entry, is_vowel))
            entries += 1
    return entries, skipped


def build_german(store, dict_path):
    """Ingest ipa-dict German. Returns (entries, skipped)."""
    source_id = store.add_source(
        name=adapter_german.SOURCE_NAME,
        convention=adapter_german.SOURCE_CONVENTION,
        adapter=adapter_german.ADAPTER_NAME,
        adapter_version=adapter_german.ADAPTER_VERSION,
        imported_at=datetime.now(timezone.utc).isoformat(),
        notes=GERMAN_SOURCE_NOTES,
    )
    pattern_id = store.add_derivation_pattern(
        source_id, adapter_german.derivation_pattern())
    entries = skipped = 0
    seen = {}
    with open(dict_path, encoding="utf-8") as f:
        for line in f:
            try:
                parsed = adapter_german.parse_line(line)
            except ValueError:
                skipped += 1
                continue
            if parsed is None:
                continue
            word, ipas = parsed
            for raw_ipa in ipas:
                # Variant numbers are per word across the whole file,
                # not per line: the same word may appear on many lines.
                variant = seen.get(word, 0)
                try:
                    entry = adapter_german.entry_for(word, variant,
                                                     raw_ipa)
                except ValueError:
                    skipped += 1
                    continue
                seen[word] = variant + 1
                entry["source_id"] = source_id
                entry["derivation_pattern_id"] = pattern_id
                syllables = syllabify_de(entry["phonemes"],
                                         entry["stress"], is_nucleus)
                for syl in syllables:
                    syl["analysis_name"] = DE_ANALYSIS_NAME
                    syl["analysis_version"] = DE_ANALYSIS_VERSION
                store.add_entry(entry, syllables,
                                segments_for(entry, is_nucleus))
                entries += 1
    return entries, skipped


def build(dict_path, db_path, german_path=None):
    """(Re)build the database. Returns (counts, skipped_by_source)."""
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    store = open_store(db_path)
    en_entries, en_skipped = build_english(store, dict_path)
    de_entries, de_skipped = (0, 0)
    if german_path is not None:
        de_entries, de_skipped = build_german(store, german_path)
    store.commit()
    counts = store.counts()
    store.close()
    return counts, {"en": (en_entries, en_skipped),
                    "de": (de_entries, de_skipped)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the repository DB from CMUdict + ipa-dict/de.")
    parser.add_argument("--dict", default=str(DEFAULT_DICT))
    parser.add_argument("--german-dict", default=str(DEFAULT_GERMAN_DICT))
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--no-german", action="store_true",
                        help="build English only (slice 1)")
    args = parser.parse_args(argv)
    counts, by_source = build(
        args.dict, args.db,
        None if args.no_german else args.german_dict)
    print(f"built {args.db}:")
    print(f"  entries:     {counts['entries']}")
    print(f"  words:       {counts['words']}")
    print(f"  syllables:   {counts['syllables']}")
    print(f"  segments:    {counts['segments']}")
    print(f"  sources:     {counts['sources']}")
    for lang, (n, skipped) in by_source.items():
        print(f"  {lang}: {n} entries"
              + (f", {skipped} skipped" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
