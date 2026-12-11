"""Storage layer (slice 1).

The store is the one place that knows about SQLite. Everything else —
the adapter, the HAL, the decoder — talks to the ``Store`` interface
below, never to SQL. The canonical database technology is NOT decided
yet, so this layer is deliberately thin: when the technology decision
lands, a new Store implementation replaces SqliteStore and nothing
above it changes.

Schema — three levels, linked, entry primary:

- sources: provenance registry. One row per (source, adapter version).
  Every entry points at its source.
- derivation_patterns: the derivation rule set, once per (source,
  adapter version). The derivation trail is a pure function of
  (adapter, adapter version, verbatim form), so it is stored here
  once — never once per entry. Entries carry a derivation_pattern_id
  reference; the per-entry derivation is reconstructed on read by
  derivation.py, only where a full record is needed.
- entries: the pronunciation entry, the primary record. One row per
  (word, variant, language, source): all variants are kept as separate
  entries, never deduplicated. Carries both forms — verbatim source
  transcription and the normalized form — plus the derivation
  reference linking them. The normalized form is stored once, as
  phoneme_str (space-joined segment tokens): that shape preserves
  the adapter's tokenization, which the bare IPA string does not.
- syllables: the syllable level, a derived/revisable analysis attached
  to an entry. Versioned by analysis name + version, so it can be
  recomputed without touching the entry.
- segments: the segment level, one row per phoneme occurrence, for
  granular analysis.

Entries are plain dicts at the interface boundary. Lightweight reads
(entries_by_phonemes, lookup_word) carry the entry as stored, with
the phoneme list and the display IPA derived from phoneme_str:

    {
      "id": int, "word": str, "variant": int, "language": str,
      "source_id": int, "verbatim": str, "verbatim_convention": str,
      "normalized_ipa": str, "phonemes": [str, ...],
      "phoneme_str": str, "stress": str,
      "derivation_pattern_id": int,
      "syllables": [{...}, ...],      # attached by entry()
      "segments": [{...}, ...],       # attached by entry()
    }

The full record — entry() — additionally carries "derivation": the
per-entry derivation dict, reconstructed from the verbatim form and
the entry's pattern. The decode path never reconstructs derivations.
"""

import json
import sqlite3
from pathlib import Path

from derivation import reconstruct as reconstruct_derivation

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    convention TEXT NOT NULL,
    adapter TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    notes TEXT,
    UNIQUE(name, adapter_version)
);
CREATE TABLE IF NOT EXISTS derivation_patterns (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    adapter TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    source_convention TEXT NOT NULL,
    normalization TEXT NOT NULL,
    rules_json TEXT,
    UNIQUE(source_id, adapter_version)
);
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    word TEXT NOT NULL,
    variant INTEGER NOT NULL DEFAULT 0,
    language TEXT NOT NULL,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    verbatim TEXT NOT NULL,
    verbatim_convention TEXT NOT NULL,
    phoneme_str TEXT NOT NULL,
    stress TEXT NOT NULL,
    derivation_pattern_id INTEGER NOT NULL
        REFERENCES derivation_patterns(id),
    UNIQUE(word, variant, language, source_id)
);
CREATE TABLE IF NOT EXISTS syllables (
    id INTEGER PRIMARY KEY,
    entry_id INTEGER NOT NULL REFERENCES entries(id),
    position INTEGER NOT NULL,
    onset_json TEXT NOT NULL,
    nucleus TEXT NOT NULL,
    coda_json TEXT NOT NULL,
    stress TEXT NOT NULL,
    analysis_name TEXT NOT NULL,
    analysis_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    entry_id INTEGER NOT NULL REFERENCES entries(id),
    position INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    is_vowel INTEGER NOT NULL,
    stress TEXT
);
CREATE INDEX IF NOT EXISTS idx_entries_phoneme_str ON entries(phoneme_str);
CREATE INDEX IF NOT EXISTS idx_entries_word ON entries(word);
CREATE INDEX IF NOT EXISTS idx_syllables_entry ON syllables(entry_id);
CREATE INDEX IF NOT EXISTS idx_segments_entry ON segments(entry_id);
"""


class Store:
    """Interface. A Store holds pronunciation entries and answers exact
    lookups. It knows nothing about IPA, HAL modules, or decoding —
    it stores records and returns them."""

    def add_source(self, name, convention, adapter, adapter_version,
                   imported_at, notes=None):
        raise NotImplementedError

    def add_derivation_pattern(self, source_id, pattern):
        """Register one derivation pattern for a source: the rule set
        stored once per (source, adapter version). pattern: dict with
        adapter, adapter_version, source_convention, normalization,
        rules_json (or None when the rules are procedural code).
        Returns the pattern id. Idempotent — the same (source,
        adapter version) returns the existing id."""
        raise NotImplementedError

    def add_entry(self, entry, syllables, segments):
        """Store one entry with its syllable and segment levels.
        entry: dict with word, variant, language, source_id, verbatim,
        verbatim_convention, phonemes, stress, derivation_pattern_id.
        The normalized form is stored once, as the space-joined
        phoneme list; the display IPA and the phoneme list are
        derived from it on read. syllables/segments: lists of dicts
        as produced by syllabify.py / the adapter. Returns the entry
        id."""
        raise NotImplementedError

    def entries_by_phonemes(self, phonemes):
        """All entries whose normalized phoneme sequence equals the
        given tuple, exactly. Returns a list of entry dicts (without
        syllable/segment levels — use entry() for the full record)."""
        raise NotImplementedError

    def lookup_word(self, word, language=None):
        """All entries for a word, ordered by variant."""
        raise NotImplementedError

    def entry(self, entry_id):
        """One full entry dict, with syllables and segments attached."""
        raise NotImplementedError

    def all_words(self, language=None):
        """Sorted list of distinct words."""
        raise NotImplementedError

    def multi_pronunciation_words(self, language=None):
        """Words with more than one entry (variant)."""
        raise NotImplementedError

    def counts(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


class SqliteStore(Store):
    """SQLite implementation of Store."""

    def __init__(self, db_path):
        self.path = Path(db_path)
        self.con = sqlite3.connect(str(self.path))
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.con.commit()

    # -- writes ----------------------------------------------------------

    def add_source(self, name, convention, adapter, adapter_version,
                   imported_at, notes=None):
        cur = self.con.execute(
            """INSERT OR IGNORE INTO sources
               (name, convention, adapter, adapter_version, imported_at,
                notes) VALUES (?, ?, ?, ?, ?, ?)""",
            (name, convention, adapter, adapter_version, imported_at,
             notes))
        self.con.commit()
        row = self.con.execute(
            "SELECT id FROM sources WHERE name = ? AND adapter_version = ?",
            (name, adapter_version)).fetchone()
        return row["id"]

    def add_derivation_pattern(self, source_id, pattern):
        cur = self.con.execute(
            """INSERT OR IGNORE INTO derivation_patterns
               (source_id, adapter, adapter_version, source_convention,
                normalization, rules_json) VALUES (?, ?, ?, ?, ?, ?)""",
            (source_id, pattern["adapter"],
             pattern["adapter_version"], pattern["source_convention"],
             pattern["normalization"], pattern["rules_json"]))
        self.con.commit()
        row = self.con.execute(
            "SELECT id FROM derivation_patterns "
            "WHERE source_id = ? AND adapter_version = ?",
            (source_id, pattern["adapter_version"])).fetchone()
        return row["id"]

    def add_entry(self, entry, syllables, segments):
        phoneme_str = " ".join(entry["phonemes"])
        cur = self.con.execute(
            """INSERT OR REPLACE INTO entries
               (word, variant, language, source_id, verbatim,
                verbatim_convention, phoneme_str, stress,
                derivation_pattern_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (entry["word"], entry["variant"], entry["language"],
             entry["source_id"], entry["verbatim"],
             entry["verbatim_convention"], phoneme_str,
             entry["stress"], entry["derivation_pattern_id"]))
        entry_id = cur.lastrowid
        self.con.execute("DELETE FROM syllables WHERE entry_id = ?",
                         (entry_id,))
        self.con.execute("DELETE FROM segments WHERE entry_id = ?",
                         (entry_id,))
        for syl in syllables:
            self.con.execute(
                """INSERT INTO syllables
                   (entry_id, position, onset_json, nucleus, coda_json,
                    stress, analysis_name, analysis_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (entry_id, syl["position"],
                 json.dumps(syl["onset"], ensure_ascii=False),
                 syl["nucleus"],
                 json.dumps(syl["coda"], ensure_ascii=False),
                 syl["stress"], syl["analysis_name"],
                 syl["analysis_version"]))
        for seg in segments:
            self.con.execute(
                """INSERT INTO segments
                   (entry_id, position, symbol, is_vowel, stress)
                   VALUES (?, ?, ?, ?, ?)""",
                (entry_id, seg["position"], seg["symbol"],
                 1 if seg["is_vowel"] else 0, seg["stress"]))
        return entry_id

    def commit(self):
        self.con.commit()

    # -- reads -----------------------------------------------------------

    def _row_to_entry(self, row):
        # The normalized form is stored once, as the space-joined
        # token string; the phoneme list and the display IPA are
        # derived from it. The derivation is NOT reconstructed here —
        # the decode path must not pay for it; entry() attaches it
        # for full records.
        phonemes = row["phoneme_str"].split(" ")
        return {
            "id": row["id"],
            "word": row["word"],
            "variant": row["variant"],
            "language": row["language"],
            "source_id": row["source_id"],
            "verbatim": row["verbatim"],
            "verbatim_convention": row["verbatim_convention"],
            "normalized_ipa": "/" + "".join(phonemes) + "/",
            "phonemes": phonemes,
            "phoneme_str": row["phoneme_str"],
            "stress": row["stress"],
            "derivation_pattern_id": row["derivation_pattern_id"],
        }

    def entries_by_phonemes(self, phonemes):
        rows = self.con.execute(
            """SELECT * FROM entries WHERE phoneme_str = ?
               ORDER BY word, variant""",
            (" ".join(phonemes),))
        return [self._row_to_entry(r) for r in rows]

    def lookup_word(self, word, language=None):
        """All entries for a word, ordered by variant.

        Matches the word as written or its lowercase form: German
        words keep their case as written (essen vs Essen are
        different words), so the lookup must find "Haus" when asked
        for "Haus" and "haus" alike. English words are stored
        lowercase, so this changes nothing for them.
        """
        sql = "SELECT * FROM entries WHERE word = ? OR word = ?"
        params = [word, word.lower()]
        if language:
            sql += " AND language = ?"
            params.append(language)
        sql += " ORDER BY variant"
        return [self._row_to_entry(r)
                for r in self.con.execute(sql, params)]

    def entry(self, entry_id):
        row = self.con.execute("SELECT * FROM entries WHERE id = ?",
                               (entry_id,)).fetchone()
        if row is None:
            return None
        entry = self._row_to_entry(row)
        # Full record: reconstruct the per-entry derivation from the
        # verbatim form and the entry's pattern. Same dict the
        # adapters used to store.
        pattern = self.con.execute(
            "SELECT * FROM derivation_patterns WHERE id = ?",
            (entry["derivation_pattern_id"],)).fetchone()
        entry["derivation"] = reconstruct_derivation(pattern,
                                                     entry["verbatim"])
        entry["syllables"] = [{
            "position": r["position"],
            "onset": json.loads(r["onset_json"]),
            "nucleus": r["nucleus"],
            "coda": json.loads(r["coda_json"]),
            "stress": r["stress"],
            "analysis_name": r["analysis_name"],
            "analysis_version": r["analysis_version"],
        } for r in self.con.execute(
            "SELECT * FROM syllables WHERE entry_id = ? ORDER BY position",
            (entry_id,))]
        entry["segments"] = [{
            "position": r["position"],
            "symbol": r["symbol"],
            "is_vowel": bool(r["is_vowel"]),
            "stress": r["stress"],
        } for r in self.con.execute(
            "SELECT * FROM segments WHERE entry_id = ? ORDER BY position",
            (entry_id,))]
        return entry

    def all_words(self, language=None):
        sql = "SELECT DISTINCT word FROM entries"
        params = []
        if language:
            sql += " WHERE language = ?"
            params.append(language)
        sql += " ORDER BY word"
        return [r["word"] for r in self.con.execute(sql, params)]

    def multi_pronunciation_words(self, language=None):
        sql = """SELECT word FROM entries"""
        params = []
        if language:
            sql += " WHERE language = ?"
            params.append(language)
        sql += " GROUP BY word HAVING COUNT(*) > 1 ORDER BY word"
        return [r["word"] for r in self.con.execute(sql, params)]

    def counts(self):
        return {
            "entries": self.con.execute(
                "SELECT COUNT(*) FROM entries").fetchone()[0],
            "words": self.con.execute(
                "SELECT COUNT(DISTINCT word) FROM entries").fetchone()[0],
            "syllables": self.con.execute(
                "SELECT COUNT(*) FROM syllables").fetchone()[0],
            "segments": self.con.execute(
                "SELECT COUNT(*) FROM segments").fetchone()[0],
            "sources": self.con.execute(
                "SELECT COUNT(*) FROM sources").fetchone()[0],
        }

    def counts_by_language(self):
        """Per-language counts: {language: {entries, words,
        syllables, segments}}."""
        out = {}
        for (lang,) in self.con.execute(
                "SELECT DISTINCT language FROM entries"):
            out[lang] = {
                "entries": self.con.execute(
                    "SELECT COUNT(*) FROM entries WHERE language = ?",
                    (lang,)).fetchone()[0],
                "words": self.con.execute(
                    "SELECT COUNT(DISTINCT word) FROM entries "
                    "WHERE language = ?", (lang,)).fetchone()[0],
                "syllables": self.con.execute(
                    "SELECT COUNT(*) FROM syllables s JOIN entries e "
                    "ON e.id = s.entry_id WHERE e.language = ?",
                    (lang,)).fetchone()[0],
                "segments": self.con.execute(
                    "SELECT COUNT(*) FROM segments s JOIN entries e "
                    "ON e.id = s.entry_id WHERE e.language = ?",
                    (lang,)).fetchone()[0],
            }
        return out

    def close(self):
        self.con.close()


def open_store(db_path):
    """Open the store. For this slice the implementation is SQLite;
    the factory is the seam where a future implementation plugs in."""
    return SqliteStore(db_path)
