"""Pronunciation by analogy + the word-final -uh rule.

Shipped Dec 11, 2026 on oz's call, per ANALOGY-EVAL.md. Two
mechanisms, in the order the eval ranked them:

1. **the -uh rule** (always on, English): an unknown word ending
   in consonant + "uh" gets rime /ʌ/, onset kept from the
   graphone guess. Zero measured cost on held-out lexicon words
   (none match), fixes wuh/cuh/pluh and 7 more of the 12 unknown
   -uh spellings. Elongated -uhh/-hh spellings (suhh/bruhh) are
   NOT covered — the eval did not measure that extension, so it
   stays a future rule-shape decision, noted here rather than
   smuggled in.

2. **confidence fallback to analogy** (behind a flag): when the
   graphone guess's mean per-segment confidence is below 0.5,
   replace it with a segmentation-analogy guess — the spelling
   cut into chunks copied from lexicon alignments, position-aware
   (prefix/suffix/medial/whole), maximizing sum(len(piece)^2).
   Measured: held-out rime 0.5667 -> 0.5774, invented-unknown
   rime 0.342 -> 0.395 (fallback alone); combined with the -uh
   rule, invented-unknown rime 0.487, word 0.447, coverage 1.0.
   The 0.5 threshold was selected on the held-out set (flat-topped
   curve 0.45-0.65), disclosed in the eval.

Analogy as a full swap and always-on hybrid were evaluated and
rejected (held-out word accuracy 0.53 -> 0.33 / 0.42). Family
coherence for variant spellings stays poor under every variant;
the next lever there is lexicon canonicalization/seeding of oz's
own spellings — flagged in the eval, not built.

This module is the production port of the eval_analogy.py
prototype, unchanged in mechanism. The index is built from
(word, units) lexicon pairs at load; it is data, not code, and
can be serialized (to_json/from_json) for consumers that cannot
rebuild it (rhymecrafter ships the serialized form).
"""

import math
import re
from collections import Counter, defaultdict

from english_ipa import is_vowel
from g2p import align_cost, segments_of, stress_of

# Analogy chunk limits: pieces longer than this are whole-word
# copies in disguise; the point is subword analogy.
MAX_PIECE_LETTERS = 8
MAX_PIECE_GRAPHONES = 5
# Piece-frequency term weight. Eval sensitivity: 0.0 beat 0.05/0.1
# on both sets; 0.5+ collapsed. Pure length^2 segmentation;
# frequency still chooses the best units for each piece.
FREQ_WEIGHT = 0.0

# Confidence-fallback threshold (mean per-segment confidence).
# Selected on held-out, flat-topped 0.45-0.65 — see eval.
FALLBACK_THRESHOLD = 0.5

UH_RULE = re.compile(r"[bcdfghjklmnpqrstvwxyz]uh$")


def rime_start(segments, stress):
    """Index where the rime starts, or None: last 1/2-stressed
    segment, else last segment carrying any stress digit.
    Mirrors train_g2p.rime."""
    idx = None
    for i, s in enumerate(stress):
        if s in ("1", "2"):
            idx = i
    if idx is None:
        for i, s in enumerate(stress):
            if s is not None:
                idx = i
    return idx


def uh_rule_predict(word, graphone):
    """The narrow patch: consonant-final -uh forces rime /ʌ/,
    onset kept from the graphone guess. Returns the graphone
    prediction unchanged when the rule does not match."""
    if graphone is None or not UH_RULE.search(word.lower()):
        return graphone
    gi = rime_start(graphone["segments"], graphone["stress"])
    if gi is None:
        return graphone
    out = dict(graphone)
    out["segments"] = graphone["segments"][:gi] + ["ʌ"]
    out["stress"] = graphone["stress"][:gi] + ["1"]
    if graphone.get("confidence"):
        out["confidence"] = graphone["confidence"][:gi] + [
            graphone["confidence"][gi]]
    out["mechanism"] = "uh-rule"
    return out


def mean_confidence(pred):
    """Mean per-segment confidence of a graphone prediction."""
    if not pred or not pred.get("confidence"):
        return 0.0
    return sum(pred["confidence"]) / len(pred["confidence"])


def normalize_stress(units):
    """Copied chunks carry their source stress; a chunk copied
    from an unstressed position can leave the whole guess with
    no stressed vowel. Promote the first vowel to primary in
    that case. Multiple primaries are left as copied — rime
    reads the last stressed vowel either way."""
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


class AnalogyIndex:
    """Substring -> phoneme-chunk index built from lexicon
    alignments, plus the segmentation-analogy predictor.

    Every (word, units) pair is aligned into graphones with
    g2p.align_cost. Every contiguous run of graphones becomes a
    candidate piece: its letters map to its phoneme units.
    Pieces are position-aware — prefix / suffix / medial /
    whole-word — because a chunk's reading depends on where it
    sits: word-final "uh" is /ʌ/ in duh/huh/suh/ruh, while
    medial "uh" mostly reads /u/+/h/. For each (letters,
    position) we keep the most frequent unit tuple (ties broken
    deterministically)."""

    def __init__(self, pairs=()):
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
            units, n = sorted(counter.items(),
                              key=lambda kv: (-kv[1], kv[0]))[0]
            self.best[key] = units
            self.best_count[key] = n

    def to_json(self):
        """Serialize the index: {piece: {cls: [units...]}} plus
        counts, for consumers that ship it as data."""
        pieces = {}
        for (letters, cls), units in self.best.items():
            pieces.setdefault(letters, {})[cls] = {
                "units": list(units),
                "count": self.best_count[(letters, cls)],
            }
        return {"format": "analogy-index", "version": 1,
                "pieces": pieces}

    @classmethod
    def from_json(cls, data):
        idx = cls()
        for letters, by_cls in data["pieces"].items():
            for pos_cls, entry in by_cls.items():
                idx.best[(letters, pos_cls)] = tuple(entry["units"])
                idx.best_count[(letters, pos_cls)] = entry["count"]
        return idx

    def _lookup(self, piece, cls):
        """Best units for a piece in a position class. Exact
        class first; the only fallback is medial evidence for a
        prefix/suffix piece. No cross-edge fallback and no
        substring-as-whole-word copy: position is the point."""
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
        sum(len(piece)^2). Letters with no piece at all are
        skipped with a penalty, so coverage stays 1.0 unless
        the word is empty. Returns {segments, stress, pieces,
        mechanism} or None."""
        word = word.lower()
        if not word:
            return None
        n = len(word)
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
                "pieces": [p for p, _ in dp[n][1]],
                "mechanism": "analogy"}
