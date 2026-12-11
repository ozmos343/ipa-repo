"""Syllabification for German (derived analysis, slice 2).

Same role as syllabify.py for English: syllables are the fallback
unit, a derived, revisable analysis attached to the entry. This is
one analysis, versioned german-heuristic 1.0, and it can be replaced
without touching the entry — the entry's verbatim and normalized
forms are untouched by it.

The analysis itself is a maximal-onset heuristic, documented honestly
as a heuristic:

- every nucleus (vowel, diphthong, or syllabic consonant) is a
  syllable nucleus;
- consonants before the first nucleus are the first syllable's onset;
- consonants after the last nucleus are the last syllable's coda;
- between two nuclei, the longest suffix of the consonant cluster
  that is a legal German onset becomes the next syllable's onset;
  the rest is the previous syllable's coda. One exception: a single
  consonant after a short stressed vowel closes the syllable instead
  (Was-ser, Mut-ter) — the German syllable cut. After a long vowel,
  a diphthong, or an unstressed vowel the single consonant opens the
  next syllable (Va-ter, le-sen).

Legal onsets: any single consonant except ŋ (which cannot begin a
syllable — intervocalic ŋ is always a coda, as in sin-gen); the
pairs pl bl kl gl fl ʃl, pʁ bʁ tʁ dʁ kʁ ɡʁ fʁ vʁ ʃʁ, kv ʃv, tʃ dʒ,
ʃp ʃt ʃk ʃm ʃn sn sm sl; and the triples ʃtʁ ʃpʁ ʃpl ʃkʁ.

Two pairs are deliberately NOT legal onsets, even though they occur
word-initially: ts and pf. Intervocalically they split — Kat-ze,
Ap-fel — while word-initially the first-onset rule puts them in the
onset anyway (Zahn, Pfau), so no special case is needed there.

Glide onsets: a non-syllabic [i̯] becomes the glide /j/, and it forms
an onset cluster with the preceding consonant(s) — Na-ti-on is
na.tsjoːn, Me-di-en is meː.djən, Ver-si-on is vɛʁ.zjoːn. The (C, j)
pairs below, and the (t, s, j) triple, are exactly the ones attested
from glide-i̯ in the data (~22,000 occurrences). Known limitation:
a lexical /j/ after a consonant (~2,000 occurrences, mostly names
like An-ja) reads the same way, so Anja comes out a.nja instead of
an.ja. The glide reading wins 10-to-1; a later analysis version can
tell the two apart from the derivation trail.

Stress rides per nucleus from the entry's stress digits. Words with
no nucleus get a single onset-only syllable with an empty nucleus.
"""

ANALYSIS_NAME = "german-heuristic"
ANALYSIS_VERSION = "1.0"

from german_ipa import SHORT_VOWELS

# Legal German onsets, as tuples of segment symbols. Single
# consonants are legal except ŋ; the pairs and triples are the
# onset clusters German actually uses.
_SINGLE_ONSETS = frozenset({
    "b", "d", "f", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t",
    "v", "w", "x", "z", "ç", "ð", "ħ", "ǀ", "ɓ", "ɕ", "ɡ", "ɣ", "ɥ",
    "ɦ", "ɫ", "ɬ", "ɱ", "ɲ", "ɸ", "ɹ", "ɺ", "ɾ", "ʀ", "ʁ", "ʃ", "ʈ",
    "ʋ", "ʒ", "ʔ", "ʕ", "θ",
})
_PAIR_ONSETS = frozenset({
    ("p", "l"), ("b", "l"), ("k", "l"), ("ɡ", "l"), ("f", "l"),
    ("ʃ", "l"), ("p", "ʁ"), ("b", "ʁ"), ("t", "ʁ"), ("d", "ʁ"),
    ("k", "ʁ"), ("ɡ", "ʁ"), ("f", "ʁ"), ("v", "ʁ"), ("ʃ", "ʁ"),
    ("k", "v"), ("ʃ", "v"), ("t", "ʃ"), ("d", "ʒ"), ("ʃ", "p"),
    ("ʃ", "t"), ("ʃ", "k"), ("ʃ", "m"), ("ʃ", "n"), ("s", "n"),
    ("s", "m"), ("s", "l"),
    # glide onsets: consonant + /j/ from non-syllabic [i̯]
    ("s", "j"), ("n", "j"), ("l", "j"), ("d", "j"), ("z", "j"),
    ("ʁ", "j"), ("p", "j"), ("b", "j"), ("v", "j"), ("t", "j"),
    ("m", "j"), ("f", "j"), ("ç", "j"), ("k", "j"), ("h", "j"),
})
_TRIPLE_ONSETS = frozenset({
    ("ʃ", "t", "ʁ"), ("ʃ", "p", "ʁ"), ("ʃ", "p", "l"), ("ʃ", "k", "ʁ"),
    ("t", "s", "j"),  # -tion onset: na.tsjoːn
})

LEGAL_ONSETS = (
    {tuple([c]) for c in _SINGLE_ONSETS} | _PAIR_ONSETS | _TRIPLE_ONSETS
)


def _onset_split(cluster):
    """Split an intervocalic consonant cluster into (coda, onset).

    The longest suffix that is a legal German onset becomes the next
    syllable's onset; the rest is the previous syllable's coda. If no
    suffix is legal (only possible when the cluster ends in ŋ), the
    first consonant goes to the coda and the rest to the onset.
    """
    for k in (3, 2, 1):
        if len(cluster) >= k and tuple(cluster[-k:]) in LEGAL_ONSETS:
            return cluster[:-k], cluster[-k:]
    return cluster[:1], cluster[1:]


def syllabify(phonemes, stress, is_nucleus):
    """Split a phoneme list into syllables.

    phonemes: list of IPA symbols. stress: per-nucleus stress digits,
    in nucleus order. is_nucleus: predicate over symbols (vowels and
    syllabic consonants).
    Returns a list of dicts: {position, onset, nucleus, coda, stress}.
    onset/coda are lists of symbols; nucleus is one symbol (or "");
    stress is the digit for that syllable's nucleus (or "").
    """
    nucleus_idx = [i for i, p in enumerate(phonemes) if is_nucleus(p)]
    if not nucleus_idx:
        return [{
            "position": 0,
            "onset": list(phonemes),
            "nucleus": "",
            "coda": [],
            "stress": "",
        }]

    syllables = []
    prev_end = 0  # index where the current syllable's onset starts
    for k, vi in enumerate(nucleus_idx):
        nucleus = phonemes[vi]
        digit = stress[k] if k < len(stress) else "0"
        if k == len(nucleus_idx) - 1:
            # last nucleus: coda is everything after it
            coda = phonemes[vi + 1:]
            onset = phonemes[prev_end:vi]
        else:
            nxt = nucleus_idx[k + 1]
            between = phonemes[vi + 1:nxt]
            if (len(between) == 1 and nucleus in SHORT_VOWELS
                    and digit in ("1", "2")):
                # syllable cut: a single consonant after a short
                # stressed vowel closes the syllable (Was-ser)
                coda, onset_next = between, []
            else:
                coda, onset_next = _onset_split(between)
            onset = phonemes[prev_end:vi]
            prev_end = nxt - len(onset_next)
        syllables.append({
            "position": k,
            "onset": onset,
            "nucleus": nucleus,
            "coda": coda,
            "stress": digit,
        })
    return syllables
