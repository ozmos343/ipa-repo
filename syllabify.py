"""Syllabification (derived analysis, slice 1).

Syllables are the fallback unit: a derived, revisable analysis attached
to a pronunciation entry, not the entry's identity. This module is one
analysis, versioned, and it can be replaced without touching the entry
— the entry's verbatim and normalized forms are untouched by it.

The analysis itself is a simple English heuristic (v1.0), documented
honestly as a heuristic:

- every vowel is a syllable nucleus;
- consonants before the first vowel are the first syllable's onset;
- consonants after the last vowel are the last syllable's coda;
- between two vowels: one consonant goes to the following onset,
  two consonants split (first to the previous coda, second to the
  next onset), three or more: first to the previous coda, the rest
  to the next onset.

Stress rides per vowel from the entry's stress digits. Words with no
vowel get a single onset-only syllable with an empty nucleus.
"""

ANALYSIS_NAME = "english-heuristic"
ANALYSIS_VERSION = "1.0"


def syllabify(phonemes, stress, is_vowel):
    """Split a phoneme list into syllables.

    phonemes: list of IPA symbols. stress: per-vowel stress digits, in
    vowel order. is_vowel: predicate over symbols.
    Returns a list of dicts: {position, onset, nucleus, coda, stress}.
    onset/coda are lists of symbols; nucleus is one symbol (or "");
    stress is the digit for that syllable's vowel (or "").
    """
    vowel_idx = [i for i, p in enumerate(phonemes) if is_vowel(p)]
    if not vowel_idx:
        return [{
            "position": 0,
            "onset": list(phonemes),
            "nucleus": "",
            "coda": [],
            "stress": "",
        }]

    syllables = []
    # Boundaries: each syllable spans from its onset start to its coda end.
    # Start with the onset of the first syllable (everything before the
    # first vowel), then walk vowel to vowel.
    prev_end = 0  # index where the current syllable's onset starts
    for k, vi in enumerate(vowel_idx):
        nucleus = phonemes[vi]
        digit = stress[k] if k < len(stress) else "0"
        if k == len(vowel_idx) - 1:
            # last vowel: coda is everything after it
            coda = phonemes[vi + 1:]
            onset = phonemes[prev_end:vi]
        else:
            nxt = vowel_idx[k + 1]
            between = phonemes[vi + 1:nxt]
            if len(between) == 0:
                coda, onset_next = [], []
            elif len(between) == 1:
                coda, onset_next = [], between
            elif len(between) == 2:
                coda, onset_next = between[:1], between[1:]
            else:
                coda, onset_next = between[:1], between[1:]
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
