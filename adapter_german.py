"""German adapter (write side, slice 2).

Reads data/de-ipa-dict.txt (ipa-dict, German — Wiktionary-derived,
CC BY-SA) and produces pronunciation entries for the store, following
the same contract as the CMUdict adapter:

- open door with provenance: every entry records source name,
  convention, and adapter version.
- keep both forms: the verbatim source transcription (the IPA string
  as written in the file, stress marks, tie bars and diacritics
  intact) and the normalized segment list, side by side.
- nothing destroyed in normalization: the derivation links the two
  forms step by step.
- keep all variants: every pronunciation of a word becomes its own
  entry; the adapter never deduplicates or picks a winner.
- German words keep their case as written (case carries meaning:
  essen "to eat" vs Essen "food, city"), unlike the CMUdict adapter
  which lowercases English.

Normalization (Wiktionary German IPA -> segments), all recorded in
the derivation:

- stress marks ˈ/ˌ leave the segment stream and become per-nucleus
  stress digits (1/2/0), exactly as slice 1 does for English.
- tie-bar affricates (t͡s, t͡ʃ, p͡f, d͡ʒ, ...) split into their two
  component segments, so a German /ts/ and an English /ts/ are the
  same segment sequence for identity matching.
- diphthong offglides merge: a vowel followed by ɪ/ʊ/ʏ (optionally
  marked non-syllabic) becomes one diphthong token (aɪ, aʊ, ɔʏ, ...),
  and a vowel followed by non-syllabic ɐ̯ merges into one token
  (iɐ, ɛɐ, ...). A bare ɐ with no diacritic stays its own nucleus.
- length ː stays on the vowel (a vs aː are different segments);
  nasalization ̃ stays on the vowel (õ, ã, ... are their own tokens).
- syllable dots are dropped (syllabification is our derived analysis).
- syllabic consonants (n̩, m̩, l̩, ...) are kept as single tokens
  and count as nuclei.
- anything the scanner cannot place (narrow-transcription diacritics,
  stray marks, half-length ˑ, aspiration ʰ, ...) skips the line,
  counted by the caller — never guessed.
"""

import re
from collections import Counter

SOURCE_NAME = "ipa-dict/de"
SOURCE_CONVENTION = "IPA (Wiktionary German)"
ADAPTER_NAME = "german-ipa-dict"
ADAPTER_VERSION = "1.0"
LANGUAGE = "de"

# Base vowel and consonant letters the scanner recognizes. These are
# the plain IPA letters that occur in the file; the scanner builds
# tokens from them plus the combining marks handled in scan_ipa.
# (The HAL inventory in german_ipa.py is derived empirically from
# what this scanner actually produces over the whole file.)
_VOWELS = frozenset({
    "a", "ɛ", "e", "ə", "ɪ", "i", "ɔ", "o", "ʊ", "u", "ʏ", "y",
    "ø", "œ", "ɐ", "ɑ", "ʌ", "ɒ", "ʉ", "ɨ", "ɜ", "ɘ", "ɚ",
    "õ", "ã",  # precomposed nasal vowels, as written in the source
})
_CONSONANTS = frozenset({
    "b", "d", "f", "ɡ", "h", "j", "k", "l", "m", "n", "ŋ", "p",
    "ʁ", "s", "ʃ", "t", "v", "x", "ç", "z", "ʒ", "ʔ", "r", "w", "θ",
    "ð", "ɬ", "ɫ", "ɾ", "ɲ", "ʕ", "ʈ", "ɣ", "ɸ", "ħ", "ʂ", "ʀ",
    "ɥ", "ɕ", "ɺ", "ʋ", "ʙ", "ɦ", "ɓ", "ɯ", "ǀ", "ɱ", "ɹ",
})

_LENGTH = "ː"       # U+02D0
_TIE = "͡"          # U+0361 combining double inverted breve
_NONSYLL = "̯"      # U+032F combining inverted breve below
_SYLL_BELOW = "̩"   # U+0329 combining vertical line below
_SYLL_ABOVE = "̍"   # U+030D combining vertical line above
_NASAL = "̃"        # U+0303 combining tilde
_STRESS1 = "ˈ"      # U+02C8
_STRESS2 = "ˌ"      # U+02CC

_OFFGLIDES = frozenset({"ɪ", "ʊ", "ʏ"})

# A vowel marked non-syllabic on its own (not as a diphthong offglide)
# is a glide: the consonantal counterpart of the vowel. Only the ones
# with a standard glide are converted; anything else skips the line
# rather than guessing.
_GLIDES = {"i": "j", "ɪ": "j", "u": "w", "ʊ": "w", "y": "ɥ", "ʏ": "ɥ",
           "o": "w"}

# When a non-syllabic vowel merges into the preceding vowel as a
# diphthong offglide, tense offglides normalize to their lax
# counterparts, so the same diphthong is one token whichever way the
# source wrote it (a + i̯ -> aɪ, not a second token ai).
_OFFGLIDE_LAX = {"i": "ɪ", "u": "ʊ", "y": "ʏ"}


def _is_vowel_token(tok):
    """True if a normalized token is a vowel token (a nucleus). All
    vowel tokens start with a vowel base letter; consonant and glide
    tokens do not. Used to decide whether a non-syllabic vowel merges
    into the preceding token as a diphthong offglide."""
    return bool(tok) and tok[0] in _VOWELS


def scan_ipa(s):
    """Scan one raw IPA string (slashes already stripped) into
    (phonemes, stress, steps).

    phonemes: list of normalized segment tokens. stress: one digit per
    nucleus, in order (1 primary, 2 secondary, 0 unstressed).
    steps: the derivation trail — one dict per raw span consumed,
    {raw, normalized, note}, so the normalized form is traceable back
    to the verbatim one. Raises ValueError on anything unplaceable.
    """
    phonemes = []
    stress = []
    steps = []
    cur_stress = "0"
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            steps.append({"raw": ch, "normalized": [],
                          "note": "separator ignored"})
            i += 1
            continue
        if ch == _STRESS1:
            cur_stress = "1"
            steps.append({"raw": ch, "normalized": [],
                          "note": "primary stress -> digit 1 on next "
                                  "nucleus"})
            i += 1
            continue
        if ch == _STRESS2:
            cur_stress = "2"
            steps.append({"raw": ch, "normalized": [],
                          "note": "secondary stress -> digit 2 on next "
                                  "nucleus"})
            i += 1
            continue
        if ch == ".":
            steps.append({"raw": ch, "normalized": [],
                          "note": "syllable dot dropped; syllabification "
                                  "is derived"})
            i += 1
            continue
        if ch in _VOWELS:
            tok = ch
            j = i + 1
            note = ""
            if j < n and s[j] == _LENGTH:
                tok += _LENGTH
                j += 1
            if j < n and s[j] == _NASAL:
                tok += _NASAL
                j += 1
                note = "nasalized vowel kept as one token"
            if j < n and s[j] == _LENGTH:
                # length after nasalization (e.g. ɑ̃ː)
                tok += _LENGTH
                j += 1
            if j < n and s[j] in _OFFGLIDES:
                off = s[j]
                k = j + 1
                if k < n and s[k] == _NONSYLL:
                    k += 1
                tok += off
                j = k
                note = "diphthong offglide merged into one token"
            elif (j < n and s[j] == "ɐ" and j + 1 < n
                    and s[j + 1] == _NONSYLL):
                tok += "ɐ"
                j += 2
                note = "non-syllabic ɐ merged into diphthong token"
            elif j < n and s[j] == _NONSYLL:
                # A vowel marked non-syllabic on its own: either it is
                # the offglide of the preceding vowel (merge into the
                # previous token as one diphthong, e.g. oː + a̯ -> oːa)
                # or it stands as a glide consonant (i̯ -> j in -tion).
                if phonemes and _is_vowel_token(phonemes[-1]):
                    off = _OFFGLIDE_LAX.get(tok, tok)
                    merged = phonemes[-1] + off
                    phonemes[-1] = merged
                    steps.append({"raw": s[i:j + 1], "normalized": [merged],
                                  "note": "non-syllabic vowel merged as "
                                          "diphthong offglide onto the "
                                          "preceding vowel"
                                          + (" (tense offglide normalized "
                                             "to lax)" if off != tok
                                             else "")})
                    i = j + 1
                    continue
                if tok in _GLIDES:
                    glide = _GLIDES[tok]
                    phonemes.append(glide)
                    steps.append({"raw": s[i:j + 1], "normalized": [glide],
                                  "note": f"non-syllabic {tok} -> glide "
                                          f"{glide}"})
                    i = j + 1
                    continue
                raise ValueError(
                    f"non-syllabic vowel {tok!r} with no glide "
                    f"counterpart at {i} in {s!r}")
            phonemes.append(tok)
            stress.append(cur_stress)
            cur_stress = "0"
            steps.append({"raw": s[i:j], "normalized": [tok],
                          "note": note})
            i = j
            continue
        if ch in _CONSONANTS:
            tok = ch
            j = i + 1
            if j < n and s[j] == _TIE:
                if j + 1 < n and s[j + 1] in _CONSONANTS:
                    nxt = s[j + 1]
                    phonemes.append(tok)
                    steps.append({
                        "raw": s[i:j + 1], "normalized": [tok],
                        "note": f"tie-bar affricate {tok}͡{nxt} split "
                                f"into two segments; {nxt} scanned next",
                    })
                    i = j + 1
                    continue
                raise ValueError(
                    f"tie bar without following consonant at {i}: {s!r}")
            if j < n and s[j] in (_SYLL_BELOW, _SYLL_ABOVE):
                tok = ch + s[j]
                j += 1
                phonemes.append(tok)
                stress.append(cur_stress)
                cur_stress = "0"
                steps.append({"raw": s[i:j], "normalized": [tok],
                              "note": "syllabic consonant kept as one "
                                      "token and nucleus"})
                i = j
                continue
            if j < n and s[j] == _NASAL:
                tok = ch + _NASAL
                j += 1
                phonemes.append(tok)
                steps.append({"raw": s[i:j], "normalized": [tok],
                              "note": "nasalized consonant kept as one "
                                      "token"})
                i = j
                continue
            phonemes.append(tok)
            steps.append({"raw": ch, "normalized": [tok], "note": ""})
            i = j
            continue
        raise ValueError(
            f"unhandled character U+{ord(ch):04X} {ch!r} at {i} in {s!r}")
    return phonemes, "".join(stress), steps


def derivation_pattern():
    """The derivation pattern for this adapter: the rule set stored
    once per (source, adapter version) in the derivation-patterns
    table, instead of once per entry. The scanner rules are procedural
    code (scan_ipa), not data, so there is no rules_json to store;
    a per-entry derivation is reconstructed by re-running scan_ipa
    on the entry's verbatim form (see derivation.py)."""
    return {
        "adapter": ADAPTER_NAME,
        "adapter_version": ADAPTER_VERSION,
        "source_convention": SOURCE_CONVENTION,
        "normalization": "wiktionary_ipa_to_segments",
        "rules_json": None,
    }


def derivation_for(raw_ipa, steps):
    """The derivation trail: how the normalized form came from the
    verbatim one. One step per raw span consumed, so the mapping is
    fully traceable and reversible by inspection.

    Built on read by derivation.py, not stored per entry — scan_ipa
    on the verbatim form determines it exactly."""
    return {
        "adapter": ADAPTER_NAME,
        "adapter_version": ADAPTER_VERSION,
        "source_convention": SOURCE_CONVENTION,
        "normalization": "wiktionary_ipa_to_segments",
        "verbatim": raw_ipa,
        "steps": steps,
    }


def parse_line(line):
    """Parse one de-ipa-dict.txt line -> (word, [raw ipa strings]).

    Lines look like:  WORD<TAB>/ˈhaʊ̯s/, /ˈhaʊ̯s/  (one or more
    pronunciations, comma-separated, each in slashes). Returns None
    for blank lines. Raises ValueError on malformed lines.
    """
    line = line.strip()
    if not line:
        return None
    if "\t" not in line:
        raise ValueError(f"no tab separator: {line[:120]!r}")
    word, field = line.split("\t", 1)
    word = word.strip()
    if not word:
        raise ValueError(f"empty word: {line[:120]!r}")
    # Split on commas that start a new /.../ pronunciation. A comma
    # inside one transcription (e.g. a proverb's IPA, which contains
    # ", " between phrases) must not split it.
    parts = [p.strip() for p in re.split(r",\s*(?=/)", field)]
    ipas = []
    for p in parts:
        if not (p.startswith("/") and p.endswith("/") and len(p) >= 2):
            raise ValueError(f"malformed IPA field: {p!r} in {line[:120]!r}")
        ipas.append(p[1:-1])
    if not ipas:
        raise ValueError(f"no pronunciations: {line[:120]!r}")
    return word, ipas


def entry_for(word, variant, raw_ipa):
    """Build a store-ready entry dict from one pronunciation.

    Raises ValueError if the IPA does not scan. The entry carries
    both forms (verbatim IPA as written, normalized segments) plus
    provenance; the derivation is NOT in the entry — it is
    reconstructed on read from the verbatim form and this adapter's
    derivation pattern (see derivation.py). Syllables and segments
    are derived by the caller (build.py) and attached before storage.
    """
    phonemes, stress, steps = scan_ipa(raw_ipa)
    if not phonemes:
        raise ValueError(f"empty pronunciation for {word!r}")
    return {
        "word": word,
        "variant": variant,
        "language": LANGUAGE,
        "verbatim": raw_ipa,
        "verbatim_convention": SOURCE_CONVENTION,
        "normalized_ipa": "/" + "".join(phonemes) + "/",
        "phonemes": phonemes,
        "stress": stress,
    }


def iter_entries(dict_path):
    """Yield (entry_dict, line_no) for every convertible pronunciation
    in the file. Variant numbers are assigned per word in file order.
    Lines that fail conversion raise ValueError from entry_for — the
    caller counts them as skipped, as slice 1 does for CMUdict.
    """
    seen = Counter()
    with open(dict_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parsed = parse_line(line)
            if parsed is None:
                continue
            word, ipas = parsed
            for raw_ipa in ipas:
                variant = seen[word]
                seen[word] += 1
                yield entry_for(word, variant, raw_ipa), line_no
