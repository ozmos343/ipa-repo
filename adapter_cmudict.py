"""CMUdict adapter (write side, slice 1).

Reads cmudict.dict (ARPAbet) and produces pronunciation entries for the
store. The adapter is where messy source material meets the repository,
and it follows the design decisions:

- open door with provenance: every entry records source name, source
  convention, and adapter version.
- keep both forms: the verbatim source transcription (ARPAbet tokens as
  they appear in the dict) and the normalized IPA, side by side.
- nothing destroyed in normalization: the derivation links the two forms
  with a per-token mapping, so the normalized form can always be traced
  back to the verbatim one.
- keep all variants: every pronunciation of a word becomes its own
  entry; the adapter never deduplicates or picks a winner.

The ARPAbet -> IPA map is the v1 map, carried over as data (v1's code
itself was not reused). Two vowels are stress-dependent, which is where
the schwa distinction lives: AH1/AH2 -> ʌ, AH0 -> ə; ER1/ER2 -> ɝ,
ER0 -> ɚ. No vowel-length marks: AA is ɑ, not ɑː. Stress rides in the
stress column, not in the IPA string.
"""

import json
import re

from english_ipa import is_vowel

SOURCE_NAME = "cmudict"
SOURCE_CONVENTION = "ARPAbet"
ADAPTER_NAME = "cmudict"
ADAPTER_VERSION = "1.0"
LANGUAGE = "en"

# ARPAbet symbol -> (IPA symbol, is_vowel). AH and ER map to None here;
# they are resolved per stress digit in arpabet_to_ipa.
_ARPABET = {
    # vowels
    "AA": ("ɑ", True), "AE": ("æ", True), "AH": (None, True),
    "AO": ("ɔ", True), "AW": ("aʊ", True), "AY": ("aɪ", True),
    "EH": ("ɛ", True), "ER": (None, True), "EY": ("eɪ", True),
    "IH": ("ɪ", True), "IY": ("i", True), "OW": ("oʊ", True),
    "OY": ("ɔɪ", True), "UH": ("ʊ", True), "UW": ("u", True),
    # consonants
    "B": ("b", False), "CH": ("tʃ", False), "D": ("d", False),
    "DH": ("ð", False), "F": ("f", False), "G": ("ɡ", False),
    "HH": ("h", False), "JH": ("dʒ", False), "K": ("k", False),
    "L": ("l", False), "M": ("m", False), "N": ("n", False),
    "NG": ("ŋ", False), "P": ("p", False), "R": ("ɹ", False),
    "S": ("s", False), "SH": ("ʃ", False), "T": ("t", False),
    "TH": ("θ", False), "V": ("v", False), "W": ("w", False),
    "Y": ("j", False), "Z": ("z", False), "ZH": ("ʒ", False),
}

_ARPA_RE = re.compile(r"^([A-Z]+)([012])?$")
_HEAD_RE = re.compile(r"^(.+?)(?:\((\d+)\))?$")


def parse_line(line):
    """Parse one cmudict.dict line -> (word, variant, arpabet tokens).

    Lines look like:  WORD  K AO1 R S
    Alternate pronunciations:  WORD(2)  ...
    Comment lines start with ';;;'. Some entries carry a trailing
    '# ...' comment after the phonemes. Returns None for blank/comment
    lines.
    """
    line = line.strip()
    if not line or line.startswith(";;;"):
        return None
    parts = line.split()
    head, tokens = parts[0], parts[1:]
    if "#" in tokens:
        tokens = tokens[:tokens.index("#")]
    m = _HEAD_RE.match(head)
    word = m.group(1).lower()
    variant = int(m.group(2)) - 1 if m.group(2) else 0
    return word, variant, tokens


def arpabet_to_ipa(tokens, table=None):
    """Convert ARPAbet tokens to (phonemes, stress_digits).

    phonemes: list of IPA symbols, one per ARPAbet token (diphthongs are
    a single token, e.g. "aʊ"). stress_digits: one digit per vowel, in
    order. Raises ValueError on an unparsable or unknown token.
    table: the ARPAbet -> IPA map to apply; defaults to _ARPABET. The
    store passes the map back out of the derivation-patterns table so
    a derivation is reconstructed from the recorded rules, not from
    whatever the module-level map happens to be today.
    """
    table = _ARPABET if table is None else table
    phonemes = []
    stress = []
    for tok in tokens:
        m = _ARPA_RE.match(tok)
        if not m:
            raise ValueError(f"unparsable ARPAbet token: {tok!r}")
        base, digit = m.group(1), m.group(2)
        if base not in table:
            raise ValueError(f"unknown ARPAbet symbol: {base!r}")
        ipa, vowel = table[base]
        if base == "AH":
            ipa = "ʌ" if digit in ("1", "2") else "ə"
        elif base == "ER":
            ipa = "ɝ" if digit in ("1", "2") else "ɚ"
        phonemes.append(ipa)
        if vowel:
            stress.append(digit or "0")
    return phonemes, "".join(stress)


def derivation_pattern():
    """The derivation pattern for this adapter: the rule set stored
    once per (source, adapter version) in the derivation-patterns
    table, instead of once per entry. The ARPAbet -> IPA map is data,
    so it rides along as JSON; a per-entry derivation is reconstructed
    by applying it to the entry's verbatim tokens (see derivation.py).
    """
    return {
        "adapter": ADAPTER_NAME,
        "adapter_version": ADAPTER_VERSION,
        "source_convention": SOURCE_CONVENTION,
        "normalization": "arpabet_to_ipa",
        "rules_json": json.dumps(_ARPABET, ensure_ascii=False),
    }


def derivation_for(tokens, phonemes):
    """The derivation trail: how the normalized form came from the
    verbatim one. One step per source token, so the mapping is fully
    traceable and reversible by inspection. This is the loss record
    the HAL definition requires: nothing is thrown away silently.

    Built on read by derivation.py, not stored per entry — the map
    above plus the verbatim tokens determine it exactly."""
    steps = []
    for tok, ipa in zip(tokens, phonemes):
        m = _ARPA_RE.match(tok)
        base, digit = m.group(1), m.group(2)
        steps.append({
            "arpabet": base,
            "stress": digit or None,
            "ipa": ipa,
        })
    return {
        "adapter": ADAPTER_NAME,
        "adapter_version": ADAPTER_VERSION,
        "source_convention": SOURCE_CONVENTION,
        "normalization": "arpabet_to_ipa",
        "steps": steps,
    }


def entry_for(word, variant, tokens):
    """Build a store-ready entry dict from one parsed dict line.

    Raises ValueError if the tokens don't convert. The entry carries
    both forms (verbatim ARPAbet, normalized IPA) plus provenance;
    the derivation is NOT in the entry — it is reconstructed on read
    from the verbatim form and this adapter's derivation pattern (see
    derivation.py). Syllables and segments are derived by the caller
    (build.py) and attached before storage.
    """
    phonemes, stress = arpabet_to_ipa(tokens)
    return {
        "word": word,
        "variant": variant,
        "language": LANGUAGE,
        "verbatim": " ".join(tokens),
        "verbatim_convention": SOURCE_CONVENTION,
        "normalized_ipa": "/" + "".join(phonemes) + "/",
        "phonemes": phonemes,
        "stress": stress,
    }


def iter_entries(dict_path):
    """Yield (entry_dict, line_no) for every convertible line in the
    dict. Lines that fail conversion are counted by the caller via
    the skipped list returned alongside: use iter_entries_counted.
    """
    with open(dict_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parsed = parse_line(line)
            if parsed is None:
                continue
            word, variant, tokens = parsed
            yield entry_for(word, variant, tokens), line_no
