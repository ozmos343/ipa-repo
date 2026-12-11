"""German IPA token inventory (slice 2).

The inventory of IPA symbols this slice knows about. It is derived
empirically: it is exactly the set of normalized tokens the German
adapter (adapter_german.py) produces over the whole ipa-dict German
file — 171 tokens. It is deliberately an explicit module: the HAL's
exact-IPA module uses it to tokenize user input, and the syllabifier
uses it to find nuclei. A later language adds its own inventory; the
decoder never touches this module — it works on segment lists, not
symbols.

Token shapes (all produced by the adapter's normalization):

- short vowels: a ɛ e ə ɪ i ɔ o ʊ u ʏ y ø œ ɐ ɑ ʌ ɒ ʉ ɨ ɜ ɘ ɚ õ ã
- long vowels: V + ː (aː, eː, ...); nasalized vowels: V + ̃ (õ, ã,
  ...), including nasalized long vowels (ɑ̃ː, ...).
- diphthongs: aɪ aʊ ɔʏ and any vowel + ɪ/ʊ/ʏ or vowel + non-syllabic
  ɐ merged by the adapter (iɐ, ɛɐ, oːɐ, ...). Offglides normalize
  to their lax form (a + i̯ -> aɪ), so one diphthong is one token
  whichever way the source wrote it.
- consonants: the German inventory plus the foreign/loanword
  consonants that occur in the data (θ ð ɬ ...), all as single
  tokens. Affricates are NOT tokens: the adapter splits t͡s, t͡ʃ,
  p͡f, d͡ʒ into their two component segments, so German /ts/ and
  English /ts/ are the same segment sequence for identity matching.
- syllabic consonants (n̩ m̩ l̩ ŋ̩ ...): single tokens that count
  as nuclei for syllabification and stress.
"""

# Vowels (diphthongs and long/nasalized forms are single tokens).
VOWELS = frozenset({
    "a", "aɐ", "aɪ", "aɪɐ", "aɪɪ", "aʊ", "aː", "aːa", "aːɐ", "aːɪ",
    "aːʊ", "e", "eɐ", "eɪ", "eʊ", "eː", "eːɐ", "eːɪ", "eːʊ", "i",
    "iɐ", "iə", "iɪ", "iʊ", "iː", "iːɐ", "iːɑ", "iːɪ", "iːʊ", "o",
    "oa", "oɐ", "oɪ", "oʊ", "oː", "oːa", "oːɐ", "oːɪ", "oːʊ", "u",
    "uɐ", "uɪ", "uʊ", "uː", "uːɐ", "uːɪ", "uːʊ", "y", "yɐ", "yə",
    "yː", "yːɐ", "yːʊ", "ã", "ãː", "õ", "õː", "ø", "øɪ", "øː",
    "øːɐ", "øːɪ", "øːʊ", "œ", "œɐ", "œɪ", "œː", "œːɐ", "œ̃", "œ̃ː",
    "ɐ", "ɐː", "ɐ̃", "ɑ", "ɑː", "ɑːɐ", "ɑ̃", "ɑ̃ː", "ɒ", "ɒː", "ɔ",
    "ɔɐ", "ɔɪ", "ɔʊ", "ɔː", "ɔːɐ", "ɔ̃", "ɔ̃ː", "ɘ", "ə", "əʊ", "əː",
    "ɚ", "ɛ", "ɛɐ", "ɛɪ", "ɛː", "ɛːɐ", "ɛːɪ", "ɛːʊ", "ɛ̃", "ɛ̃ː",
    "ɜ", "ɨ", "ɪ", "ɪɐ", "ɪə", "ʉ", "ʊ", "ʊɐ", "ʊə", "ʊɪ", "ʌ",
    "ʏ", "ʏɐ",
})

CONSONANTS = frozenset({
    "b", "d", "f", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t",
    "v", "w", "x", "z", "ç", "ð", "ħ", "ŋ", "ǀ", "ɓ", "ɕ", "ɡ", "ɣ",
    "ɥ", "ɦ", "ɫ", "ɬ", "ɱ", "ɲ", "ɸ", "ɹ", "ɺ", "ɾ", "ʀ", "ʁ", "ʃ",
    "ʈ", "ʋ", "ʒ", "ʔ", "ʕ", "θ",
})

# Syllabic consonants: single tokens, and nuclei (see is_nucleus).
SYLLABIC_CONSONANTS = frozenset({
    "b̩", "l̩", "m̩", "n̩", "r̩", "s̩", "ŋ̍", "ŋ̩", "ɱ̍", "ʁ̩", "ʒ̩",
})

TOKENS = VOWELS | CONSONANTS | SYLLABIC_CONSONANTS

# Longest first, so the tokenizer tries aɪɐ before aɪ before a, etc.
TOKENS_BY_LENGTH = sorted(TOKENS, key=len, reverse=True)


def is_vowel(symbol):
    return symbol in VOWELS


def is_nucleus(symbol):
    """A syllable nucleus: a vowel token, or a syllabic consonant."""
    return symbol in VOWELS or symbol in SYLLABIC_CONSONANTS


# Short vowels: single-codepoint vowel tokens — no length mark, no
# offglide, no nasalization. A single intervocalic consonant after a
# short stressed vowel closes the syllable (Was-ser, Mut-ter); after
# a long vowel, a diphthong, or an unstressed vowel it opens the
# next one (Va-ter, le-sen, A-me-ri-ka).
SHORT_VOWELS = frozenset(
    {t for t in VOWELS if len(t) == 1} - {"õ", "ã"})
