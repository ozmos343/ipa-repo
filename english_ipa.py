"""English IPA token inventory (slice 1).

The inventory of IPA symbols this slice knows about. It is deliberately a
small, explicit module: the adapter uses it to validate its conversion
output, and the HAL's exact-IPA module uses it to tokenize user input.
A later language adds its own inventory; the decoder never touches this
module — it works on segment lists, not symbols.
"""

# Vowels (diphthongs are single tokens). Stress-dependent forms included:
# ʌ/ə are the stressed/unstressed forms of AH, ɝ/ɚ of ER.
VOWELS = frozenset({
    "ɑ", "æ", "ʌ", "ə", "ɔ", "aʊ", "aɪ", "ɛ",
    "ɝ", "ɚ", "eɪ", "ɪ", "i", "oʊ", "ɔɪ", "ʊ", "u",
})

CONSONANTS = frozenset({
    "b", "tʃ", "d", "ð", "f", "ɡ", "h", "dʒ", "k", "l", "m", "n",
    "ŋ", "p", "ɹ", "s", "ʃ", "t", "θ", "v", "w", "j", "z", "ʒ",
})

TOKENS = VOWELS | CONSONANTS

# Longest first, so the tokenizer tries tʃ before t, aʊ before a, etc.
TOKENS_BY_LENGTH = sorted(TOKENS, key=len, reverse=True)


def is_vowel(symbol):
    return symbol in VOWELS
