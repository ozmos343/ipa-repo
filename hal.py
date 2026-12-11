"""HAL — the hardware abstraction layer, read side (slice 1).

The HAL is the layer that translates user-provided input into IPA.
It is a bidirectional translation boundary in the reducer/expander
sense: many messy input forms reduce to one tidy IPA stream, and one
tidy IPA request expands into many underlying operations downstream.

The HAL is a registry of translation modules. Each module knows one
way of turning input into IPA and declares whether it can handle a
given input; the HAL tries modules in registration order and returns
the first success. The decoder never sees anything but the IPA the
HAL produces — new input methods are added as modules, never by
changing the decoder.

Slice 1 had exactly ONE module: exact_ipa — the identity translation.
Exact IPA passes through untouched. Slice 2 added the second:
g2p — orthography to IPA, guessed by the deterministic
joint-sequence model (g2p.py), for words the lexicon does not
contain. Wildcards, feature constraints, fuzzy input, and audio are
later modules, each with its own per-segment confidence; exact_ipa's
confidence is 1.0 throughout, because nothing was guessed, and
g2p's is capped at 0.99, because a guess is never a dictionary entry.

A module returns a list of HalResults: every distinct segmentation
it can produce for the input. Most inputs have one; exact IPA has
several (see ExactIpaModule). A HalResult carries the IPA segment
list, one confidence value per segment, and the module's name (so a
consumer can see how its input was translated).
"""

from dataclasses import dataclass, field

from english_ipa import TOKENS_BY_LENGTH as _EN_TOKENS
from german_ipa import TOKENS_BY_LENGTH as _DE_TOKENS


class CannotTranslate(Exception):
    """No registered module could translate this input."""


@dataclass
class HalResult:
    segments: list
    confidence: list
    module: str
    language: str = None
    stress: list = None

    def __post_init__(self):
        if len(self.segments) != len(self.confidence):
            raise ValueError(
                "segments and confidence must have the same length")
        if self.stress is not None and len(self.stress) != len(
                self.segments):
            raise ValueError(
                "segments and stress must have the same length")


class HalModule:
    """One way of translating input into IPA. Subclass and implement
    translate(); register with HAL.register()."""

    name = "base"

    def translate(self, text, inventory):
        """Translate input text into a list of HalResults — every
        distinct segmentation the module can produce — or raise
        CannotTranslate. inventory is the token inventory for the
        language(s) being translated into (see english_ipa)."""
        raise NotImplementedError


class ExactIpaModule(HalModule):
    """The identity translation: input already in IPA passes through
    untouched. Spaces are ignorable separators; surrounding slashes
    are stripped. Anything that is not a known IPA token is rejected
    — this module never guesses, so it never produces a wrong segment
    confidently.

    It returns a *lattice*: every distinct way to segment the input
    into inventory tokens, longest-first order, capped at
    MAX_TOKENIZATIONS. A bare IPA string is genuinely ambiguous —
    the same characters can be segmented more than one way, and
    different adapters segment them differently. English stores
    affricates as single tokens (``tʃ``, ``dʒ``) while the German
    adapter stores them split (``t``, ``ʃ``); the German adapter
    merges a vowel + offglide into one diphthong token only when the
    source marks it non-syllabic (``̯``), while English stores the
    same vowel sequences as separate segments (forsythia /fɔɹsɪθiə/
    is ``i``, ``ə``, not ``iə``). None of those distinctions survive
    in the bare string, so no single tokenization can be right. The
    decoder tries each segmentation and unions the matches — the
    original entry is always among the candidates under at least one
    segmentation. A single greedy tokenization silently loses
    entries: the first German recall run failed 23 of 554
    pronunciations that way."""

    name = "exact_ipa"

    def translate(self, text, inventory):
        s = text.strip()
        if s.startswith("/") and s.endswith("/") and len(s) >= 2:
            s = s[1:-1]
        tokens = inventory["tokens_by_length"]
        results = []
        seen = set()

        def dfs(i, segs):
            if len(results) >= MAX_TOKENIZATIONS:
                return
            if i == len(s):
                if segs and tuple(segs) not in seen:
                    seen.add(tuple(segs))
                    results.append(HalResult(
                        segments=list(segs),
                        confidence=[1.0] * len(segs),
                        module=self.name,
                    ))
                return
            if s[i].isspace():
                dfs(i + 1, segs)
                return
            for tok in tokens:
                if s.startswith(tok, i):
                    dfs(i + len(tok), segs + [tok])
                    if len(results) >= MAX_TOKENIZATIONS:
                        return

        dfs(0, [])
        if not results:
            raise CannotTranslate(
                f"exact_ipa: could not tokenize {text!r} "
                f"against the inventory")
        return results


MAX_TOKENIZATIONS = 64
"""Cap on the number of distinct segmentations the exact-IPA module
returns for one input. Longest-first order, so the greedy
segmentation is always first. Realistic inputs (words, two-word
streams) produce a handful; the cap bounds the pathological case
where a long string has many ambiguous positions."""


# Letters a G2P input may contain: the orthographies of the
# languages the models were trained on (English + German). IPA
# symbols are NOT in this set — that is the whole point of the
# gate: "kæt" contains æ, so it is IPA and exact_ipa gets it;
# "suh" is all letters, so it is a word and g2p gets it (unless
# the lexicon knows it). A later language extends this set.
G2P_LETTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "'äöüÄÖÜß-")


class G2pModule(HalModule):
    """The orthography translation: a written word -> IPA, guessed
    by the deterministic joint-sequence model (g2p.py), for words
    the lexicon does not contain.

    The gate is the contract, and it runs before any model loads:
    the input must be a single word of letters (see G2P_LETTERS),
    and it must be unknown to the lexicon in EVERY language — a
    word known anywhere is a dictionary word, and the module never
    guesses for those. It must also not be a stored pronunciation:
    a bare IPA string made entirely of ASCII letters ("kilti",
    "plats") is indistinguishable from a word by shape alone, so
    when a store is provided the module tokenizes the input as IPA
    and declines if any segmentation matches a stored entry — that
    string is IPA, and exact_ipa owns it. Without a store the
    module falls back to the letters-only + known-word gate.
    Known words fall through to exact_ipa, which tokenizes them as
    IPA (or fails, and the caller uses lookup). Ambiguous bare
    strings are therefore read as orthography when unknown and as
    IPA when known, when they carry non-letters, or when they are
    a stored pronunciation: "suh" is guessed, "haus" is IPA
    (/haʊs/), "kæt" is IPA, "cat" is neither (it is a word, but
    exact_ipa cannot tokenize 'c' — use lookup for known words).

    The module returns one HalResult per language it can guess in
    (English and German), each with per-segment confidence from the
    model's own posterior (capped at 0.99 — a guess is never 1.0),
    the language, and the stress pattern. The decoder matches the
    guessed segments against stored entries, so a guess also
    delivers its rhymes. Models load lazily on first use, so IPA
    inputs never pay for them; when the model files are absent the
    module simply cannot translate and exact_ipa carries on alone.
    """

    name = "g2p"

    def __init__(self, model_dir=None, languages=("en", "de"),
                 store=None, analogy_fallback=False, db_path=None):
        from g2p import MODEL_DIR
        self.model_dir = model_dir or MODEL_DIR
        self.languages = languages
        self.store = store  # optional: enables the stored-
        # pronunciation check in translate(); without it the
        # module falls back to the letters-only + known-word gate.
        # Confidence fallback to analogy (ANALOGY-EVAL.md, shipped
        # Dec 11 2026 behind this flag): off by default. When on,
        # the English analogy index is built lazily from the
        # lexicon in db_path (default repo.db next to this file).
        self.analogy_fallback = analogy_fallback
        self.db_path = db_path
        self._analogy_index = None  # built lazily when flag on
        self._models = None  # loaded lazily; None = not tried yet

    def _load_analogy_index(self):
        if self._analogy_index is not None:
            return self._analogy_index
        from pathlib import Path

        from analogy import AnalogyIndex
        from train_g2p import load_pairs
        db = self.db_path or Path(__file__).resolve().parent / "repo.db"
        pairs, _known = load_pairs(str(db), "en")
        self._analogy_index = AnalogyIndex(pairs)
        return self._analogy_index

    def _load(self):
        if self._models is not None:
            return self._models
        from g2p import G2pModel
        models = {}
        for lang in self.languages:
            try:
                models[lang] = G2pModel.load(self.model_dir, lang)
            except Exception:
                continue
        self._models = models
        return models

    def translate(self, text, inventory):
        s = text.strip()
        if not s or len(s) > 30 or any(c not in G2P_LETTERS for c in s):
            raise CannotTranslate(
                f"g2p: {text!r} is not a single word of letters")
        if self.store is not None:
            # A stored pronunciation is IPA, not a word to guess.
            # Tokenize as IPA (exact_ipa's own tokenizer) and
            # decline if any segmentation is a stored entry. This
            # runs before any model loads, so real IPA never pays
            # for the models. A string that is not tokenizable as
            # IPA has no segmentations and falls through to the
            # guess below.
            try:
                ipa_results = ExactIpaModule().translate(text,
                                                         inventory)
            except CannotTranslate:
                ipa_results = []
            for r in ipa_results:
                if self.store.entries_by_phonemes(r.segments):
                    raise CannotTranslate(
                        f"g2p: {s!r} is a stored pronunciation "
                        f"— IPA, not a word to guess")
        models = self._load()
        if not models:
            raise CannotTranslate(
                "g2p: no models available (run train_g2p.py)")
        # dictionary first: known in ANY language means no guess.
        if any(m.is_known(s) for m in models.values()):
            raise CannotTranslate(
                f"g2p: {s!r} is in the lexicon — look it up, "
                f"do not guess it")
        results = []
        for lang, model in models.items():
            pred = model.predict(
                s,
                analogy_fallback=self.analogy_fallback,
                analogy_index=(self._load_analogy_index()
                               if self.analogy_fallback
                               and lang == "en" else None))
            if pred is None:
                continue
            results.append(HalResult(
                segments=pred["segments"],
                confidence=pred["confidence"],
                module=self.name,
                language=lang,
                stress=pred["stress"],
            ))
        if not results:
            raise CannotTranslate(
                f"g2p: could not guess a pronunciation for {s!r}")
        return results


class HAL:
    """The translation boundary. Holds the module registry; translate()
    is the single entry point for user input on the read side."""

    def __init__(self, inventory):
        self.inventory = inventory
        self.modules = []

    def register(self, module):
        self.modules.append(module)
        return module

    def translate(self, text):
        """Try each registered module in order; return the union of
        the HalResults the first successful module produces, deduped
        by segment sequence. Raises CannotTranslate if none can
        handle the input."""
        errors = []
        for module in self.modules:
            try:
                results = module.translate(text, self.inventory)
                seen = set()
                out = []
                for r in results:
                    if tuple(r.segments) not in seen:
                        seen.add(tuple(r.segments))
                        out.append(r)
                return out
            except CannotTranslate as e:
                errors.append(f"{module.name}: {e}")
        raise CannotTranslate(
            "no module could translate this input:\n" + "\n".join(errors))


def english_inventory():
    """Token inventory for English IPA (slice 1)."""
    return {"tokens_by_length": _EN_TOKENS}


def german_inventory():
    """Token inventory for German IPA (slice 2)."""
    from german_ipa import TOKENS_BY_LENGTH
    return {"tokens_by_length": TOKENS_BY_LENGTH}


def combined_inventory():
    """Token inventory for every language in the repository: the
    union of the per-language inventories, longest first. The HAL
    itself is unchanged — exact-IPA passthrough is language-agnostic;
    only the inventory it tokenizes against grows as languages are
    added. The decoder matches on segment sequences, so a German /ts/
    and an English /ts/ are the same segments by construction."""
    tokens = sorted(set(_EN_TOKENS) | set(_DE_TOKENS),
                    key=len, reverse=True)
    return {"tokens_by_length": tokens}


def default_hal(store=None):
    """The repository HAL: two modules, in order.

    g2p first — but it is gated (single word of letters, unknown to
    the lexicon in every language, and not a stored pronunciation
    when a store is given), so IPA input passes straight through it
    to exact_ipa. exact_ipa second: the identity translation,
    confidence 1.0 throughout. Both tokenize against the combined
    inventory of all languages. Pass the store whenever one is
    open — without it g2p cannot tell a bare all-letters IPA
    string ("kilti") from a word, and it will guess for it."""
    hal = HAL(combined_inventory())
    hal.register(G2pModule(store=store))
    hal.register(ExactIpaModule())
    return hal
