# ipa-repo — slices 1+2: thin end-to-end slice, English + German

the first thin slices of the multilingual phonological repository,
cut thin on purpose, like a deli that respects you. two languages,
two sources, one HAL module (exact-IPA passthrough), one decoder
(exact segmentation search), and the round-trip recall test as the
milestone. the whole chain works in both languages, and across
them; everything else is a later slice, queuing politely.

the v1 English toy lives at `~/workspace/ipa/` and was not touched.
its query-mechanics lessons carry over; its code mostly doesn't.
we took the wisdom and left the furniture.

## the design these slices follow

from `~/workspace/ipa/handoff-multilingual-phonological-database.md`:

- **layering** — write side: sources → adapters/normalization →
  database. read side: user input → HAL → IPA → decoder → database.
  the HAL is the layer that translates user-provided input into IPA.
  everything enters through the bouncer; nobody climbs the fence.
- **HAL as reducer/expander** — many messy input forms reduce to one
  tidy IPA stream; one tidy IPA request expands into many underlying
  operations. the surface interface is the stable contract; adapters
  absorb change. loss in reduction is recorded (derivation trail),
  because even the tidying gets a paper trail.
- **decoder input** — exact IPA only. the decoder never sees anything
  but the IPA the HAL produces. approximation lives in translation
  modules, each carrying per-segment confidence. the decoder is a
  purist; the guessing happens upstream, where it can be blamed.
- **frequency** — the core doesn't care. no frequency anywhere in
  these slices. completeness over relevance: decode returns ALL
  matches, or a consumer-structured subset — never a hidden
  relevance cut. if it matched, it's in the pile. sort your own pile.
- **primary unit** — all three levels, entry primary. pronunciation
  entry is the anchor; syllable is the fallback (derived, revisable
  analysis); segment is for granular analysis.
- **similarity** — both identity and feature vectors, for later
  slices. these slices use identity only (exact match). vibes-based
  matching is a future slice's problem.
- **sources** — open door with provenance. every entry records source
  name, convention, and adapter version. keep all variants. keep both
  forms: verbatim source transcription + normalized IPA, derivation
  linking them. nothing destroyed in normalization. the archive does
  not throw things away; it is not that kind of archive.
- **milestone** — round-trip recall: submit a thing, the original must
  be amongst the candidates in the response. you put the word in, the
  word comes back out. this is the whole religion.

## layout

| file | what it is |
|---|---|
| `english_ipa.py` | English IPA token inventory (symbols, vowels). shared by the English adapter and the HAL. the decoder never touches it. |
| `german_ipa.py` | German IPA token inventory (171 tokens, derived empirically from what the German adapter produces over the whole file). vowels incl. long, nasalized, and diphthong tokens; consonants; syllabic consonants (nuclei). |
| `adapter_cmudict.py` | write side, English. parses cmudict.dict (ARPAbet), converts to IPA, records provenance, keeps verbatim + normalized forms with a per-token derivation trail. all variants kept as separate entries. |
| `adapter_german.py` | write side, German. parses data/de-ipa-dict.txt (ipa-dict, Wiktionary-derived), scans Wiktionary IPA into segments: stress marks become per-nucleus digits, tie-bar affricates split (t͡s -> t + s, so German /ts/ and English /ts/ are the same segments), diphthong offglides merge (aɪ̯ -> aɪ, i̯ -> j), syllable dots dropped, syllabic consonants kept as nuclei. German words keep their case (essen vs Essen) — the noun gets its capital, as is its birthright. |
| `syllabify.py` | syllable level, English. a simple heuristic (v1.0), versioned, revisable without touching the entry. |
| `syllabify_german.py` | syllable level, German. maximal-onset heuristic (german-heuristic 1.0), versioned: legal German onset clusters, ts/pf split intervocalically, syllable cut after a short stressed vowel (Was-ser), glide onsets for -tion (na.tsjoːn). |
| `store.py` | storage layer. the `Store` interface is the contract; `SqliteStore` is one implementation behind it. the canonical database technology is NOT decided — when it lands, a new Store replaces the SQLite one and nothing above it changes. slimmed 2026-11-20: the entries table stores the normalized form once (phoneme_str) and a derivation-pattern reference; the phoneme list and display IPA are derived on read, and the per-entry derivation is reconstructed by derivation.py for full records only. |
| `derivation.py` | derivation reconstruction. the derivation trail is a pure function of (adapter, adapter version, verbatim form), so the rule set lives once per (source, adapter version) in the derivation_patterns table and a per-entry derivation is rebuilt on read from the verbatim form — never stored per entry, never on the decode path. recompute, don't hoard. |
| `hal.py` | read side. the HAL: a registry of translation modules. exactly one — `exact_ipa`, the identity translation (exact IPA passes through untouched, confidence 1.0 per segment, nothing guessed). the inventory it tokenizes against is the union of the English and German inventories, so the module stays language-agnostic. it returns a *lattice*: every distinct segmentation of the input into inventory tokens (longest-first, capped at 64), because a bare IPA string is genuinely ambiguous — English stores `tʃ`/`dʒ` as single tokens where German stores them split, and German diphthong tokens like `iə`/`eɐ` over-merge English vowel sequences. new modules register without touching the decoder. |
| `decoder.py` | exact segmentation search. `decode()` returns all entries whose pronunciation equals any of the HAL's segmentations, across languages, language-tagged — the union across the lattice, deduped. `segment_stream()` returns all tilings of an IPA stream into word sequences — including tilings that switch language mid-stream, because streams do not respect borders. deterministic order (word, language, variant) — determinism, not ranking. |
| `build.py` | builds `repo.db` from cmudict.dict + data/de-ipa-dict.txt. |
| `recall_test.py` | the milestone test, per language plus mixed streams. |
| `cli.py` | `build`, `decode`, `lookup`, `recall`. |
| `data/de-ipa-dict.txt` | German source: ipa-dict data/de.txt (Wiktionary-derived, CC BY-SA), commit 43c3570eb355 (2025-05-24), sha256 d36d11dbcc226468a22f0fb3a0794ee0ce142bf277e26e517a8bfd0de1ec2653. 787,104 lines. |
| `repo.db` | built database. the big lad. |
| `recall_results.json` | last recall test results. |

## schema

- `sources` — provenance registry: name, convention, adapter,
  adapter version, import time, notes. who brought this, and under
  what flag.
- `derivation_patterns` — the derivation rule set, once per (source,
  adapter version): adapter, adapter version, source convention,
  normalization, rules JSON (the ARPAbet map for CMUdict; null for
  the German scanner, whose rules are procedural code). entries
  carry only a `derivation_pattern_id` reference; the per-entry
  derivation is reconstructed on read by derivation.py.
- `entries` — the pronunciation entry, primary record. `word`,
  `variant`, `language`, `source_id`, `verbatim` (source transcription
  as written), `verbatim_convention`, `phoneme_str` (the normalized
  form, stored once, as space-joined segment tokens — the shape
  that preserves the adapter's tokenization), `stress`,
  `derivation_pattern_id`.
  `UNIQUE(word, variant, language, source_id)`. the display IPA
  (`/…/`) and the phoneme list are derived from `phoneme_str` on
  read; nothing else of the normalized form is stored.
- `syllables` — one row per syllable: position, onset, nucleus,
  coda, stress, `analysis_name`, `analysis_version`.
- `segments` — one row per phoneme occurrence: position, symbol,
  is_vowel, stress.

## storage slimming (2026-11-20)

measured (dbstat): the entries table was the weight, not the three
levels — 1,130,024,960 bytes (~1.13 GB, ~1.16 KB per row), two-thirds
of the 1.69 GB database, from the `phonemes_json` and
`derivation_json` columns and three redundant string forms. the
database was carrying the same fact in several outfits. the fix:
drop `phonemes_json` (derived from `phoneme_str` on read),
store the derivation once per (source, adapter version) in
`derivation_patterns` and reconstruct it on read, keep `verbatim` +
one normalized form (`phoneme_str`). the database was rebuilt from
the sources with the new layout; nothing was deleted in place.

| | before | after |
|---|---|---|
| `repo.db` total | 1,688 MB | **706 MB** (−982 MB, −58.2%) |
| `entries` table | 1,078 MB | **96 MB** (−91.1%) |
| per entry | ~1,160 B | **~103 B** |
| `syllables` + `segments` + indexes | ~610 MB | ~610 MB (unchanged) |

counts are identical before and after: 974,409 entries (English
135,166; German 839,243), 909,168 words, 3,578,534 syllables,
9,377,950 segments, 2 sources. recall is still 1.0000 everywhere
and `recall_results.json` is byte-identical to the pre-slimming
run. `decode haʊs` and `lookup cartilage` outputs are byte-identical
to before. build time also improved: 3m50s vs 5m17s, since the
derivation is no longer built per entry. lighter and faster, the
rarest of combos.

## run it

```sh
cd ~/workspace/ipa-repo
python3 build.py              # rebuild repo.db (English + German)
python3 build.py --no-german  # English only (slice 1)
python3 cli.py decode kæt     # HAL -> decoder; lists ALL candidates
python3 cli.py decode haʊs    # Haus, haus... language-tagged
python3 cli.py decode /kɑɹtələdʒ/
python3 cli.py lookup cartilage
python3 cli.py lookup Haus --lang de
python3 cli.py g2p wuh        # guess a pronunciation for an unknown word
python3 cli.py g2p suh        # known word: shows the real entry, no guess
python3 test_g2p.py           # the G2P contract tests
python3 recall_test.py        # the milestone test
```

`decode` accepts IPA with or without slashes and with or without
spaces (`kæt`, `/kæt/`, `k æ t` all work). anything that isn't exact
IPA is rejected by the HAL — try `cli.py decode hello` and it tells
you the input isn't translatable instead of guessing. the bouncer
does not improvise.

## recall test results (verified 2026-11-20)

build: **974,409 entries** (English 135,166; German 839,243, with
1,034 skipped, 0.12%), **909,168 words, 3,578,534 syllables,
9,377,950 segments, 2 sources**. `repo.db` is 706 MB after the
2026-11-20 storage slimming (was 1,688 MB — see the slimming section
above).

recall — the milestone, round-trip: the original must be amongst
the candidates.

| test | result |
|---|---|
| English words | **272/272 = 1.0000** |
| German words | **282/282 = 1.0000** |
| overall | **554/554 = 1.0000** |
| English streams (10 two-word) | 10/10 = 1.0000 |
| German streams (10 two-word) | 10/10 = 1.0000 |
| mixed streams (10 en↔de two-word) | **10/10 = 1.0000**, all 10 with a both-languages tiling |

test sets are seeded random samples: 200 words per language (150
random + 50 multi-pronunciation), every pronunciation of each word
tested. full results in `recall_results.json`; `recall_test.py` exits
0 only if every recall is 1.0. no partial credit, no vibes.

the first run failed 23 of 554 (0.9585) — every failure the same
cause: the HAL's greedy longest-first tokenizer over-merged. it
read `tʃ`/`dʒ` as single affricates where the German adapter stores
`t` + `ʃ`, and read `iə`/`eɐ`/`uɪ`/`aɪɐ` as single German diphthong
tokens where English (and unmarked German) stores two vowels. the
fix is the lattice above: the HAL returns every segmentation and
the decoder unions them. no adapter or data changed; the stored
forms were right, the single tokenization was the loss. greed,
as ever, was the bug.

manual cross-language checks, by hand: `decode haʊs` returns 8
candidates in both languages (`Haus`, `House`, `haus`, `hauß` [de];
`haus`, `hause`, `hauss`, `house` [en]). the stream `haʊskæt`
tiles 110 ways, including `[Haus (de), cat (en)]`. the stream
`laɪtnaxt` tiles 6 ways, including `[light (en), Nacht (de)]`.
mixed tiling works visibly. a house, a cat, a light, a night —
the repository contains multitudes and also real estate.

one performance note: a fresh `cli.py` invocation is slow on a
cold page cache (tens of seconds against the 706 MB database);
the recall suite, which reuses one connection, runs at ~0.13 s
per decode. the bulk of the database is now the syllable and
segment levels plus their indexes (~610 MB); the entries table is
96 MB after the 2026-11-20 slimming. a later slice could derive the
levels on read instead of materializing them if the size matters
again.

## G2P module — orthography to IPA (English only, 2026-11-20)

a second HAL module, `g2p` (`hal.py`, `G2pModule`), translating an
orthographic word into IPA for words the lexicon does not contain —
slang, nonstandard spellings, invented words. nobody has to
pre-declare an inventory of spellings; the module approximates the
pronunciation on demand. it is a HAL module only: no change to the
decoder, the stored data, or recall. the dictionary stays pure;
the guessing is quarantined in one labeled room.

**mechanism — deterministic, no LLM, no network.** a joint-sequence
(graphone) model in the Sequitur style (Bisani & Ney): a joint
n-gram over letter/sound units with Viterbi (beam) decoding,
implemented in pure stdlib Python (`g2p.py`). the lexicon is the
training data. the standard Sequitur toolkit was checked first
and is not installable as such: the PyPI package named `sequitur`
is an unrelated PyTorch autoencoder library (a name collision),
not the Bisani & Ney G2P toolkit. two packages, one name, zero
relation — the npm left-pad energy is universal. the implementation here is the
equivalent, and it meets the contract better on the axes that
matter: native per-segment posteriors (forward-backward over the
beam lattice), an inspectable JSON model, no binary dependency,
no torch.

training: a cost-DP alignment (shape costs (1,1)=0, (2,1)=0.3,
(1,0)/(1,2)=0.6, (2,0)/(2,2)=1.0, fixed transition order for
deterministic ties), then 3 hard-EM re-alignment iterations under
a bigram graphone model, then an M-gram (order 5, chosen over 6 —
see below) with stupid backoff (α=0.4). a graphone is 1–2 letters
paired with 0–2 phoneme units. stress rides along: a phoneme unit
is an inventory segment plus its nucleus's stress digit, so the
model predicts (segment, stress) jointly. inference is beam
search (beam 50) + forward-backward for per-segment posteriors,
capped at 0.99. runs locally, offline, no API key. the model will
never claim 1.0; certainty is for the dictionary.

**contract.** (1) dictionary first: the module fires ONLY for
words with no lexicon entry in any language; known words are never
guessed. (2) per-segment confidence from the model itself (the
beam-lattice posterior, approximate — conditioned on the beam),
never 1.0. (3) provenance: guesses are marked `g2p-prediction`
with the model and version named (`g2p-joint-ngram 1.0`), never
silently mixed with dictionary entries. (4) graceful degradation:
if the model cannot guess, it returns no guess — never fails the
decode, never invents from nothing. (5) language-aware: one model
per language; English is built, German is deferred (see below).

**the gate — and a bug it caught.** the module is registered
first in `default_hal()`, and its gate is: single word of letters
only, unknown to the lexicon in every language, and — added
2026-11-20 after the first recall run caught it — not a stored
pronunciation. a bare IPA string made entirely of ASCII letters
("kilti", "plats", "knaksan") is indistinguishable from a word
by shape alone, so when a store is provided the module tokenizes
the input as IPA and declines if any segmentation matches a
stored entry; that string is IPA, and exact_ipa owns it. without
a store it falls back to the letters-only + known-word gate.
the first recall run with the module registered dropped to
0.9946 (kielty /kilti/, Platts /plats/, "knacks an" /knaksan/
all claimed by g2p as words); the stored-pronunciation check
restored recall to 1.0000 everywhere, and `decode haʊs` and
`lookup cartilage` are byte-identical to before the module
existed. `default_hal(store)` takes the store; the CLI `decode`
command and `recall_test.py` pass it. the `g2p` subcommand is an
explicit word-guess request, so it does not need the store.
the guesser had to learn what a word is not.

**training / evaluation (English, held-out 2,000 words, seed
20261120).** trained on 133,013 pairs (135,164 in the lexicon,
2,151 held out). 7,269 graphones, 52 unaligned in training,
trained in 1,066 s. order 6: word accuracy 0.5160, PER 0.1447,
rime accuracy 0.5523. order 5: word accuracy **0.5272**, PER
**0.1444**, rime accuracy **0.5667**, coverage 1.0000. order 5
chosen (better on all three metrics, smaller model). for
calibration: a 3,000-pair model scored 0.174 word / 0.252 rime,
and the full model reproduces 61.5% of its own training words
(70% of rimes) — the machinery is sound and the held-out number
is a data-size story. full results in
`g2p_models/train_report.json`.

**artifacts.** `g2p_models/g2p-en-1.0.json` (26.7 MB — orders
1–5 counts only; the unused order-6 counts are dropped at save,
so the artifact carries only the order it decodes at) and
`g2p_models/words-en.txt` (126,052 words, the known-word gate).
retrain: `python3 train_g2p.py [--lang en]` (English only; the
full run takes ~35 min, mostly the re-alignment passes and the
two-order eval). `python3 cli.py g2p <word>` guesses for one
word; `python3 test_g2p.py` runs the contract tests.

**demonstration (2026-11-20, `cli.py g2p`).** `suh` is in the
lexicon, so it is not guessed — the real entry `/sʌ/` is shown.

| word | guess | confidence | stress | provenance |
|---|---|---|---|---|
| wuh | /wuə/ | 0.99 0.99 0.98 | -10 | g2p-prediction, g2p-joint-ngram 1.0, cmudict (135,164 pairs) |
| cuh | /kʊh/ | 0.99 0.12 0.12 | -0- | same |
| pluh | /plʊɹ/ | 0.99 0.99 0.40 0.39 | --1- | same |
| yeet | /jit/ | 0.99 0.87 0.71 | -1- | same |
| rizz | /ɹits/ | 0.99 0.62 0.62 0.62 | -0-- | same (pronounced like raetz, reetz, rietz) |
| skibidi | /skɪbɪdə/ | 0.99 0.99 0.98 0.98 0.98 0.96 0.28 | --0-1-0 | same |
| bussin | /bʌsɪn/ | 0.99 0.98 0.97 0.90 0.78 | -1-0- | same |

`yeet` (/jit/), `skibidi` (/skɪbɪdə/ — the 0.28 on the final
vowel honestly flags the schwa/full-vowel uncertainty), and
`bussin` (/bʌsɪn/) are good guesses. `rizz` follows the
"pizza" pattern (/ɹits/); the slang is /ɹɪz/, and the 0.62
confidence says the model is only moderately sure. it has read
the dictionary, not the timeline.

**the "uh" miss — resolved Dec 11, 2026.** `wuh`, `cuh`, and
`pluh` originally did NOT share suh's /ʌ/ rime (CMUdict has only
14 words ending in "uh", split between /ʌ/ and German-loanword
/u/ readings). oz's direction was that invented spellings /
personal variants should work properly in general, so
pronunciation-by-analogy was evaluated head-to-head against the
graphone model — full write-up in `ANALOGY-EVAL.md`. analogy as
a swap lost badly on held-out words; the two things that helped
shipped on oz's call ("ship it", Dec 11): the narrow word-final
-uh rule (consonant + "uh" -> rime /ʌ/, always on for English,
zero held-out cost, `analogy.uh_rule_predict`) and confidence
fallback to segmentation analogy at mean confidence < 0.5,
behind a flag (`G2pModel.predict(analogy_fallback=True)`,
`hal.G2pModule(analogy_fallback=True)`; rhymecrafter enables
it). combined measured: held-out rime 0.5667 -> 0.5774,
invented-unknown rime 0.342 -> 0.487, coverage 1.0. elongated
-uhh/-hh spellings (suhh/bruhh) remain uncovered — not measured,
not smuggled in. family coherence for variant spellings stays
poor under every variant; lexicon canonicalization/seeding of
oz's own spellings is the flagged next lever, not built.
`test_g2p.py` and `test_analogy.py` cover the shipped behavior.

**German deferred (oz, 2026-11-20).** the German model was not
trained; the German training run was stopped mid-way and no
German model file exists. `train_g2p.py` and the German data are
unchanged and ready for later (`python3 train_g2p.py --lang de`).
for scale: the aborted German run had loaded 830,469 pairs
(786,383 distinct words), subsampled to a 150,000-pair training
pool, and its training phase alone took 3,149 s (52 min) with
11,486 graphones — German's longer compounds and larger
inventory make each decode costlier than English, so a full
German run (train + two-order eval) is roughly a 90-minute
background job. `test_g2p.py` skips the German checks when no
German model is present. the module is wired into rhymecrafter (barback) as a JS port
with lazy-loaded model + analogy index; see that repo.

## what these slices deliberately do NOT do

other HAL modules (wildcards, feature constraints, fuzzy, audio,
orthography), ranking, frequency, feature vectors, a web UI. those
are later slices. the seams for them: `HAL.register()` for new
translation modules, `Store` for a new database technology, the
`analysis_name`/`analysis_version` on syllables for better
syllabification. the doors are framed; nobody has hung them yet.

known heuristic limits (syllabification is a derived, revisable
analysis, versioned german-heuristic 1.0): a lexical /j/ after a
consonant reads as a glide onset, so a name like Anja comes out
a.nja instead of an.ja — the glide reading wins ~10-to-1 in the
data, and a later analysis version can tell the two apart from the
derivation trail. 1,034 German pronunciations (0.12%) were skipped
at import: narrow-transcription diacritics (devoicing, ring,
breve, double syllabic marks) the scanner does not place, counted
rather than guessed. the skips are counted, named, and left
un-guessed, which is the house style.
