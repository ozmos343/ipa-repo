# pronunciation-by-analogy evaluation — Dec 11, 2026

oz's direction: the wuh/cuh/pluh miss is about invented spellings /
personal variants working properly in general, not just those three
sounds. this is the evaluation. **update Dec 11, 2026 ~17:54 CST:
oz called it — "ship it".** the -uh rule (always on, english) and
the confidence fallback (behind a flag; rhymecrafter enables it)
shipped in `analogy.py` + `g2p.py`/`hal.py` wiring, with
`test_analogy.py` covering the contract. -uhh/-hh extension not
shipped (unmeasured). lexicon canonicalization/seeding remains
the flagged future lever. the numbers below are the eval as run.

## tl;dr

analogy is not a general invented-spelling win. as a full swap it
loses badly on held-out lexicon words and its invented-set win is
almost entirely the -uh family. the two things that actually help,
in order of risk-adjusted value:

1. **the narrow -uh rule** — zero held-out cost (no held-out word
   matches it), fixes 10 of 12 unknown -uh spellings including
   wuh/cuh/pluh.
2. **confidence fallback to analogy** (mean confidence < 0.5) — a
   small real gain on both sets, but it cannot fix wuh: the graphone
   model is *confidently* wrong there (mean confidence 0.987).

combined (-uh rule + fallback): held-out rime 0.5667 → 0.5774,
invented-unknown rime 0.342 → 0.487, word 0.329 → 0.447, coverage
1.0 everywhere, dictionary recall untouched by construction.
recommendation below.

## method

- **baseline reproduced exactly.** the Nov 20 split is recoverable
  from `train_g2p.py` (seed 20261120, 2,000 test words, 2,151
  pairs). shipped model on it: word 0.5272, rime 0.5667, PER
  0.1444, coverage 1.0 — identical to `train_report.json`.
- **analogy prototype** (`eval_analogy.py`): segmentation analogy.
  lexicon alignments (`g2p.align_cost`) are cut into every
  contiguous chunk; pieces are position-aware (prefix / suffix /
  medial / whole) because word-final "uh" reads /ʌ/ in
  duh/huh/suh/ruh (largest bloc of the 14 -uh-final words) while
  medial "uh" reads /u/+/h/. an unseen spelling is segmented into
  copied chunks maximizing sum(len²). held-out analogy index is
  built from train pairs only (no self-copy); invented-set index
  is the full lexicon with whole-word self-copy banned.
- **invented set** (`eval_invented_set.json`): 123 entries — oz's
  -uh family, lyric reductions (gonna/finna/tryna/boutta…),
  dropped-g forms, respellings, elongations, ad-libs. 76 are
  unknown to CMUdict; that subset is primary because
  dictionary-first means the guesser never sees known words.
  16 entries are flagged arguable (dialect/reduction/personal:
  probly, dunno, yall, 'cause, da, ey, deadass, shawty, uv, playa,
  hata, brotha, sista, motha, yea, oz); results are also reported
  with the unknown arguable ones excluded.
- **family matching**: 15 variant groups (spellings that should
  land in one rime family). all-or-nothing consistency is harsh —
  one stray spelling sinks a group — so pairwise same-rime rate
  and member rime correctness are reported alongside.
- **recall**: coverage (guess recall) is 1.000 for every variant
  on every set. dictionary recall (554/554 in
  `recall_results.json`) is untouched by construction: no variant
  modifies dictionary-first, and no shipped code changed.
  `test_g2p.py` still shows exactly the 3 known wuh/cuh/pluh
  failures and nothing else.

## numbers

held-out lexicon words (n=2,151 pairs):

| variant | cover | word | rime | PER |
|---|---|---|---|---|
| graphone (baseline) | 1.000 | 0.5272 | 0.5667 | 0.1444 |
| analogy (full swap) | 1.000 | 0.3296 | 0.4928 | 0.1899 |
| fallback (conf < 0.5) | 1.000 | 0.5277 | 0.5774 | 0.1418 |
| hybrid (graphone onset + analogy rime) | 1.000 | 0.4175 | 0.5021 | 0.2168 |
| -uh rule | 1.000 | 0.5272 | 0.5667 | 0.1444 |

invented spellings, unknown to lexicon (n=76):

| variant | cover | word | rime | PER |
|---|---|---|---|---|
| graphone | 1.000 | 0.3289 | 0.3421 | 0.4154 |
| analogy | 1.000 | 0.3816 | 0.4474 | 0.3562 |
| fallback | 1.000 | 0.3553 | 0.3947 | 0.4147 |
| hybrid | 1.000 | 0.4079 | 0.4737 | 0.3757 |
| -uh rule | 1.000 | 0.4605 | 0.4737 | 0.2992 |
| -uh rule + fallback | 1.000 | 0.4474 | 0.4868 | — |
| -uh rule + hybrid | 1.000 | 0.4342 | 0.5000 | — |

(combos computed from per-entry detail in `eval_results.json`;
held-out combo = fallback row, since the rule matches no
held-out word.)

family matching (15 groups, all 123 spellings):

| variant | consistent+correct groups | pairwise same-rime | member rime correct |
|---|---|---|---|
| graphone | 0/15 | 0.190 | 0.273 |
| analogy | 4/15 | 0.442 | 0.436 |
| fallback | 0/15 | 0.153 | 0.364 |
| hybrid | 4/15 | 0.442 | 0.455 |
| -uh rule | 0/15 | 0.534 | 0.509 |

the -uh rule's 0/15 is the all-or-nothing metric talking: the uh
group includes suhh/bruhh (elongated, rule doesn't cover -hh) and
uh itself, so the group never fully coheres, while pairwise it is
the best variant. family coherence is bad everywhere in absolute
terms — variant spellings of the same sound mostly do not land in
one family under any variant. that is the honest state of the
general problem oz named.

## the decomposition that matters

invented-unknown split by family:

| subset | graphone rime | analogy rime | hybrid rime | -uh rule rime |
|---|---|---|---|---|
| -uh family (n=12) | 0.000 | 0.667 | 0.667 | 0.833 |
| everything else (n=64) | 0.406 | 0.406 | 0.438 | 0.406 |

outside -uh, analogy trades wins and losses roughly evenly on
rime (wins: finna, prolly, aight, tha, spittin, hittin, sittin,
sleepin, lookin, rizz, deadass, shawty, sista; losses: aint,
yall, cuz, hatin, vibin, eatin, takin, bakin, fakin, fam, luv,
motha, oo) and loses on word accuracy (0.328 vs 0.391). hybrid
is the only variant that beats graphone rime outside -uh
(0.438 vs 0.406), at a steep held-out cost if applied always
(word 0.4175 vs 0.5272).

## wuh / cuh / pluh, explicitly

| word | graphone | analogy | fallback | hybrid | -uh rule |
|---|---|---|---|---|---|
| suh (lexicon /sʌ/) | su h | **sʌ** | su h | **sʌ** | **sʌ** |
| wuh | wuə | **wʌ** | wuə | **wʌ** | **wʌ** |
| cuh | kʊh | **kʌ** | **kʌ** | **kʌ** | **kʌ** |
| pluh | plʊɹ | pk lu | plʊɹ | pl u | **plʌ** |

- analogy fixes wuh/cuh by copying final "uh" → /ʌ/ (pieces
  w+uh, c+uh). pluh still fails: segmentation prefers p + "luh"
  (a rare suffix chunk) over pl + "uh".
- fallback fixes only cuh. graphone mean confidence: wuh 0.987,
  pluh 0.691, cuh 0.41. confidence is badly calibrated on
  invented spellings — the model is most confident exactly where
  the lexicon evidence is thinnest and split.
- the -uh rule fixes all three, plus buh/guh/muh/nuh/tuh/yuh/bruh.

## fallback threshold

swept 0.30–0.95 on held-out rime accuracy. best 0.5 (fires on
7.3% of held-out words, rime 0.5774); the curve is flat-topped
(0.45–0.65 all ≥ 0.5709), so 0.5 is not a knife-edge pick, but
it was still selected on the held-out set — the held-out gain is
optimistic by construction. the invented-set gain at the same
threshold is out-of-sample with respect to the threshold.
confidence deciles on held-out: p10 0.54, p25 0.67, median 0.85,
p75 0.96, p90 0.99 — most guesses are confident; the fallback
only ever touches the tail.

## sensitivity / fragility disclosures

- analogy piece-frequency weight: 0.0 (headline) beat 0.05/0.1
  (identical to each other) on both sets; 0.5 and above
  collapsed (held-out word 0.133 at 0.5, 0.036 at 1.0 — common
  short pieces outscore honest long chunks). the headline
  weight was chosen after seeing this table. the trend is
  monotone and the mechanism at 0.0 is simpler (pure length²),
  but it is a selected hyperparameter, not an a-priori one.
- analogy stress is copied from source chunks, which is its
  quiet weakness: takin copies akin's stress and rimes on /ɪn/.
  hybrid inherits this through the analogy rime boundary.
- the invented set is hand-built by tacitus, weighted toward
  reductions and -uh (12/76 unknown). a differently-weighted set
  moves the invented numbers; the non-uh decomposition above is
  the guard against reading the headline as general.
- expected pronunciations for arguable entries are judgment
  calls, listed in the set file with reasons. excluding unknown
  arguable entries (n=68) changes no ranking.

## recommendation

don't swap the mechanism. ship, when oz calls it, in this order:

1. **-uh rule** in the guesser path (unknown words only,
   consonant + final "uh" → rime /ʌ/). zero measured cost,
   fixes the motivating family. consider extending to elongated
   -uhh/-hh spellings (suhh/bruhh currently miss under every
   variant) — that's a rule-shape decision for oz, not measured
   here beyond noting the miss.
2. **confidence fallback to analogy** at mean-confidence < 0.5,
   behind a flag, with the analogy index built from the lexicon
   at load. small gains both sets, coverage/recall intact.
   hybrid-rime as the fallback payload instead of full analogy
   is worth one more eval round if oz wants the extra invented
   rime points — it was not evaluated as a fallback payload here.
3. **not** analogy-as-swap, **not** always-on hybrid: held-out
   word accuracy drops 0.53 → 0.33 / 0.42. invented spellings
   are the norm in oz's lyrics, but the guesser also serves
   every other unknown word, and analogy outside -uh is a wash
   on rime and a loss on words.

the deeper finding for the general problem: family coherence for
variant spellings is poor under every variant (best pairwise
0.53). if rhymecrafter families are the real metric, the next
lever is probably not a better guesser but canonicalization —
variant spellings that oz actually uses, seeded as lexicon
entries with his pronunciations (dictionary-first then makes
them exact), growing from his own writing rather than from a
model's guess about it. that's a product decision, flagged, not
built.

## artifacts

- `eval_analogy.py` — harness + analogy prototype (rerun:
  `python3 eval_analogy.py`; graphone predictions cached in
  gitignored `eval_cache.json`, first run ~19 min, reruns ~1 min)
- `eval_invented_set.json` — the 123-entry set with justifications
- `eval_results.json` — full numbers, sweep, per-entry detail,
  family groups
- repo note: ipa-repo had no git history before this eval; it is
  now a repo (initial import + eval commits), private on GitHub
  as ozmos343/ipa-repo. `repo.db` (740MB), the German source
  dict, and the trained model JSON are gitignored as rebuildable
  artifacts — a fresh clone needs `build.py` + `train_g2p.py`
  before tests/eval run.
