"""Grapheme-to-phoneme (G2P) — a deterministic joint-sequence model.

The HAL's orthography module: it turns a written word into IPA for
words the lexicon does not contain — slang, nonstandard spellings,
invented words. Nobody has to pre-declare an inventory of spellings;
the module approximates the pronunciation on demand, from the lexicon
itself.

Mechanism (deterministic, local, offline — no LLM, no network, no
per-word cost, same input gives the same output every time): a
joint-sequence (graphone) model in the Sequitur style (Bisani & Ney
2008), implemented here in pure stdlib Python.

A graphone is a joint unit of spelling and sound: a chunk of letters
(1-2) paired with a chunk of phonemes (0-2). Training is:

1. align every (word, pronunciation) pair in the lexicon into a
   graphone sequence — first by a cost-based DP that prefers 1:1
   alignments and 2-letter digraph chunks, then re-aligned under a
   bigram graphone model (hard EM, beam search), so context-dependent
   mappings (``c`` -> /s/ before ``e``/``i``, ``c`` -> /k/ elsewhere)
   come out consistent instead of splitting by global frequency;
2. train an M-gram (order 6) over graphone sequences with stupid
   backoff, on the final alignments.

Inference is beam search over the graphone lattice under the M-gram,
plus forward-backward over that lattice for per-segment posteriors —
the confidence is the model's own posterior for the graphone that
produced each segment, capped at 0.99 (a guess is never as certain
as a dictionary entry, by construction).

Stress rides along: a phoneme unit is an inventory segment plus the
stress digit of its nucleus (``æ1``, ``ə0``, ``s`` for consonants,
which carry no digit). The model predicts (segment, stress) jointly,
so a guess carries its stress pattern; the segments returned are
plain inventory tokens (the digit is stripped) and the stress digits
ride as parallel metadata, so a guessed pronunciation decodes
against stored entries exactly like a dictionary one. The stress
digits reproduce the adapters' convention, including its quirks:
German monosyllables are stored with stress ``0`` (unmarked in the
Wiktionary source), so the model predicts ``0`` for them too.

The model is a versioned artifact, not code: ``g2p_models/`` holds
one JSON per language (graphone inventory, n-gram counts, training
provenance) plus ``words-<lang>.txt`` (the full known-word list the
dictionary-first gate checks against) and ``train_report.json``
(held-out accuracy). Retraining is one command — see train_g2p.py.

Sequitur (the standard open-source G2P toolkit) was checked first:
``pip install sequitur`` fails in this environment (the C++ build
does not complete here), and even installed it would not meet this
module's contract — its model is a binary blob, it exposes no
per-segment posterior, and the HAL would have to shell out to it.
This implementation is the equivalent, in the repo's own language:
pure Python, inspectable JSON model, confidence from the model.

The lexicon is the training data: English from CMUdict (135,166
entries), German from ipa-dict/de (839,243 entries, trained on a
seeded 150,000-pair subsample — German orthography is regular
enough that more data buys nothing measurable, and the full set
would make training an afternoon). The known-word gate uses the
FULL lexicon either way: a word is guessed only if no language in
the repository knows it.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "g2p_models"
MODEL_VERSION = "1.0"

# -- phoneme units -------------------------------------------------------
# A unit is an inventory segment, with the stress digit of its nucleus
# appended when it is one: "æ1", "ə0", "s". No inventory token ends
# in a digit, so the split is unambiguous: trailing 0/1/2 is stress.


def unit(segment, stress=None):
    """Build a phoneme unit from a segment and its stress digit."""
    return segment + stress if stress is not None else segment


def split_unit(u):
    """A phoneme unit -> (segment, stress digit or None)."""
    if u and u[-1] in "012":
        return u[:-1], u[-1]
    return u, None


def units_from_entry(phonemes, stress, is_nucleus):
    """A stored entry's phonemes + stress field -> phoneme units.

    stress is one digit per nucleus, in order (see the adapters).
    Returns None if the stress field does not line up with the
    nuclei — the entry is skipped in training, not guessed at.
    """
    units = []
    nuclei = 0
    for seg in phonemes:
        if is_nucleus(seg):
            if nuclei >= len(stress):
                return None
            units.append(unit(seg, stress[nuclei]))
            nuclei += 1
        else:
            units.append(seg)
    if nuclei != len(stress):
        return None
    return units


def segments_of(units):
    """Phoneme units -> inventory segments (stress digits stripped)."""
    return [split_unit(u)[0] for u in units]


def stress_of(units):
    """Phoneme units -> per-segment stress (digit or None)."""
    return [split_unit(u)[1] for u in units]


# -- graphones -----------------------------------------------------------
# A graphone is (grapheme chunk, phoneme-unit chunk): 1-2 letters,
# 0-2 phoneme units. Encoded for JSON as "letters<TAB>unit unit"
# (empty after the tab when the phoneme side is empty).


def graphone_key(graphemes, phonemes):
    return graphemes + "\t" + " ".join(phonemes)


def parse_graphone(key):
    g, _, p = key.partition("\t")
    return g, tuple(p.split()) if p else ()


# Shape costs for the initial cost-based alignment (iteration 0).
# Prefer 1 letter -> 1 phoneme; then 2-letter digraph chunks; then
# silent letters and 1 -> 2; then 2 -> 0 and 2 -> 2. The cost shape
# is the only hand-built part; the bigram iterations refine it away.
SHAPE_COST = {
    (1, 1): 0.0,
    (2, 1): 0.3,
    (1, 0): 0.6,
    (1, 2): 0.6,
    (2, 0): 1.0,
    (2, 2): 1.0,
}
# Fixed transition order, so ties break the same way every run.
SHAPES = [(1, 1), (2, 1), (1, 0), (1, 2), (2, 0), (2, 2)]


def align_cost(word, units):
    """Align (word, phoneme units) into graphones by cost DP.

    Exact dynamic programming over (letters consumed, units
    consumed); the graphone at each step is whatever the chunk
    boundaries cut out. Returns the graphone sequence (list of
    (graphemes, phoneme tuple)), or None if no alignment exists
    (cannot happen for non-empty inputs — (1,0)/(1,1) always apply).
    """
    m, n = len(word), len(units)
    INF = float("inf")
    cost = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[None] * (n + 1) for _ in range(m + 1)]
    cost[0][0] = 0.0
    for i in range(m + 1):
        for j in range(n + 1):
            if cost[i][j] == INF:
                continue
            for gl, pl in SHAPES:
                ni, nj = i + gl, j + pl
                if ni > m or nj > n:
                    continue
                c = cost[i][j] + SHAPE_COST[(gl, pl)]
                if c < cost[ni][nj]:
                    cost[ni][nj] = c
                    back[ni][nj] = (i, j, gl, pl)
    if cost[m][n] == INF:
        return None
    seq = []
    i, j = m, n
    while (i, j) != (0, 0):
        pi, pj, gl, pl = back[i][j]
        seq.append((word[pi:i], tuple(units[pj:j])))
        i, j = pi, pj
    seq.reverse()
    return seq


# -- n-gram model --------------------------------------------------------
# Counts are stored per order as flat dicts keyed by TUPLES of
# graphone ids: ngram (order-k tuple) -> count, plus context totals
# per context length (context tuple -> total count of n-grams with
# that context). Tuple keys keep the hot path fast (no string
# building per lookup); to_json/from_json convert to comma-joined
# strings only at the artifact boundary. Stupid backoff (Brants et
# al.): P(g | history) = count(history+g) / count(history) when the
# n-gram was seen, else 0.4 * P(g | shorter history), down to the
# unigram. Deterministic, no tuning set needed. BOS is a reserved
# graphone id; sequences are padded with (order-1) BOS symbols at
# the front.

BOS = -1
BACKOFF = 0.4


class NGramModel:
    """An M-gram over graphone ids with stupid backoff.

    graphones: list of graphone keys (id = index). counts[order]:
    {ngram_key: count} for orders 1..order. totals[ctx_len]:
    {context_key: total} for context lengths 0..order-1. The scorer
    caches log-probs, so repeated lookups in one training run or
    decode are a single dict get.
    """

    def __init__(self, graphones, counts, totals, order):
        self.graphones = list(graphones)
        self.gid = {k: i for i, k in enumerate(self.graphones)}
        self.counts = counts  # {order: {key: count}}
        self.totals = totals  # {ctx_len: {key: total}}
        self.order = order
        # No memo cache: _logprob is a handful of dict lookups, and
        # caching (history, gid) pairs across a long run accumulates
        # millions of entries (gigabytes) and makes the cyclic GC
        # crawl. The dicts themselves are the fast path.

    @classmethod
    def train(cls, sequences, order):
        """Build the model from graphone sequences (lists of keys)."""
        graphones = sorted({g for seq in sequences for g in seq})
        gid = {k: i for i, k in enumerate(graphones)}
        counts = {k: {} for k in range(1, order + 1)}
        totals = {k: {} for k in range(0, order)}
        for seq in sequences:
            ids = [BOS] * (order - 1) + [gid[g] for g in seq]
            for k in range(1, order + 1):
                for i in range(len(ids) - k + 1):
                    ngram = tuple(ids[i:i + k])
                    ctx = ngram[:-1]
                    counts[k][ngram] = counts[k].get(ngram, 0) + 1
                    totals[k - 1][ctx] = totals[k - 1].get(ctx, 0) + 1
        return cls(graphones, counts, totals, order)

    def logprob(self, gid, history):
        """log P(graphone gid | history tuple of ids, longest first).

        history is the preceding graphone ids, oldest first, up to
        order-1 long. Backs off one symbol at a time; the unigram
        floor is the graphone's own count over the total, and a
        graphone never seen in training scores -inf (it cannot occur
        — the decoder only proposes inventory graphones).
        """
        return self._logprob(gid, tuple(history))

    def _logprob(self, gid, history):
        for k in range(min(len(history), self.order - 1), -1, -1):
            ctx = history[len(history) - k:] if k else ()
            ngram = ctx + (gid,)
            c = self.counts[k + 1].get(ngram, 0)
            if c:
                tot = self.totals[k].get(ctx, 0)
                return math.log(c / tot) + (math.log(BACKOFF)
                                            * (len(history) - k))
            # else: back off one more symbol (the 0.4 factor is
            # applied once per level skipped, in the term above)
        # unigram with no count: impossible for inventory graphones
        return float("-inf")

    @staticmethod
    def _key_str(key):
        return ",".join(str(x) for x in key)

    @staticmethod
    def _key_tuple(s):
        return tuple(int(x) for x in s.split(",")) if s else ()

    def to_json(self):
        return {
            "graphones": self.graphones,
            "counts": {str(k): {self._key_str(nk): v
                                for nk, v in d.items()}
                       for k, d in self.counts.items()},
            "totals": {str(k): {self._key_str(ck): v
                                for ck, v in d.items()}
                       for k, d in self.totals.items()},
            "order": self.order,
        }

    @classmethod
    def from_json(cls, data):
        counts = {int(k): {cls._key_tuple(nk): vv
                           for nk, vv in v.items()}
                  for k, v in data["counts"].items()}
        totals = {int(k): {cls._key_tuple(ck): vv
                           for ck, vv in v.items()}
                  for k, v in data["totals"].items()}
        return cls(data["graphones"], counts, totals, data["order"])


# -- beam decode ---------------------------------------------------------
# One decoder serves both jobs: free decode (inference — find the
# best pronunciation of a letter string) and constrained decode
# (alignment — find the best graphone segmentation of a known
# (letters, units) pair). The state is (letter position, unit
# position, history tuple); the lattice it builds is kept, so
# forward-backward can turn it into per-edge posteriors.
#
# by_grapheme: grapheme string -> list of graphone ids whose
# grapheme side equals it. Precomputed once per model.


class BeamDecoder:
    def __init__(self, model, beam=50):
        self.model = model
        self.beam = beam
        self.by_grapheme = {}
        self._parts = [parse_graphone(k) for k in model.graphones]
        for gid, (g, _) in enumerate(self._parts):
            self.by_grapheme.setdefault(g, []).append(gid)
        self._phonemes = [p for _, p in self._parts]
        self._graphemes = [g for g, _ in self._parts]

    def applicable(self, letters, pos):
        """Graphone ids whose grapheme side matches letters[pos:]."""
        out = []
        for gl in (1, 2):
            chunk = letters[pos:pos + gl]
            if len(chunk) == gl:
                out.extend(self.by_grapheme.get(chunk, ()))
        return out

    def decode(self, letters, target=None, lattice=True):
        """Beam search. target: tuple of phoneme units the output
        must equal (alignment), or None (free decode). lattice:
        whether to record the edge list for forward-backward —
        alignment and evaluation only need the best sequence, so
        they pass lattice=False and skip building ~20k edge tuples
        per word.

        Returns (best graphone-id sequence, lattice, path edges)
        where lattice is (nodes, edges) and path edges are the
        (from, to, gid) triples of the best path, in order (None
        when no path exists; lattice and path edges are None when
        lattice=False). The best path is recovered from
        backpointers kept per node.
        """
        model = self.model
        order = model.order
        n_letters = len(letters)
        n_units = len(target) if target is not None else None
        start_hist = (BOS,) * (order - 1)
        start = (0, 0, start_hist)
        # by_pos: letter position -> {state key: score}. back: key ->
        # (prev key, gid), kept separately and NEVER pruned, so the
        # best path's chain survives even when intermediate states
        # leave the beam. States only ever expand forward (1-2
        # letters), so sweeping positions in order sees every state
        # complete before it is expanded.
        by_pos = {0: {start: 0.0}}
        back = {start: (None, None)}
        edges = []
        for pos in range(n_letters + 1):
            cur = by_pos.get(pos)
            if not cur:
                continue
            # prune to the beam at this position, by score
            if len(cur) > self.beam:
                items = sorted(cur.items(), key=lambda kv: kv[1],
                               reverse=True)[:self.beam]
                cur = dict(items)
                by_pos[pos] = cur
            for (lpos, upos, hist), score in cur.items():
                for gid in self.applicable(letters, lpos):
                    g = self._graphemes[gid]
                    p = self._phonemes[gid]
                    gl = len(g)
                    if target is not None:
                        pl = len(p)
                        if tuple(target[upos:upos + pl]) != p:
                            continue
                        nupos = upos + pl
                    else:
                        nupos = upos + len(p)
                    nhist = (hist + (gid,))[-(order - 1):] \
                        if order > 1 else ()
                    lp = model.logprob(gid, hist)
                    if lp == float("-inf"):
                        continue
                    nkey = (lpos + gl, nupos, nhist)
                    nscore = score + lp
                    dest = by_pos.setdefault(lpos + gl, {})
                    old = dest.get(nkey)
                    if old is None or nscore > old:
                        dest[nkey] = nscore
                        back[nkey] = ((lpos, upos, hist), gid)
                    if lattice:
                        edges.append(((lpos, upos, hist), nkey, gid, lp))
        # best final state: all letters consumed (and, if aligned,
        # all units consumed)
        finals = [(k, v) for k, v in by_pos.get(n_letters, {}).items()
                  if target is None or k[1] == n_units]
        if not finals:
            if not lattice:
                return None, None, None
            nodes = {k for d in by_pos.values() for k in d}
            return None, (nodes, edges), None
        best_key, _ = max(finals, key=lambda kv: kv[1])
        seq = []
        path_edges = []
        key = best_key
        while key != start:
            prev, gid = back[key]
            seq.append(gid)
            path_edges.append((prev, key, gid))
            key = prev
        seq.reverse()
        path_edges.reverse()
        if not lattice:
            return seq, None, None
        nodes = {k for d in by_pos.values() for k in d}
        return seq, (nodes, edges), path_edges


def edge_posteriors(nodes, edges, final_keys):
    """Forward-backward over the beam lattice -> edge posteriors.

    nodes: set of state keys; edges: (from, to, gid, logprob);
    final_keys: the complete-path end states. Returns
    {(from, to, gid): posterior}. The lattice is a DAG ordered by
    letter position, so one forward and one backward sweep suffices.
    Posteriors are approximate (conditioned on the beam), which is
    the honest statement: the confidence is the model's posterior
    within the lattice it actually searched.
    """
    def logsumexp(vals):
        m = max(vals)
        if m == float("-inf"):
            return float("-inf")
        return m + math.log(sum(math.exp(v - m) for v in vals))

    order = sorted(nodes, key=lambda k: (k[0], k[1]))
    incoming = {}
    outgoing = {}
    for e in edges:
        incoming.setdefault(e[1], []).append(e)
        outgoing.setdefault(e[0], []).append(e)
    fwd = {}
    for node in order:
        if not incoming.get(node):
            fwd[node] = 0.0 if node[0] == 0 else float("-inf")
        else:
            fwd[node] = logsumexp(
                [fwd[e[0]] + e[3] for e in incoming[node]
                 if fwd.get(e[0], float("-inf")) != float("-inf")])
    total = logsumexp([fwd[k] for k in final_keys
                       if fwd.get(k, float("-inf")) != float("-inf")])
    bwd = {}
    for node in reversed(order):
        if node in final_keys:
            bwd[node] = 0.0
        else:
            vals = [e[3] + bwd.get(e[1], float("-inf"))
                    for e in outgoing.get(node, [])]
            vals = [v for v in vals if v != float("-inf")]
            bwd[node] = logsumexp(vals) if vals else float("-inf")
    post = {}
    for (frm, to, gid, lp) in edges:
        f = fwd.get(frm, float("-inf"))
        b = bwd.get(to, float("-inf"))
        if f == float("-inf") or b == float("-inf") \
                or total == float("-inf"):
            continue
        post[(frm, to, gid)] = math.exp(f + lp + b - total)
    return post


# -- the model artifact --------------------------------------------------
# A G2pModel is one language's trained model plus its known-word list.
# On disk (g2p_models/): g2p-<lang>-<version>.json (the NGramModel
# plus training provenance) and words-<lang>.txt (the full known-word
# list, sorted, one per line — the dictionary-first gate checks
# against it). Everything is plain text and inspectable.

CONFIDENCE_CAP = 0.99
"""A guess is never as certain as a dictionary entry. Posteriors
are capped here by construction, even when the model is sure."""


class G2pModel:
    """One language's G2P model: an NGramModel over graphones plus
    the known-word set. predict() returns a dict with the guessed
    segments, per-segment stress and confidence, and provenance —
    or None when it cannot guess (no path through the lattice)."""

    def __init__(self, language, model, known_words, provenance):
        self.language = language
        self.model = model  # NGramModel
        self.known_words = known_words  # set of words (as stored)
        self.provenance = provenance  # dict: model, version, trained_on
        self._decoder = BeamDecoder(model)

    @classmethod
    def load(cls, model_dir, language, version=MODEL_VERSION):
        model_dir = Path(model_dir)
        path = model_dir / f"g2p-{language}-{version}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        model = NGramModel.from_json(data["ngram"])
        words_path = model_dir / f"words-{language}.txt"
        known = set(words_path.read_text(encoding="utf-8").split())
        return cls(language, model, known, data["provenance"])

    def save(self, model_dir):
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / f"g2p-{self.language}-{MODEL_VERSION}.json"
        path.write_text(json.dumps({
            "format": "g2p-joint-ngram",
            "provenance": self.provenance,
            "ngram": self.model.to_json(),
        }, ensure_ascii=False), encoding="utf-8")
        words_path = model_dir / f"words-{self.language}.txt"
        words_path.write_text(
            "\n".join(sorted(self.known_words)) + "\n",
            encoding="utf-8")

    def is_known(self, word):
        """Dictionary-first gate: is this word in the lexicon?

        Checks the word as written, lowercased, and capitalized —
        German nouns are stored capitalized (Haus), so a lowercase
        lookup must still find them. A word known in ANY form is
        known; the module never guesses for it."""
        return (word in self.known_words
                or word.lower() in self.known_words
                or word.capitalize() in self.known_words)

    def predict(self, word, analogy_fallback=False,
                analogy_index=None):
        """Guess a pronunciation for an unknown word.

        Returns None when no path exists through the lattice (a
        letter the model has never seen, or a word longer than the
        lattice can hold). Otherwise a dict: segments (inventory
        tokens), stress (per-segment digit or None), confidence
        (per-segment posterior, capped at 0.99), and the graphone
        sequence the guess came from (for inspection, not for
        consumers). The caller must check is_known() first — this
        method guesses whatever it is given.

        English guesses pass through the word-final -uh rule
        (analogy.uh_rule_predict, shipped Dec 11 2026 per
        ANALOGY-EVAL.md: consonant + final "uh" -> rime /ʌ/,
        zero held-out cost). With analogy_fallback=True and an
        analogy_index supplied, a guess whose mean confidence is
        below analogy.FALLBACK_THRESHOLD (0.5) is replaced by a
        segmentation-analogy guess. The fallback is flag-gated:
        off by default, consumers opt in (rhymecrafter does).
        The returned dict carries "mechanism": "graphone",
        "uh-rule", or "analogy".
        """
        letters = word.lower()
        if not letters or len(letters) > 30:
            return None
        seq, (nodes, edges), path_edges = self._decoder.decode(letters)
        if seq is None:
            return None
        units = []
        for gid in seq:
            _, p = parse_graphone(self.model.graphones[gid])
            units.extend(p)
        if not units:
            return None
        # per-segment confidence: forward-backward posteriors over
        # the beam lattice, read off the best path's edges. An edge
        # emitting two phonemes gives both the same posterior — the
        # posterior is of the graphone, and both its segments ride
        # on it. Capped: a guess is never 1.0.
        final_keys = [k for k in nodes if k[0] == len(letters)]
        post = edge_posteriors(nodes, edges, final_keys)
        confidence = []
        for (frm, to, gid) in path_edges:
            p = post.get((frm, to, gid), 0.0)
            _, phon = parse_graphone(self.model.graphones[gid])
            for _ in phon:
                confidence.append(min(p, CONFIDENCE_CAP))
        pred = {
            "segments": segments_of(units),
            "stress": stress_of(units),
            "confidence": confidence,
            "graphones": [self.model.graphones[g] for g in seq],
            "mechanism": "graphone",
        }
        if self.language == "en":
            # Local import: analogy imports align_cost from here.
            from analogy import (FALLBACK_THRESHOLD, mean_confidence,
                                 uh_rule_predict)
            pred = uh_rule_predict(word, pred)
            if (analogy_fallback and analogy_index is not None
                    and pred["mechanism"] == "graphone"
                    and mean_confidence(pred) < FALLBACK_THRESHOLD):
                alt = analogy_index.predict(word)
                if alt is not None:
                    # Analogy has no posterior; carry the graphone
                    # mean as a flat per-segment confidence so
                    # consumers still see "this was a low-
                    # confidence guess", never certainty.
                    alt["confidence"] = (
                        [mean_confidence(pred)]
                        * len(alt["segments"]))
                    alt["graphones"] = pred["graphones"]
                    pred = alt
        return pred


def train_model(pairs, order=6, align_iterations=3, beam=50):
    """Train a model from (word, phoneme-unit list) pairs.

    pairs: list of (word_lower, units). The procedure:
    0. cost-DP alignment of every pair (iteration 0);
    1..align_iterations. re-align under a bigram graphone model
       estimated from the current alignments (hard EM, beam search),
       so context-dependent mappings align consistently; a pair
       that fails to align under one iteration is retried under the
       next, and only pairs failing the final iteration are out;
    then train the order-M NGramModel on the final alignments.

    Returns (NGramModel, n_skipped) — n_skipped is the number of
    pairs excluded from the final model, counted exactly, never
    guessed at. Deterministic: every step is an exact DP or a beam
    search with a fixed tie-break, so the same pairs give the same
    model every run.
    """
    aligned = []  # (word, units, graphone sequence)
    for word, units in pairs:
        seq = align_cost(word, units)
        if seq is not None:
            aligned.append((word, units, [(g, p) for g, p in seq]))
    for _ in range(align_iterations):
        # bigram model from the current alignments
        seqs = [[graphone_key(g, p) for g, p in a]
                for _, _, a in aligned]
        bigram = NGramModel.train(seqs, 2)
        dec = BeamDecoder(bigram, beam=beam)
        new_aligned = []
        for word, units, _ in aligned:
            seq, _, _ = dec.decode(word, target=tuple(units),
                                   lattice=False)
            if seq is None:
                continue
            new_aligned.append((word, units, [
                parse_graphone(bigram.graphones[g]) for g in seq]))
        # pairs that failed this iteration keep their previous
        # alignment (they are retried next round, not dropped).
        failed_words = {(w, tuple(u)) for w, u, _ in aligned} - \
            {(w, tuple(u)) for w, u, _ in new_aligned}
        kept = [x for x in aligned
                if (x[0], tuple(x[1])) in failed_words]
        aligned = new_aligned + kept
    seqs = [[graphone_key(g, p) for g, p in a] for _, _, a in aligned]
    model = NGramModel.train(seqs, order)
    return model, len(pairs) - len(aligned)
