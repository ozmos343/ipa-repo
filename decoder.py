"""Decoder — exact segmentation search (slice 1).

The decoder takes IPA segments (produced by the HAL, never raw user
input) and returns candidates. Its contract is completeness over
relevance:

- decode() returns ALL entries whose normalized pronunciation equals
  the input segments exactly. No frequency, no relevance cut, no
  hidden ranking. If 3,000 entries match, 3,000 come back (or a
  consumer-structured subset — the subsetting is the consumer's job,
  not the decoder's).
- segment_stream() tiles an IPA stream into word sequences: every
  way of cutting the stream into entries, each entry matching its
  slice exactly. Again, all tilings — the decoder does not pick a
  favourite. A stream with no complete tiling returns no
  segmentations, not a best-effort partial one.

The decoder talks to the Store interface only. It knows nothing about
SQLite, adapters, or HAL modules. Ordering of results is deterministic
(word, language, variant) — determinism, not ranking.

The HAL may return several segmentations of one input (a lattice —
see hal.py: the same bare IPA string can be segmented more than one
way, and different adapters segment it differently). The decoder
takes a HalResult or a list of them, tries each segmentation, and
unions the matches, deduped. Completeness means the union, not one
arbitrary segmentation's results.
"""

from store import Store


def _as_list(hal_results):
    """Accept a single HalResult or a list of them; always a list."""
    if isinstance(hal_results, list):
        return hal_results
    return [hal_results]


def decode(store, hal_results, limit=None):
    """Exact decode: all entries whose pronunciation is exactly one
    of the HAL's segmentations. hal_results is a HalResult or a list
    of HalResults (a lattice — see hal.py); results are the union
    across segmentations, deduped by entry, ordered deterministically.
    limit caps how many rows are returned (a delivery concern for the
    caller, not a relevance cut — default None means all)."""
    by_id = {}
    for hal_result in _as_list(hal_results):
        for entry in store.entries_by_phonemes(
                tuple(hal_result.segments)):
            by_id[entry["id"]] = entry
    hits = sorted(by_id.values(),
                  key=lambda e: (e["word"], e["language"], e["variant"]))
    if limit is not None:
        hits = hits[:limit]
    return hits


def segment_stream(store, hal_results, max_results=None):
    """Segment an IPA stream into word sequences.

    Returns a list of segmentations; each segmentation is a list of
    entries that tile the stream exactly, in order. All tilings are
    returned (completeness). hal_results is a HalResult or a list
    (a lattice — see hal.py); tilings are the union across
    segmentations, deduped. max_results caps the count for delivery
    safety on long streams — default None means all tilings.
    """
    all_tilings = []
    seen = set()
    for hal_result in _as_list(hal_results):
        segments = hal_result.segments
        n = len(segments)
        # memo[pos] = list of segmentations of segments[pos:]
        memo = {}

        def tilings(pos):
            if pos == n:
                return [[]]
            if pos in memo:
                return memo[pos]
            out = []
            for end in range(pos + 1, n + 1):
                hits = store.entries_by_phonemes(tuple(segments[pos:end]))
                if not hits:
                    continue
                for rest in tilings(end):
                    for entry in hits:
                        out.append([entry] + rest)
                        if max_results is not None and len(out) >= max_results:
                            memo[pos] = out
                            return out
            memo[pos] = out
            return out

        for tiling in tilings(0):
            key = tuple(e["id"] for e in tiling)
            if key not in seen:
                seen.add(key)
                all_tilings.append(tiling)
                if max_results is not None and len(all_tilings) >= max_results:
                    return all_tilings
    return all_tilings
