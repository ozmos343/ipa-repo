#!/usr/bin/env python3
"""Tests for analogy.py + the shipped -uh rule / fallback wiring.

Shipped Dec 11, 2026 per ANALOGY-EVAL.md. Contract:

1. -uh rule: unknown consonant+"uh" words get rime /ʌ/ with the
   graphone onset kept (wuh/cuh/pluh/buh/guh/muh/nuh/tuh/yuh/bruh);
   mechanism tagged "uh-rule".
2. Non-matching words are untouched by the rule (suhh/bruhh
   elongated spellings included — extension not measured, not
   shipped).
3. Confidence fallback is flag-gated: off by default; on, a
   low-confidence guess (shawty, mean conf ~0.31) is replaced by
   analogy; a confident guess (finna) and a uh-rule guess (wuh)
   are not.
4. AnalogyIndex serialization round-trips (rhymecrafter ships the
   serialized index).
5. Analogy segmentation is position-aware: final "uh" copies
   /ʌ/, not medial /u/+/h/.

Usage: python3 test_analogy.py
Exit code 0 only if every check passes. Building the full index
from repo.db takes ~1 min; the synthetic-index checks run first.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analogy import AnalogyIndex, mean_confidence, uh_rule_predict
from g2p import MODEL_DIR, G2pModel

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name
          + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def main():
    model = G2pModel.load(MODEL_DIR, "en")

    # 1. -uh family.
    expected = {
        "wuh": ["w", "ʌ"], "cuh": ["k", "ʌ"],
        "pluh": ["p", "l", "ʌ"], "buh": ["b", "ʌ"],
        "guh": ["ɡ", "ʌ"], "muh": ["m", "ʌ"],
        "nuh": ["n", "ʌ"], "tuh": ["t", "ʌ"],
        "yuh": ["j", "ʌ"], "bruh": ["b", "ɹ", "ʌ"],
    }
    for word, segs in expected.items():
        p = model.predict(word)
        check(f"uh-rule {word} -> /{' '.join(segs)}/",
              p["segments"] == segs
              and p["mechanism"] == "uh-rule",
              f"got {p['segments']} via {p['mechanism']}")
        check(f"uh-rule {word} stress/confidence aligned",
              len(p["stress"]) == len(segs)
              and len(p["confidence"]) == len(segs)
              and p["stress"][-1] == "1")

    # 2. Rule does not touch non-matching words.
    for word in ("suhh", "bruhh", "finna", "yeet"):
        p = model.predict(word)
        check(f"no uh-rule for {word}",
              p["mechanism"] == "graphone", p["mechanism"])
    check("uh_rule_predict passes None through",
          uh_rule_predict("wuh", None) is None)

    # 5. Position-aware analogy on a synthetic lexicon: final
    # "uh" is /ʌ/ (duh/huh), medial "uh" is /u h/ (muhammad-ish).
    pairs = [
        ("duh", ["d", "ʌ1"]),
        ("huh", ["h", "ʌ1"]),
        ("suh", ["s", "ʌ1"]),
        ("muhammad", ["m", "u1", "h", "æ1", "m", "æ1", "d"]),
        ("cat", ["k", "æ1", "t"]),
    ]
    idx = AnalogyIndex(pairs)
    p = idx.predict("wuh")
    check("analogy final uh -> /ʌ/ (position-aware)",
          p is not None and p["segments"][-1] == "ʌ",
          str(p and p["segments"]))

    # 4. Serialization round-trip.
    idx2 = AnalogyIndex.from_json(idx.to_json())
    check("analogy index round-trips",
          idx2.best == idx.best
          and idx2.best_count == idx.best_count
          and idx2.predict("wuh") == idx.predict("wuh"))

    # 3. Fallback flag behavior against the full index.
    from train_g2p import load_pairs
    pairs, _known = load_pairs(
        str(Path(__file__).resolve().parent / "repo.db"), "en")
    full = AnalogyIndex(pairs)

    off = model.predict("shawty")
    check("fallback off by default (shawty stays graphone)",
          off["mechanism"] == "graphone"
          and mean_confidence(off) < 0.5,
          f"{off['mechanism']} conf {mean_confidence(off):.3f}")
    on = model.predict("shawty", analogy_fallback=True,
                       analogy_index=full)
    check("fallback on: shawty -> analogy /ʃ ɔ t i/",
          on["mechanism"] == "analogy"
          and on["segments"] == ["ʃ", "ɔ", "t", "i"],
          f"{on['segments']} via {on['mechanism']}")
    check("fallback confidence carried, never certain",
          len(on["confidence"]) == len(on["segments"])
          and all(c < 0.5 for c in on["confidence"]))
    finna = model.predict("finna", analogy_fallback=True,
                          analogy_index=full)
    check("confident guess untouched by fallback (finna)",
          finna["mechanism"] == "graphone", finna["mechanism"])
    wuh = model.predict("wuh", analogy_fallback=True,
                        analogy_index=full)
    check("uh-rule guess untouched by fallback (wuh)",
          wuh["mechanism"] == "uh-rule"
          and wuh["segments"] == ["w", "ʌ"], wuh["mechanism"])

    print("ALL PASS" if not FAILURES
          else f"{len(FAILURES)} FAILURES: {FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
