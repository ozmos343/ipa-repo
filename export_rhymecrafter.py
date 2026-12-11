#!/usr/bin/env python3
"""Export the English G2P model + analogy index for rhymecrafter.

Rhymecrafter (barback) is a static JS app; its guesser is a JS
port (g2p.js there) of g2p.py + analogy.py. This script writes
the two data files that port lazy-loads on the first unknown
word:

- g2p-model.json — graphone inventory + n-gram counts/totals,
  same key encoding as NGramModel.to_json ("id,id,..." strings),
  plus bos/backoff/confidence-cap constants so the JS port reads
  them from data instead of duplicating magic numbers.
- analogy-index.json — AnalogyIndex.to_json() verbatim.

Usage: python3 export_rhymecrafter.py [out_dir]
Default out_dir: ~/workspace/vercel-apps/rhymecrafter
Building the analogy index from repo.db takes ~1 min.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analogy import FALLBACK_THRESHOLD, AnalogyIndex
from g2p import BACKOFF, BOS, CONFIDENCE_CAP, MODEL_DIR, G2pModel
from train_g2p import load_pairs

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = Path.home() / "workspace/vercel-apps/rhymecrafter"


def main(argv=None):
    out = Path(argv[1]) if argv and len(argv) > 1 else DEFAULT_OUT
    model = G2pModel.load(MODEL_DIR, "en")
    data = {
        "format": "g2p-joint-ngram",
        "provenance": model.provenance,
        "bos": BOS,
        "backoff": BACKOFF,
        "confidenceCap": CONFIDENCE_CAP,
        "fallbackThreshold": FALLBACK_THRESHOLD,
        "ngram": model.model.to_json(),
    }
    (out / "g2p-model.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out / 'g2p-model.json'}")

    pairs, _known = load_pairs(str(HERE / "repo.db"), "en")
    index = AnalogyIndex(pairs)
    (out / "analogy-index.json").write_text(
        json.dumps(index.to_json(), ensure_ascii=False),
        encoding="utf-8")
    print(f"wrote {out / 'analogy-index.json'} "
          f"({len(index.best)} pieces)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
