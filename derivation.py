"""Derivation reconstruction (storage slimming).

The derivation trail is NOT stored per entry. It is a pure function
of (adapter, adapter version, verbatim form): the same adapter
applied to the same source transcription always produces the same
steps. So the rule set lives once per (source, adapter version) in
the derivation_patterns table, and a per-entry derivation is
reconstructed on read — only where a full record is needed (CLI
lookup). The decode path never touches it.

Reconstruction must produce exactly what the adapters used to
store: the same dict shape, the same steps, so lookup output is
unchanged.

Versioning caveat: reconstruction runs the CURRENT adapter code for
the recorded normalization name. If a future adapter version
changes the rules, add a versioned branch here keyed on
pattern["adapter_version"] — the pattern row is the version anchor,
and old entries keep pointing at their own pattern row.
"""

import json

import adapter_cmudict
import adapter_german


def reconstruct(pattern, verbatim):
    """Rebuild an entry's derivation dict from its pattern row and
    verbatim form. pattern is a dict-like row from
    derivation_patterns (adapter, adapter_version,
    source_convention, normalization, rules_json). Returns the same
    dict the adapter's derivation_for() produced at import time."""
    normalization = pattern["normalization"]
    if normalization == "arpabet_to_ipa":
        # The ARPAbet -> IPA map is data stored in the pattern row;
        # apply the recorded map, not whatever the module-level map
        # happens to be today.
        table = {base: (vals[0], vals[1])
                 for base, vals in json.loads(pattern["rules_json"]).items()}
        tokens = verbatim.split()
        phonemes, _stress = adapter_cmudict.arpabet_to_ipa(tokens, table)
        return adapter_cmudict.derivation_for(tokens, phonemes)
    if normalization == "wiktionary_ipa_to_segments":
        # The German scanner rules are procedural code; re-run the
        # scanner on the verbatim form.
        _phonemes, _stress, steps = adapter_german.scan_ipa(verbatim)
        return adapter_german.derivation_for(verbatim, steps)
    raise ValueError(f"unknown derivation normalization: {normalization!r}")
