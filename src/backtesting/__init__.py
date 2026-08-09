"""Quarantined package. Full code lives under ``legacy/backtesting/``.

Default equity-research-agent install does not include the autoresearch/torch
stack. Import raises so call sites must soft-fail or opt into legacy.
"""

raise ImportError(
    "src.backtesting is quarantined. Full tree: legacy/backtesting/. "
    "Not part of the default agent surface (see legacy/README.md)."
)
