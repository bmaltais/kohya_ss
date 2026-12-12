"""Reference inputs for the field generators and the field tests.

``gap-analysis-<tab>.md`` (per-architecture port/defect/gap-candidate table
against the sd-scripts parsers) drives ``scripts/gen_*_fields.py`` and
``tests/test_v2_*_fields.py``. ``arch-matrix-<tab>.md`` records which
architectures each tab supports and how each v1 field maps to a TOML key.
The gap analyses track the pinned sd-scripts (v0.13.1):
``tests/test_v2_sdscripts_drift.py`` fails when a parser gains or loses an arg,
and ``scripts/sync_gap_reference.py`` adds the missing rows. The arch matrices
inventory what v1's GUI emits, so they change only with v1.
"""

import os

REFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))


def gap_analysis_path(tab: str) -> str:
    """Path of ``gap-analysis-<tab>.md`` (tab: lora, finetune, leco, ...)."""
    return os.path.join(REFERENCE_DIR, f"gap-analysis-{tab}.md")
