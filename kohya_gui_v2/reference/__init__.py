"""Reference inputs for the field generators and the field tests.

``gap-analysis-<tab>.md`` (per-architecture port/defect/gap-candidate table
against the sd-scripts parsers) drives ``scripts/gen_*_fields.py`` and
``tests/test_v2_*_fields.py``. ``arch-matrix-<tab>.md`` records which
architectures each tab supports and how each v1 field maps to a TOML key.
Snapshot taken against sd-scripts v0.11.1; refreshing it for v0.13.1 is a
separate step.
"""

import os

REFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))


def gap_analysis_path(tab: str) -> str:
    """Path of ``gap-analysis-<tab>.md`` (tab: lora, finetune, leco, ...)."""
    return os.path.join(REFERENCE_DIR, f"gap-analysis-{tab}.md")
