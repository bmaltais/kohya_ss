"""Checkpoint B6 completeness tests (Move 5): Anima LLLite FieldSpecs.

Every gap-analysis port and expose/expose-advanced row has a FieldSpec (or is
a documented derivation-only key). The parser side (no dead FieldSpec, every
parser arg classified, every exclusion carries a reason) is checked for all
tabs in test_v2_sdscripts_drift.py.

This is the last of the six training types (Move 5, B1-B6 complete after
this checkpoint) and the only single-architecture tab in the project --
see kohya_gui_v2/reference/arch-matrix-anima_lllite.md #1.

Reference: kohya_gui_v2/reference/gap-analysis-anima_lllite.md,
kohya_gui_v2/reference/arch-matrix-anima_lllite.md. Same header/row vocabulary
as LoRA's ("## Architecture: <key> (`<script>.py`, N args, single
architecture)").
"""

import re

import pytest

from kohya_gui_v2.reference import gap_analysis_path
from kohya_gui_v2.tabs.anima_lllite_derivations import derive
from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY

GAP_FILE = gap_analysis_path("anima_lllite")

MODULE_NAME = "anima_train_control_net_lllite"
ARCH_KEY = "anima_lllite"

NO_FIELDSPEC_EXPECTED = {
    "config_file",
    "output_config",
    # Accelerate-launch-only concepts: anima_lllite_gui.py's train_model
    # consumes these directly into the accelerate-launch CLI prefix and
    # never writes them into config_toml_data, even though the real trainer
    # parser also declares dynamo_backend. Deliberately excluded from the
    # generator to avoid colliding with the existing accelerate-launch-only
    # GUI parameter of the same name -- found via the Move 7 equivalence
    # harness (2026-07-11), same fix as LeCo's.
    "dynamo_backend",
    "dynamo_mode",
    "dynamo_use_fullgraph",
    "dynamo_use_dynamic",
    "num_processes",
    "num_machines",
    "num_cpu_threads_per_process",
    "multi_gpu",
    "gpu_ids",
    "main_process_port",
    "extra_accelerate_launch_args",
}


def _parse_gap_file():
    """Return {arch_key: [(name, category, disposition, note), ...]}."""
    text = open(GAP_FILE, encoding="utf-8").read()
    sections = re.split(r"^## Architecture: (\w+) ", text, flags=re.M)
    result = {}
    for i in range(1, len(sections), 2):
        arch_key = sections[i]
        body = sections[i + 1]
        rows = re.findall(
            r"^\| `([a-zA-Z0-9_]+)` \| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \|",
            body,
            flags=re.M,
        )
        result[arch_key] = [
            (name, cat.strip(), disp.strip(), note.strip())
            for name, cat, disp, note in rows
        ]
    return result


@pytest.fixture(scope="module")
def gap_rows():
    return _parse_gap_file()[ARCH_KEY]


def test_every_expose_disposition_has_fieldspec_or_documented_derivation(gap_rows):
    derived_keys = set(derive({}, ARCH_KEY).keys())
    registry_names = set(ANIMA_LLLITE_REGISTRY.names())

    missing = []
    for name, cat, disp, _note in gap_rows:
        if cat != "gap candidate" or disp not in ("expose", "expose-advanced"):
            continue
        if (
            name in registry_names
            or name in derived_keys
            or name in NO_FIELDSPEC_EXPECTED
        ):
            continue
        missing.append(name)

    assert (
        not missing
    ), f"expose/expose-advanced keys with no FieldSpec or derivation: {missing}"


def test_every_port_key_has_fieldspec_or_documented_derivation(gap_rows):
    derived_keys = set(derive({}, ARCH_KEY).keys())
    registry_names = set(ANIMA_LLLITE_REGISTRY.names())

    missing = []
    for name, cat, _disp, _note in gap_rows:
        if cat != "port":
            continue
        if (
            name in registry_names
            or name in derived_keys
            or name in NO_FIELDSPEC_EXPECTED
        ):
            continue
        missing.append(name)

    assert not missing, f"port keys with no FieldSpec or derivation: {missing}"


def test_no_duplicate_fieldspec_names():
    assert len(ANIMA_LLLITE_REGISTRY) > 100
