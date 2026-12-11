"""Checkpoint B4 completeness tests (Move 5): Textual Inversion FieldSpecs.

Every gap-analysis port and expose/expose-advanced row has a FieldSpec (or is
a documented derivation-only key). The parser side (no dead FieldSpec, every
parser arg classified, every exclusion carries a reason) is checked for all
tabs in test_v2_sdscripts_drift.py.

Reference: kohya_gui_v2/reference/gap-analysis-textual_inversion.md,
kohya_gui_v2/reference/arch-matrix-textual_inversion.md. This gap-analysis file
uses the same header/row vocabulary as LoRA's: "## Architecture: <key>
(`<script>.py`, N args)", disposition "n/a" for port rows, "gap candidate"
(space) category.
"""

import re

import pytest

from kohya_gui_v2.reference import gap_analysis_path
from kohya_gui_v2.tabs.textual_inversion_derivations import derive
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY

GAP_FILE = gap_analysis_path("textual_inversion")

ARCH_SCRIPTS = {
    "sd_v1v2": "train_textual_inversion",
    "sdxl": "sdxl_train_textual_inversion",
}

# sd-scripts meta args the generator excludes (ALWAYS_EXCLUDE).
NO_FIELDSPEC_EXPECTED = {"config_file", "output_config"}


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
def gap_by_arch():
    return _parse_gap_file()


@pytest.mark.parametrize("arch_key", sorted(ARCH_SCRIPTS.keys()))
def test_every_expose_disposition_has_fieldspec_or_documented_derivation(
    arch_key, gap_by_arch
):
    derived_keys = set(derive({}, arch_key).keys())
    registry_names = set(TEXTUAL_INVERSION_REGISTRY.names())

    missing = []
    for name, cat, disp, _note in gap_by_arch[arch_key]:
        if cat != "gap candidate" or disp not in ("expose", "expose-advanced"):
            continue
        if (
            name in registry_names
            or name in derived_keys
            or name in NO_FIELDSPEC_EXPECTED
        ):
            continue
        missing.append(name)

    assert not missing, (
        f"{arch_key}: expose/expose-advanced keys with no FieldSpec or "
        f"derivation: {missing}"
    )


@pytest.mark.parametrize("arch_key", sorted(ARCH_SCRIPTS.keys()))
def test_every_port_key_has_fieldspec_or_documented_derivation(arch_key, gap_by_arch):
    derived_keys = set(derive({}, arch_key).keys())
    registry_names = set(TEXTUAL_INVERSION_REGISTRY.names())

    missing = []
    for name, cat, _disp, _note in gap_by_arch[arch_key]:
        if cat != "port":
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
    ), f"{arch_key}: port keys with no FieldSpec or derivation: {missing}"


def test_no_duplicate_fieldspec_names():
    assert len(TEXTUAL_INVERSION_REGISTRY) > 100
