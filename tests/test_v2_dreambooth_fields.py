"""Checkpoint B2 completeness tests (Move 5): DreamBooth FieldSpecs.

Every gap-analysis port and expose/expose-advanced row has a FieldSpec (or is
a documented derivation-only key). The parser side (no dead FieldSpec, every
parser arg classified, every exclusion carries a reason) is checked for all
tabs in test_v2_sdscripts_drift.py.

Reference: kohya_gui_v2/reference/gap-analysis-dreambooth.md,
kohya_gui_v2/reference/arch-matrix-dreambooth.md.
"""

import re

import pytest

from kohya_gui_v2.reference import gap_analysis_path
from kohya_gui_v2.tabs.dreambooth_derivations import derive
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY

GAP_FILE = gap_analysis_path("dreambooth")

ARCH_SCRIPTS = {
    "sd15": "train_db",
    "sd2": "train_db",
    "sdxl": "sdxl_train",
    "sd3": "sd3_train",
    "flux1": "flux_train",
}

ARCH_SECTION = {
    "sd15": "SD1.x/2.x (default)",
    "sd2": "SD1.x/2.x (default)",
    "sdxl": "SDXL",
    "sd3": "SD3/3.5",
    "flux1": "FLUX.1",
}

# Keys that are intentionally FieldSpec-free: architecture-dead widgets
# (never emitted for this tab, matrix-confirmed) or accelerate-launch/meta
# args excluded mechanically by the generator.
NO_FIELDSPEC_EXPECTED = {"split_mode", "train_blocks", "config_file", "output_config"}


def _parse_gap_file():
    """Return {section_title: [(name, category, disposition, note), ...]}."""
    text = open(GAP_FILE, encoding="utf-8").read()
    sections = re.split(r"^## (.+?)\n", text, flags=re.M)
    result = {}
    for i in range(1, len(sections), 2):
        title = sections[i].strip()
        body = sections[i + 1]
        rows = re.findall(
            r"^\| `([a-zA-Z0-9_]+)` \| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \|",
            body,
            flags=re.M,
        )
        result[title] = [
            (name, cat.strip(), disp.strip(), note.strip())
            for name, cat, disp, note in rows
        ]
    return result


@pytest.fixture(scope="module")
def gap_by_section():
    return _parse_gap_file()


def _section_for(prefix, gap_by_section):
    for title in gap_by_section:
        if title.startswith(prefix):
            return title
    raise KeyError(prefix)


@pytest.mark.parametrize("arch_key", sorted(ARCH_SCRIPTS.keys()))
def test_every_expose_disposition_has_fieldspec_or_documented_derivation(
    arch_key, gap_by_section
):
    section = _section_for(ARCH_SECTION[arch_key], gap_by_section)
    derived_keys = set(derive({}, arch_key).keys())
    registry_names = set(DREAMBOOTH_REGISTRY.names())

    missing = []
    for name, cat, disp, _note in gap_by_section[section]:
        if cat != "gap-candidate" or disp not in ("expose", "expose-advanced"):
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
def test_every_port_key_has_fieldspec_or_documented_derivation(
    arch_key, gap_by_section
):
    section = _section_for(ARCH_SECTION[arch_key], gap_by_section)
    derived_keys = set(derive({}, arch_key).keys())
    registry_names = set(DREAMBOOTH_REGISTRY.names())

    missing = []
    for name, cat, _disp, _note in gap_by_section[section]:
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
    # FieldRegistry construction already raises on duplicates; this asserts
    # the registry loaded at all and is non-trivially sized.
    assert len(DREAMBOOTH_REGISTRY) > 100
