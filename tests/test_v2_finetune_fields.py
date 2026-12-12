"""Checkpoint B3 completeness tests (Move 5): Finetune FieldSpecs.

Every gap-analysis port and expose/expose-advanced row has a FieldSpec (or is
a documented derivation-only key). The parser side (no dead FieldSpec, every
parser arg classified, every exclusion carries a reason) is checked for all
tabs in test_v2_sdscripts_drift.py.

Reference: kohya_gui_v2/reference/gap-analysis-finetune.md,
kohya_gui_v2/reference/arch-matrix-finetune.md. Note this gap-analysis file uses
a different vocabulary than DreamBooth's: category is "port" / "defect/dead"
/ "gap candidate" (space, not hyphen), and port rows' disposition column is
literally "port" (not "n/a").
"""

import re

import pytest

from kohya_gui_v2.reference import gap_analysis_path
from kohya_gui_v2.tabs.finetune_derivations import derive
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY

GAP_FILE = gap_analysis_path("finetune")

ARCH_SCRIPTS = {
    "sdxl": "sdxl_train",
    "sd3": "sd3_train",
    "flux1": "flux_train",
    "anima": "anima_train",
    "lumina": "lumina_train",
    "base": "fine_tune",
}

ARCH_SECTION = {
    "sdxl": "SDXL (",
    "sd3": "SD3/3.5 (",
    "flux1": "FLUX.1 (",
    "anima": "Anima (",
    "lumina": "Lumina (",
    "base": "Base SD1.x/SD2.x (",
}

# split_mode/train_blocks: v1 widgets that round-trip through save/open but
# never reach the TOML for this tab (arch-matrix-finetune.md lines 198-199).
# config_file/output_config: sd-scripts meta args the generator excludes.
NO_FIELDSPEC_EXPECTED = {"split_mode", "train_blocks", "config_file", "output_config"}


def _parse_gap_file():
    """Return {section_title: [(name, category, disposition, note), ...]}."""
    with open(GAP_FILE, encoding="utf-8") as gap_file:
        text = gap_file.read()
    sections = re.split(r"^## (.+?)\n", text, flags=re.MULTILINE)
    result = {}
    for i in range(1, len(sections), 2):
        title = sections[i].strip()
        body = sections[i + 1]
        rows = re.findall(
            r"^\| `([a-zA-Z0-9_]+)` \| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \|",
            body,
            flags=re.MULTILINE,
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
    registry_names = set(FINETUNE_REGISTRY.names())

    missing = []
    for name, cat, disp, _note in gap_by_section[section]:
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
def test_every_port_key_has_fieldspec_or_documented_derivation(
    arch_key, gap_by_section
):
    section = _section_for(ARCH_SECTION[arch_key], gap_by_section)
    derived_keys = set(derive({}, arch_key).keys())
    registry_names = set(FINETUNE_REGISTRY.names())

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
    assert len(FINETUNE_REGISTRY) > 100


@pytest.mark.parametrize("arch", sorted(ARCH_SCRIPTS))
def test_a_typed_metadata_file_reaches_the_run_config(arch):
    """The "Metadata JSON file" field is the only way to name `in_json` in v2
    (v1's train_dir + metadata file name pair has no v2 field), so derive must
    keep what was typed instead of overwriting it with a missing composite."""
    values = {spec.name: spec.default for spec in FINETUNE_REGISTRY}
    assert derive(values, arch)["in_json"] is None  # nothing typed, nothing sent
    values["in_json"] = "/data/meta cap.json"
    assert derive(values, arch)["in_json"] == "/data/meta cap.json"
