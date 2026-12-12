"""The saved settings under tests/fixtures/ must point at files that exist.

`conftest.resolve_repo_path` leaves a path that does not exist as it is, so a
moved or deleted dataset would not fail the tests that load these settings.
This check fails first.
"""

import json

import pytest
import toml
from conftest import _REPO_ROOT

FIXTURES = _REPO_ROOT / "tests" / "fixtures"
# Only the committed settings: the tab tests write their runs into
# fixtures/output and fixtures/logs (ignored by git).
SOURCES = [FIXTURES / "config", FIXTURES / "v2"]
# The dataset file the saved settings name lives with the smoke fixtures.
TOML_SOURCES = [*SOURCES, _REPO_ROOT / "tests" / "smoke" / "fixtures"]
# Keys that must name a file or folder in the repo. logging_dir, output_dir and
# train_dir are created by a run and need not exist.
JSON_PATH_KEYS = ("dataset_config", "train_data_dir", "prompts_file")
TOML_PATH_KEYS = ("image_dir", "metadata_file", "conditioning_data_dir")


def _missing(value):
    return value and not (_REPO_ROOT / value).exists()


@pytest.mark.parametrize(
    "path",
    sorted(p for d in SOURCES for p in d.rglob("*.json")),
    ids=lambda p: p.relative_to(FIXTURES).as_posix(),
)
def test_json_fixture_paths_exist(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in JSON_PATH_KEYS if _missing(cfg.get(k))]
    assert not missing, {k: cfg[k] for k in missing}


@pytest.mark.parametrize(
    "path",
    sorted(p for d in TOML_SOURCES for p in d.rglob("*.toml")),
    ids=lambda p: p.relative_to(_REPO_ROOT).as_posix(),
)
def test_toml_fixture_paths_exist(path):
    cfg = toml.loads(path.read_text(encoding="utf-8"))
    subsets = [s for d in cfg.get("datasets", []) for s in d.get("subsets", [])]
    missing = [s[k] for s in subsets for k in TOML_PATH_KEYS if _missing(s.get(k))]
    assert not missing, missing
