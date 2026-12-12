"""GH #3666: converting to LCM with the output path equal to the input renames the
output to `<name>_lcm<ext>` instead of overwriting (or crashing on) the source."""

import os
from unittest.mock import patch

import pytest

from kohya_gui import convert_lcm_gui


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.safetensors"
    path.write_bytes(b"")
    return path


def _convert(name, model_path, model_type="SD15"):
    with patch.object(convert_lcm_gui.subprocess, "run") as run:
        convert_lcm_gui.convert_lcm(name, str(model_path), 1.0, model_type)
    cmd = run.call_args[0][0]
    return cmd[cmd.index("--model") + 1], cmd[cmd.index("--name") + 1], cmd


def test_same_path_is_renamed_with_an_lcm_suffix(model):
    source, name, _ = _convert(str(model), model)
    assert source == str(model)
    assert name == str(model.with_name("m_lcm.safetensors"))


def test_same_path_spelled_differently_is_still_detected(model, tmp_path):
    spelled = os.path.join(str(tmp_path), ".", "m.safetensors")
    _, name, _ = _convert(spelled, model)
    assert os.path.normpath(name) == str(model.with_name("m_lcm.safetensors"))


def test_bare_filename_goes_next_to_the_model(model):
    _, name, _ = _convert("out.safetensors", model)
    assert name == str(model.with_name("out.safetensors"))


def test_bare_filename_equal_to_the_model_name_is_renamed(model):
    _, name, _ = _convert("m.safetensors", model)
    assert name == str(model.with_name("m_lcm.safetensors"))


def test_directory_gets_the_default_name(model, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _, name, _ = _convert(str(out_dir), model)
    assert name == str(out_dir / "lcm.safetensors")


def test_a_different_output_path_is_kept(model, tmp_path):
    target = str(tmp_path / "other" / "x.safetensors")
    _, name, _ = _convert(target, model)
    assert name == target


def test_missing_source_runs_nothing(tmp_path):
    with patch.object(convert_lcm_gui.subprocess, "run") as run:
        convert_lcm_gui.convert_lcm(
            "x.safetensors", str(tmp_path / "no.pt"), 1.0, "SD15"
        )
    run.assert_not_called()
