"""LoRA post-hoc EMA tab: the command it builds is accepted by the script's own
argument parser, bad input stops before launch, and a real run gives the EMA."""

import argparse
import os
import runpy
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from kohya_gui import lora_post_hoc_ema_gui as tab
from kohya_gui.class_tool_runner import ToolRunner


class _Parsed(Exception):
    pass


def parse_with_script_parser(cmd):
    """Run the script up to its ``parse_args`` and return the namespace."""
    seen = {}
    real_parse_args = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        seen["args"] = real_parse_args(self, args, namespace)
        raise _Parsed

    sd_scripts = os.path.join(tab.scriptdir, "sd-scripts")
    with (
        patch.object(argparse.ArgumentParser, "parse_args", capture),
        patch.object(sys, "argv", cmd[1:]),
        patch.object(sys, "path", [sd_scripts] + sys.path),
    ):
        with pytest.raises(_Parsed):
            runpy.run_path(cmd[1], run_name="__main__")
    return seen["args"]


def test_beta_command_is_accepted_by_the_script_parser():
    cmd = tab.build_command(
        ["a.safetensors", "b c.safetensors"], "o", True, 0.9, 0.8, None
    )
    args = parse_with_script_parser(cmd)
    assert args.path == ["a.safetensors", "b c.safetensors"]
    assert (args.output_file, args.no_sort) == ("o", True)
    assert (args.beta, args.beta2, args.sigma_rel) == (0.9, 0.8, None)


def test_sigma_rel_replaces_beta_in_the_command():
    cmd = tab.build_command(["a", "b"], "o", False, 0.9, 0.8, 0.2)
    args = parse_with_script_parser(cmd)
    assert (args.sigma_rel, args.beta, args.beta2, args.no_sort) == (
        0.2,
        0.95,
        None,
        False,
    )


def make_lora(path, value, mtime=None, metadata=None, dtype=torch.float32):
    save_file(
        {
            "lora_unet_x.lora_down.weight": torch.full((2, 3), value, dtype=dtype),
            "lora_unet_x.lora_up.weight": torch.full((3, 2), value * 2, dtype=dtype),
            "lora_unet_x.alpha": torch.tensor(4.0),
        },
        str(path),
        metadata=metadata,
    )
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return str(path)


def test_expand_paths_handles_lines_blanks_duplicates_and_patterns(tmp_path):
    a = make_lora(tmp_path / "r-1.safetensors", 1.0)
    b = make_lora(tmp_path / "r-2.safetensors", 2.0)
    text = f'\n  "{b}"\n{tmp_path}/r-*.safetensors\n{a}\n'
    assert tab.expand_paths(text) == [b, a]


def test_expand_paths_keeps_an_existing_name_with_glob_characters(tmp_path):
    a = make_lora(tmp_path / "epoch[1].safetensors", 1.0)
    b = make_lora(tmp_path / "epoch2.safetensors", 2.0)
    assert tab.expand_paths(f"{a}\n{b}") == [a, b]


def test_a_pattern_matching_nothing_refuses_the_run(tmp_path):
    a = make_lora(tmp_path / "a.safetensors", 1.0)
    b = make_lora(tmp_path / "b.safetensors", 2.0)
    pattern = str(tmp_path / "missing-*.safetensors")
    paths = tab.expand_paths(f"{a}\n{b}\n{pattern}")
    assert paths == [a, b, pattern]
    assert pattern in tab.check_inputs(paths, str(tmp_path / "o"), 0.95, None, None)
    assert not run_tab(f"{a}\n{b}\n{pattern}").called


def test_default_destination_is_beside_the_newest_checkpoint(tmp_path):
    old = make_lora(tmp_path / "old.safetensors", 1.0, mtime=1000)
    new = make_lora(tmp_path / "new.v2.safetensors", 1.0, mtime=2000)
    assert tab.default_destination([new, old], False) == str(
        tmp_path / "new.v2_ema.safetensors"
    )
    assert tab.default_destination([new, old], True) == str(
        tmp_path / "old_ema.safetensors"
    )


def test_check_inputs(tmp_path):
    a = make_lora(tmp_path / "a.safetensors", 1.0)
    b = make_lora(tmp_path / "b.safetensors", 2.0)
    out = str(tmp_path / "o.safetensors")
    assert tab.check_inputs([a, b], out, 0.95, None, None) is None
    assert tab.check_inputs([a, b], out, None, None, 0.2) is None
    assert "list" in tab.check_inputs([], out, 0.95, None, None)
    assert "at least two" in tab.check_inputs([a], out, 0.95, None, None)
    assert "overwrite" in tab.check_inputs([a, b], b, 0.95, None, None)
    assert "overwrite" in tab.check_inputs(
        [a, b], str(tmp_path / "." / "a.safetensors"), 0.95, None, None
    )
    assert "Not a file" in tab.check_inputs(
        [a, str(tmp_path / "x.safetensors")], out, 0.95, None, None
    )
    (tmp_path / "w.pt").write_bytes(b"")
    assert ".safetensors" in tab.check_inputs(
        [a, str(tmp_path / "w.pt")], out, 0.95, None, None
    )
    (tmp_path / "bad.safetensors").write_bytes(b"not safetensors")
    assert "Cannot read" in tab.check_inputs(
        [a, str(tmp_path / "bad.safetensors")], out, 0.95, None, None
    )
    assert "beta must" in tab.check_inputs([a, b], out, 1.5, None, None)
    assert "beta2 must" in tab.check_inputs([a, b], out, 0.9, -0.1, None)
    assert "sigma_rel" in tab.check_inputs([a, b], out, 0.9, None, 0)
    assert "beta" in tab.check_inputs([a, b], out, None, None, None)


def run_tab(files, dst="", no_sort=False, beta=0.95, beta2=None, sigma_rel=None):
    with patch.object(ToolRunner, "run", return_value=0) as run:
        tab.merge_lora_post_hoc_ema(files, dst, no_sort, beta, beta2, sigma_rel)
    return run


def test_merge_defaults_the_output_and_runs_once(tmp_path):
    a = make_lora(tmp_path / "a.safetensors", 1.0, mtime=1000)
    b = make_lora(tmp_path / "b.safetensors", 2.0, mtime=2000)
    run = run_tab(f"{a}\n{b}")
    cmd = run.call_args[0][0]
    assert cmd[2:4] == [a, b]
    assert cmd[cmd.index("--output_file") + 1] == str(tmp_path / "b_ema.safetensors")


def test_merge_adds_the_extension_and_refuses_to_overwrite_an_input(tmp_path):
    a = make_lora(tmp_path / "a.safetensors", 1.0)
    b = make_lora(tmp_path / "b.safetensors", 2.0)
    cmd = run_tab(f"{a}\n{b}", str(tmp_path / "out")).call_args[0][0]
    assert cmd[cmd.index("--output_file") + 1] == str(tmp_path / "out.safetensors")
    assert not run_tab(f"{a}\n{b}", a).called
    assert not run_tab(a).called  # one file


def test_real_run_gives_the_hand_computed_ema(tmp_path):
    """Run the real script through the tab and ToolRunner, compare with numpy."""
    values = [1.0, 2.0, 4.0, 8.0]
    meta = {"ss_note": "last", "sshs_model_hash": "stale"}
    files = [
        make_lora(
            tmp_path / f"r-{i}.safetensors",
            v,
            mtime=1000 + i,
            metadata=meta if i == 3 else None,
        )
        for i, v in enumerate(values)
    ]
    # listed out of order: the script sorts by modification time
    shuffled = [files[2], files[0], files[3], files[1]]
    out = tmp_path / "ema.safetensors"
    tab.merge_lora_post_hoc_ema("\n".join(shuffled), str(out), False, 0.9, 0.5, None)

    assert out.is_file()
    # betas run linearly from 0.9 (second file) to 0.5 (last file)
    betas = [0.9, 0.7, 0.5]
    expected = values[0]
    for beta, value in zip(betas, values[1:]):
        expected = expected * beta + value * (1 - beta)
    merged = load_file(str(out))
    down = merged["lora_unet_x.lora_down.weight"]
    assert down.dtype == torch.float32
    assert torch.allclose(down, torch.full((2, 3), expected))
    assert torch.allclose(
        merged["lora_unet_x.lora_up.weight"], torch.full((3, 2), expected * 2)
    )
    assert merged["lora_unet_x.alpha"].item() == 4.0
    with safe_open(str(out), framework="pt") as f:
        assert f.metadata()["ss_note"] == "last"
        assert f.metadata()["sshs_model_hash"] != "stale"
    for path in files:
        assert os.path.isfile(path)


def test_real_run_no_sort_and_sigma_rel(tmp_path):
    values = [1.0, 2.0, 4.0]
    # modification times run against the listed order
    files = [
        make_lora(tmp_path / f"s-{i}.safetensors", v, mtime=3000 - i)
        for i, v in enumerate(values)
    ]
    out = tmp_path / "ema_nosort.safetensors"
    tab.merge_lora_post_hoc_ema("\n".join(files), str(out), True, 0.5, None, None)
    expected = (values[0] * 0.5 + values[1] * 0.5) * 0.5 + values[2] * 0.5
    got = load_file(str(out))["lora_unet_x.lora_down.weight"]
    assert torch.allclose(got, torch.full((2, 3), expected))

    out2 = tmp_path / "ema_sigma.safetensors"
    tab.merge_lora_post_hoc_ema("\n".join(files), str(out2), True, 0.5, None, 0.2)
    # sigma_rel: beta_t = (1 - 1/t) ** (gamma + 1), t = 1 gives beta 0
    import numpy as np

    t = 0.2**-2
    roots = np.roots([1, 7, 16 - t, 12 - t])
    gamma = roots[np.isreal(roots) & (roots.real >= 0)].real.max()
    state = values[0]
    for i, value in enumerate(values[1:]):
        beta = (1 - 1 / (i + 1)) ** (gamma + 1)
        state = state * beta + value * (1 - beta)
    got = load_file(str(out2))["lora_unet_x.lora_down.weight"]
    assert torch.allclose(got, torch.full((2, 3), state), atol=1e-6)


def test_add_file_appends_one_path_per_line():
    assert tab.add_file("", "/a.safetensors") == "/a.safetensors"
    assert tab.add_file("/a.safetensors\n", "/b.safetensors") == (
        "/a.safetensors\n/b.safetensors"
    )
    assert tab.add_file("/a.safetensors", "") == "/a.safetensors"
    assert tab.add_file("/a.safetensors", "/a.safetensors") == "/a.safetensors"
