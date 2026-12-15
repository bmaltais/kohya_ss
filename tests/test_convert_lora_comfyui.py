"""Convert LoRA to ComfyUI tab: the command it builds is accepted by the target
converter's own argument parser, and bad input stops before launch."""

import argparse
import os
import runpy
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from kohya_gui import convert_lora_comfyui_gui as tab
from kohya_gui.class_tool_runner import ToolRunner


class _Parsed(Exception):
    pass


def parse_with_script_parser(cmd):
    """Run the converter script up to its ``parse_args`` and return the namespace."""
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


@pytest.mark.parametrize("conversion", list(tab.CONVERSIONS))
def test_command_is_accepted_by_the_script_parser(conversion):
    args = parse_with_script_parser(
        tab.build_command(conversion, "in.safetensors", "out.safetensors")
    )
    assert (args.src_path, args.dst_path) == ("in.safetensors", "out.safetensors")
    if "ai-toolkit" in conversion:
        sd_scripts_first = conversion.startswith("FLUX: sd-scripts")
        assert (args.src, args.dst) == (
            ("sd-scripts", "ai-toolkit")
            if sd_scripts_first
            else ("ai-toolkit", "sd-scripts")
        )
    else:
        assert args.reverse == ("back" in conversion)


def test_paths_with_spaces_stay_single_arguments():
    cmd = tab.build_command(
        tab.DEFAULT_CONVERSION, "my lora.safetensors", "out dir/x.safetensors"
    )
    assert cmd[-2:] == ["my lora.safetensors", "out dir/x.safetensors"]


def test_default_destination_is_a_sibling_named_after_the_conversion():
    assert tab.default_destination(
        "/a/b/lora.v2.safetensors", "Anima: sd-scripts to ComfyUI"
    ) == ("/a/b/lora.v2_comfy.safetensors")
    assert tab.default_destination(
        "/a/lora.safetensors", "Anima: ComfyUI back to sd-scripts"
    ).endswith("lora_sd-scripts.safetensors")


def make_lora(path, keys):
    save_file({k: torch.zeros(2, 2) for k in keys}, str(path))
    return str(path)


def test_check_inputs(tmp_path):
    anima = make_lora(
        tmp_path / "a.safetensors",
        ["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"],
    )
    anima_conv = "Anima: sd-scripts to ComfyUI"
    assert tab.check_inputs(anima_conv, anima, str(tmp_path / "o.safetensors")) is None
    assert "overwrite" in tab.check_inputs(anima_conv, anima, anima)
    assert "overwrite" in tab.check_inputs(
        anima_conv, anima, str(tmp_path / "." / "a.safetensors")
    )
    assert "provide" in tab.check_inputs(anima_conv, "", "o.safetensors")
    assert "not a file" in tab.check_inputs(
        anima_conv, str(tmp_path / "x.safetensors"), "o"
    )
    (tmp_path / "w.pt").write_bytes(b"")
    assert ".safetensors" in tab.check_inputs(anima_conv, str(tmp_path / "w.pt"), "o")
    (tmp_path / "bad.safetensors").write_bytes(b"not safetensors")
    assert "cannot be read" in tab.check_inputs(
        anima_conv, str(tmp_path / "bad.safetensors"), "o"
    )
    # an already converted Anima LoRA has nothing for the forward direction
    comfy = make_lora(
        tmp_path / "c.safetensors", ["diffusion_model.blocks.0.lora_A.weight"]
    )
    assert "no keys" in tab.check_inputs(anima_conv, comfy, "o")
    assert tab.check_inputs("Anima: ComfyUI back to sd-scripts", comfy, "o") is None


def run_tab(conversion, src, dst):
    with patch.object(ToolRunner, "run", return_value=0) as run:
        tab.convert_lora(conversion, src, dst)
    return run


def test_convert_defaults_the_output_and_runs_once(tmp_path):
    src = make_lora(tmp_path / "a.safetensors", ["lora_unet_x.lora_down.weight"])
    run = run_tab("Anima: sd-scripts to ComfyUI", src, "")
    assert run.call_args[0][0][-2:] == [src, str(tmp_path / "a_comfy.safetensors")]


def test_convert_adds_the_extension_to_the_output(tmp_path):
    src = make_lora(tmp_path / "a.safetensors", ["lora_unet_x.lora_down.weight"])
    run = run_tab("Anima: sd-scripts to ComfyUI", src, str(tmp_path / "out"))
    assert run.call_args[0][0][-1] == str(tmp_path / "out.safetensors")


def test_convert_refuses_to_overwrite_the_source(tmp_path):
    src = make_lora(tmp_path / "a.safetensors", ["lora_unet_x.lora_down.weight"])
    assert not run_tab("Anima: sd-scripts to ComfyUI", src, src).called


def test_convert_does_not_launch_on_wrong_keys(tmp_path):
    src = make_lora(tmp_path / "a.safetensors", ["other.weight"])
    assert not run_tab("HunyuanImage: sd-scripts to ComfyUI", src, "").called
