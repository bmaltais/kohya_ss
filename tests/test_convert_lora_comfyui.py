"""Convert LoRA format tab: the command it builds is accepted by the target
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
    assert "cannot convert" in tab.check_inputs(anima_conv, comfy, "o")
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


def refusal(conversion, tmp_path, keys):
    return tab.check_inputs(
        conversion, make_lora(tmp_path / "s.safetensors", keys), "o"
    )


HUNYUAN_TO = "HunyuanImage: sd-scripts to ComfyUI"
HUNYUAN_BACK = "HunyuanImage: ComfyUI back to sd-scripts"
NATIVE = [
    "lora_unet_double_blocks_0_img_mod_linear.lora_down.weight",
    "lora_unet_single_blocks_0_modulation_linear.alpha",
    "lora_unet_double_blocks_3_img_attn_qkv.lora_up.weight",  # same in both layouts
]
COMFY = [
    "lora_unet_double_blocks_0_img_mod_lin.lora_down.weight",
    "lora_unet_single_blocks_0_modulation_lin.alpha",
    "lora_unet_double_blocks_3_img_attn_qkv.lora_up.weight",
]


def test_hunyuan_reverse_refuses_a_native_file_it_would_damage(tmp_path):
    # the script would turn img_mod_linear into img_mod_linearear
    problem = refusal(HUNYUAN_BACK, tmp_path, NATIVE)
    assert "img_mod_linear" in problem
    assert refusal(HUNYUAN_BACK, tmp_path, COMFY) is None


def test_hunyuan_forward_refuses_an_already_converted_file(tmp_path):
    assert "img_mod_lin" in refusal(HUNYUAN_TO, tmp_path, COMFY)
    assert refusal(HUNYUAN_TO, tmp_path, NATIVE) is None


def test_hunyuan_refuses_keys_that_are_not_block_modules(tmp_path):
    assert refusal(HUNYUAN_TO, tmp_path, ["lora_unet_img_in.alpha"])


def test_anima_refuses_a_file_with_keys_of_the_other_layout(tmp_path):
    mixed = ["diffusion_model.blocks.0.lora_A.weight", "lora_unet_blocks_1_x.alpha"]
    assert "lora_unet_blocks_1_x.alpha" in refusal(
        "Anima: ComfyUI back to sd-scripts", tmp_path, mixed
    )
    assert "diffusion_model.blocks.0.lora_A.weight" in refusal(
        "Anima: sd-scripts to ComfyUI", tmp_path, mixed
    )


FLUX_TO_AIT = "FLUX: sd-scripts to ai-toolkit (Diffusers)"
FLUX_TO_SDS = "FLUX: ai-toolkit (Diffusers) to sd-scripts"


def test_flux_refuses_modules_the_converter_would_drop(tmp_path):
    handled = [
        "lora_unet_double_blocks_18_txt_mlp_2.lora_up.weight",
        "lora_unet_single_blocks_37_linear1.alpha",
    ]
    assert refusal(FLUX_TO_AIT, tmp_path, handled) is None
    extra = ["lora_unet_img_in.lora_down.weight", "lora_unet_txt_in.alpha"]
    problem = refusal(FLUX_TO_AIT, tmp_path, handled + extra)
    assert "lora_unet_img_in.lora_down.weight" in problem and "2 of the 4" in problem
    for key in (
        "lora_unet_double_blocks_19_img_mlp_0.alpha",  # the script stops at block 18
        "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha",
    ):
        assert refusal(FLUX_TO_AIT, tmp_path, handled + [key])


def test_flux_ai_toolkit_refuses_modules_the_converter_would_drop(tmp_path):
    handled = [
        "transformer.transformer_blocks.18.attn.to_out.0.lora_A.weight",
        "transformer.single_transformer_blocks.37.proj_mlp.lora_B.weight",
    ]
    assert refusal(FLUX_TO_SDS, tmp_path, handled) is None
    for key in (
        "transformer.x_embedder.lora_A.weight",
        "transformer.single_transformer_blocks.38.proj_out.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight.extra",
    ):
        assert key in refusal(FLUX_TO_SDS, tmp_path, handled + [key])
