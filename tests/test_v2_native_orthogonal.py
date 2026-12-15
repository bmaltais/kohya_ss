"""The native OFTv2 / BOFT LoRA types of the v2 LoRA tab (networks.oft_v2,
networks.boft): where they are offered, what they send, what they show, and
that Save then Open brings the form back."""

import pytest

from kohya_gui_v2.config_io import load_config, save_config
from kohya_gui_v2.tabs.lora_derivations import (
    BOFT_TYPE,
    OFT_V2_TYPE,
    derive,
)
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY, _lora_types_for_arch
from kohya_gui_v2.visibility import field_visibility, resolve_values

TYPES = (OFT_V2_TYPE, BOFT_TYPE)
OFT_ONLY = ("oft_coft", "oft_block_share")
BOFT_ONLY = ("boft_block_num", "boft_n_butterfly_factor")
SHARED = (
    "oft_block_size",
    "oft_enable_conv",
    "oft_auto_adjust",
    "oft_include_patterns",
    "oft_exclude_patterns",
)


def _form(**overrides):
    values = {s.name: s.default for s in LORA_REGISTRY if s.name != "architecture"}
    return {**values, **overrides}


def _args(lora_type, **overrides):
    out = derive(_form(LoRA_type=lora_type, **overrides), "sd15")
    return out["network_module"], out["network_args"]


def _visible(arch, **overrides):
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    raw = resolve_values(specs, arch, _form(**overrides))
    return field_visibility(specs, arch, raw)


@pytest.mark.parametrize("arch", ["sd15", "sd2", "sdxl"])
def test_offered_on_the_stable_diffusion_architectures(arch):
    assert set(TYPES) <= set(_lora_types_for_arch(arch))


@pytest.mark.parametrize(
    "arch", ["sd3", "flux1", "hunyuan_image", "anima", "lumina", "moss_image"]
)
def test_not_offered_elsewhere(arch):
    assert not set(TYPES) & set(_lora_types_for_arch(arch))


def test_the_names_tell_them_from_lycoris_and_flux_oft():
    assert TYPES == ("OFTv2 (native)", "BOFT (native)")
    assert not {"LyCORIS/BOFT", "Flux1 OFT"} & set(TYPES)


def test_modules_and_default_arguments():
    assert _args(OFT_V2_TYPE) == ("networks.oft_v2", "")
    assert _args(BOFT_TYPE) == ("networks.boft", "")


def test_oftv2_arguments():
    _, args = _args(
        OFT_V2_TYPE,
        oft_block_size=16,
        oft_coft=True,
        oft_coft_eps=1e-4,
        oft_block_share=True,
        oft_enable_conv=True,
        oft_auto_adjust=False,
        oft_exclude_patterns=".*attn2.*",
    )
    assert args.split() == [
        "block_size=16",
        "coft=True",
        "coft_eps=0.0001",
        "block_share=True",
        "enable_conv=True",
        "auto_adjust=False",
        "exclude_patterns=.*attn2.*",
    ]


def test_coft_radius_only_with_coft_and_only_when_changed():
    assert _args(OFT_V2_TYPE, oft_coft_eps=1e-4)[1] == ""
    assert _args(OFT_V2_TYPE, oft_coft=True)[1] == "coft=True"


def test_boft_arguments_and_block_count_replaces_block_size():
    assert _args(BOFT_TYPE, oft_block_size=8, boft_n_butterfly_factor=2)[1].split() == [
        "block_size=8",
        "boft_n_butterfly_factor=2",
    ]
    assert _args(BOFT_TYPE, oft_block_size=8, boft_block_num=16)[1] == "block_num=16"


def test_boft_ignores_the_oftv2_only_controls():
    assert _args(BOFT_TYPE, oft_coft=True, oft_block_share=True)[1] == ""


def test_patterns_lose_spaces_and_double_quotes():
    _, args = _args(OFT_V2_TYPE, oft_include_patterns='[".*attn1.*", ".*ff.*"]')
    assert args == "include_patterns=['.*attn1.*','.*ff.*']"


def test_rank_and_alpha_are_not_sent_and_dropout_is_the_network_dropout():
    out = derive(_form(LoRA_type=OFT_V2_TYPE, network_dim=8, network_alpha=4), "sd15")
    assert out["network_dim"] is None and out["network_alpha"] is None
    other = derive(_form(LoRA_type="Standard", network_dim=8), "sd15")
    assert "network_dim" not in other


def test_loraplus_and_rank_dropout_arguments_are_not_added():
    _, args = _args(OFT_V2_TYPE, loraplus_lr_ratio=4, rank_dropout=0.1)
    assert "loraplus" in args and "rank_dropout" not in args


@pytest.mark.parametrize("lora_type", TYPES)
def test_the_form_shows_the_block_controls_in_place_of_rank_and_alpha(lora_type):
    shown = _visible("sd15", LoRA_type=lora_type)
    assert shown["oft_block_size"] and shown["network_dropout"]
    assert not shown["network_dim"] and not shown["network_alpha"]
    assert not shown["conv_dim"] and not shown["rank_dropout"]
    standard = _visible("sd15", LoRA_type="Standard")
    assert standard["network_dim"] and standard["network_alpha"]
    assert not any(standard[n] for n in (*SHARED, *OFT_ONLY, *BOFT_ONLY))


def test_each_type_shows_only_its_own_controls():
    oft = _visible("sdxl", LoRA_type=OFT_V2_TYPE)
    assert all(oft[n] for n in (*SHARED, "oft_coft", "oft_block_share"))
    assert not any(oft[n] for n in (*BOFT_ONLY, "oft_coft_eps"))
    boft = _visible("sdxl", LoRA_type=BOFT_TYPE)
    assert all(boft[n] for n in (*SHARED, *BOFT_ONLY))
    assert not any(boft[n] for n in (*OFT_ONLY, "oft_coft_eps"))
    assert _visible("sd15", LoRA_type=OFT_V2_TYPE, oft_coft=True)["oft_coft_eps"]


def test_save_then_open_brings_the_form_back(tmp_path):
    values = _form(
        architecture="sdxl",
        LoRA_type=BOFT_TYPE,
        oft_block_size=8,
        boft_block_num=0,
        boft_n_butterfly_factor=2,
        oft_enable_conv=True,
        oft_auto_adjust=False,
        oft_exclude_patterns=".*attn2.*",
    )
    path = str(tmp_path / "config.toml")
    save_config(LORA_REGISTRY, values, path)
    loaded = load_config(LORA_REGISTRY, path)
    for name in ("LoRA_type", *SHARED, *BOFT_ONLY):
        assert loaded[name] == values[name], name
