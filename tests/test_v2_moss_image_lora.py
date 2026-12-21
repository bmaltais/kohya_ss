"""MOSS-Image on the v2 LoRA tab (`moss_image_train_network.py`): where it is
offered, what a run sends, and that the run's TOML is one the trainer's own
parser accepts. sd-scripts has no MOSS-Image trainer for full fine-tuning,
DreamBooth or Textual Inversion, so only the LoRA tab has it."""

import importlib

import pytest

import test_preset_commands as layer1
from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.tabs import (
    dreambooth_tab,
    finetune_tab,
    lora_tab,
    textual_inversion_tab,
)
from kohya_gui_v2.tabs.lora_derivations import MOSS_IMAGE_TYPE, derive
from kohya_gui_v2.tabs.lora_fields import (
    ARCHITECTURE_CHOICES,
    LORA_REGISTRY,
    _lora_types_for_arch,
)
from kohya_gui_v2.visibility import field_visibility, resolve_values

SCRIPT = "moss_image_train_network"
ANIMA_ONLY_PATHS = ("qwen3", "llm_adapter_path", "t5_tokenizer_path")
OTHER_PATHS = ("ae", "clip_l", "clip_g", "t5xxl", "gemma2", "byt5")
MOSS_ONLY = (
    "convrot_int8",
    "convrot_int8_text_encoder",
    "moss_max_token_length",
    "sample_uncond_skip_layers",
    "text_encoder_blocks_to_swap",
)


def _form(**overrides):
    """The form after picking MOSS-Image: field defaults, then the
    architecture's own (what `on_input_set` applies on a pick)."""
    values = {s.name: s.default for s in LORA_REGISTRY if s.name != "architecture"}
    values.update(LORA_REGISTRY["architecture"].on_input_set["moss_image"])
    values["LoRA_type"] = MOSS_IMAGE_TYPE
    return {**values, **overrides}


def _config(**overrides):
    values = _form(**overrides)
    values.update(derive(values, "moss_image"))
    return build_run_config(
        LORA_REGISTRY, values, arch_key="moss_image", training_type="lora"
    )


def _visible(arch, **overrides):
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    raw = resolve_values(specs, arch, _form(**overrides))
    return field_visibility(specs, arch, raw)


def test_the_lora_tab_offers_it_and_runs_its_script():
    assert "moss_image" in ARCHITECTURE_CHOICES
    assert lora_tab.ARCHITECTURE_SCRIPTS["moss_image"] == f"{SCRIPT}.py"


@pytest.mark.parametrize(
    "tab",
    [dreambooth_tab, finetune_tab, textual_inversion_tab],
    ids=lambda t: t.__name__,
)
def test_the_other_tabs_do_not_have_it_as_sd_scripts_has_no_trainer_for_it(tab):
    assert "moss_image" not in tab.ARCHITECTURE_SCRIPTS


def test_its_lora_type_is_its_own_and_the_native_loha_lokr():
    assert _lora_types_for_arch("moss_image") == [
        MOSS_IMAGE_TYPE,
        "Kohya LoHa",
        "Kohya LoKr",
    ]
    for arch in ARCHITECTURE_CHOICES:
        if arch != "moss_image":
            assert MOSS_IMAGE_TYPE not in _lora_types_for_arch(arch)


def test_it_trains_with_the_generic_network_module():
    out = derive(_form(rank_dropout=0.1, module_dropout=0.2), "moss_image")
    assert out["network_module"] == "networks.lora_generic"
    assert out["network_args"].split() == ["rank_dropout=0.1", "module_dropout=0.2"]
    assert derive(_form(), "moss_image")["network_args"] == ""


def test_a_run_sends_the_guides_example_and_only_its_own_paths():
    config = _config(
        pretrained_model_name_or_path="/m/moss_image_base_bf16.safetensors",
        text_encoder="/m/model-00001-of-00004.safetensors",
        vae="/m/flux2-vae.safetensors",
        network_dim=16,
    )
    assert config["pretrained_model_name_or_path"].endswith("bf16.safetensors")
    assert config["text_encoder"].endswith("00004.safetensors")
    assert config["vae"].endswith("flux2-vae.safetensors")
    assert config["network_module"] == "networks.lora_generic"
    assert config["network_dim"] == 16
    assert config["timestep_sampling"] == "truncated_logit_normal"
    assert (config["logit_mean"], config["logit_std"]) == (-1.09, 0.95)
    assert config["discrete_flow_shift"] == 1.0
    assert config["network_train_unet_only"] is True
    assert config["cache_text_encoder_outputs"] is True
    assert config["gradient_checkpointing"] is True
    assert config["mixed_precision"] == "bf16"
    assert config["resolution"] == "1024,1024"
    # Nothing of the other architectures' paths, nor v1's SD-only keys.
    for key in (*ANIMA_ONLY_PATHS, *OTHER_PATHS, "clip_skip", "max_token_length"):
        assert key not in config, key


def test_the_moss_arguments_reach_the_run_when_set():
    config = _config(
        convrot_int8=True,
        convrot_int8_text_encoder=True,
        moss_max_token_length=2048,
        sample_uncond_skip_layers="22,23",
        text_encoder_blocks_to_swap=28,
        blocks_to_swap=20,
    )
    assert config["convrot_int8"] is True
    assert config["convrot_int8_text_encoder"] is True
    assert config["moss_max_token_length"] == 2048
    assert config["sample_uncond_skip_layers"] == "22,23"
    assert config["text_encoder_blocks_to_swap"] == 28
    assert config["blocks_to_swap"] == 20
    # Off by default: the run carries none of them.
    plain = _config()
    for key in (
        "convrot_int8",
        "convrot_int8_text_encoder",
        "text_encoder_blocks_to_swap",
    ):
        assert key not in plain, key


def test_its_own_fields_show_only_for_it():
    on = _visible("moss_image")
    for name in ("text_encoder", "vae", *MOSS_ONLY):
        assert on[name], name
    for name in (*ANIMA_ONLY_PATHS, *OTHER_PATHS):
        assert not on[name], name
    anima = _visible("anima")
    for name in MOSS_ONLY:
        assert not anima[name], name
    assert anima["qwen3"] and not anima["text_encoder"]
    # The HunyuanImage trainer shares the text encoder field.
    assert _visible("hunyuan_image")["text_encoder"]


def test_the_timestep_choices_are_the_trainers_own():
    choices = LORA_REGISTRY["timestep_sampling"].choices_for("moss_image")
    parser = importlib.import_module(SCRIPT).setup_parser()
    action = next(a for a in parser._actions if a.dest == "timestep_sampling")
    assert set(choices) == set(action.choices)
    assert "nextdit_shift" not in choices


def test_the_run_toml_is_one_the_trainers_parser_accepts():
    config = _config(
        pretrained_model_name_or_path="/m/moss.safetensors",
        text_encoder="/m/te.safetensors",
        vae="/m/vae.safetensors",
        train_data_dir="/d",
        output_dir="/o",
        convrot_int8=True,
        text_encoder_blocks_to_swap=32,
        sample_uncond_skip_layers="22",
    )
    parser = importlib.import_module(SCRIPT).setup_parser()
    assert not [str(p) for p in layer1.toml_problems(parser, SCRIPT, config)]


def _trainer_args(tmp_path, monkeypatch, config):
    """What the trainer reads from the run TOML: its parser's own defaults,
    then `read_config_from_file` applying the file over them (it re-parses
    `sys.argv`, as the trainer's own launch does)."""
    from kohya_gui.toml_dump import dump_toml
    from library.args import read_config_from_file

    path = tmp_path / "run.toml"
    with open(path, "w", encoding="utf-8") as f:
        dump_toml(config, f)
    monkeypatch.setattr("sys.argv", [SCRIPT, "--config_file", str(path)])
    parser = importlib.import_module(SCRIPT).setup_parser()
    args = parser.parse_args()
    return read_config_from_file(args, parser)


@pytest.mark.parametrize(
    "typed, expected",
    [("", ()), ("22", (22,)), ("22,23", (22, 23))],
)
def test_the_negative_skip_layers_box_reaches_the_trainer_as_typed(
    tmp_path, monkeypatch, typed, expected
):
    from library.moss_image_train_utils import parse_skip_layers

    config = _config(sample_uncond_skip_layers=typed)
    # A cleared box is a choice ("skip none"), not "unset": it is sent as "",
    # so the trainer does not fall back to its own default "22".
    assert config["sample_uncond_skip_layers"] == typed
    args = _trainer_args(tmp_path, monkeypatch, config)
    assert args.sample_uncond_skip_layers == typed
    assert parse_skip_layers(args.sample_uncond_skip_layers) == expected


def test_a_cleared_skip_layers_box_survives_save_and_open(tmp_path):
    from kohya_gui_v2.config_io import load_config, save_config

    path = str(tmp_path / "cfg.toml")
    save_config(LORA_REGISTRY, _form(sample_uncond_skip_layers=""), path)
    assert load_config(LORA_REGISTRY, path)["sample_uncond_skip_layers"] == ""
    # The default is left out of the file and comes back as the default.
    save_config(LORA_REGISTRY, _form(), path)
    assert load_config(LORA_REGISTRY, path)["sample_uncond_skip_layers"] == "22"


def test_only_the_fields_that_opt_in_keep_an_empty_string():
    assert [s.name for s in LORA_REGISTRY if s.keep_empty] == [
        "sample_uncond_skip_layers"
    ]
