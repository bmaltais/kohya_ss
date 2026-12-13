"""v1 training fixes that GUI v2 must carry, so v2 writes the same trainer
config v1 does today (step W3 of the v2 plan).

Each test builds the run TOML the way a v2 tab's Train button does (widget
defaults, then the tab's `derive`, then `build_run_config`) and checks the one
behaviour. The equivalence harnesses (`test_v2_equivalence_*.py`) tolerate a
v2-only key that sits at the field's default, so they cannot see most of
these: a key v2 emits at its default (`max_token_length=75`) passes there.
"""

import pytest

from kohya_gui_v2.accelerate_launch_fields import LAUNCHER_ONLY_DYNAMO_BACKEND
from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.run_preparation import (
    _accelerate_launch_flags,
    image_folder_layout_ok,
)
from kohya_gui_v2.tab_builder import input_set_updates
from kohya_gui_v2.tabs.anima_lllite_derivations import derive as derive_lllite
from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from kohya_gui_v2.tabs.dreambooth_derivations import derive as derive_dreambooth
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_derivations import derive as derive_finetune
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.leco_derivations import derive as derive_leco
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_derivations import derive as derive_lora
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY, _lora_types_for_arch
from kohya_gui_v2.tabs.textual_inversion_derivations import (
    derive as derive_textual_inversion,
)
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY
from kohya_gui_v2.visibility import field_visibility, resolve_values

# (registry, derive, training_type, default architecture)
TABS = {
    "lora": (LORA_REGISTRY, derive_lora, "lora", "sd15"),
    "dreambooth": (DREAMBOOTH_REGISTRY, derive_dreambooth, "dreambooth", "sd15"),
    "finetune": (FINETUNE_REGISTRY, derive_finetune, "finetune", "base"),
    "textual_inversion": (
        TEXTUAL_INVERSION_REGISTRY,
        derive_textual_inversion,
        "textual_inversion",
        "sd_v1v2",
    ),
    "leco": (LECO_REGISTRY, derive_leco, "leco", "sd15"),
    "anima_lllite": (
        ANIMA_LLLITE_REGISTRY,
        derive_lllite,
        "anima_lllite",
        "anima_lllite",
    ),
}


def run_toml(tab, arch=None, **overrides):
    """The run TOML dict of `tab` for widget defaults plus `overrides`."""
    registry, derive, training_type, default_arch = TABS[tab]
    arch = arch or default_arch
    values = {spec.name: spec.default for spec in registry}
    values.update(overrides)
    values["architecture"] = arch
    values.update(derive(values, arch))
    return build_run_config(
        registry,
        values,
        arch_key=arch,
        training_type=training_type,
        zero_survives_false=training_type in ("dreambooth", "finetune"),
    )


def tabs_with(field):
    return [t for t, (registry, *_rest) in TABS.items() if field in registry.names()]


# 1. max_token_length (v1 430ef5bd): 75 is sd-scripts' default, emit nothing.
@pytest.mark.parametrize("tab", ["lora", "dreambooth", "finetune", "textual_inversion"])
def test_max_token_length_omits_the_default_75(tab):
    assert "max_token_length" not in run_toml(tab, max_token_length=75)
    assert "max_token_length" not in run_toml(tab)
    assert run_toml(tab, max_token_length=150)["max_token_length"] == 150
    assert run_toml(tab, max_token_length=225)["max_token_length"] == 225


def test_max_token_length_legacy_string_value():
    assert "max_token_length" not in run_toml("lora", max_token_length="75")
    assert run_toml("lora", max_token_length="150")["max_token_length"] == 150


# 3. dynamo_backend (v1 f993149e): "no" is not a parser choice; omit it from the
# TOML, accelerate launch still gets it.
@pytest.mark.parametrize(
    "tab", sorted(set(tabs_with("dynamo_backend")) - LAUNCHER_ONLY_DYNAMO_BACKEND)
)
def test_dynamo_backend_no_is_omitted_from_the_toml(tab):
    assert "dynamo_backend" not in run_toml(tab, dynamo_backend="no")
    assert run_toml(tab, dynamo_backend="inductor")["dynamo_backend"] == "inductor"


def test_dynamo_backend_no_still_reaches_accelerate_launch():
    flags = _accelerate_launch_flags({"dynamo_backend": "no"})
    assert flags[:2] == ["--dynamo_backend", "no"]


def test_dynamo_backend_tabs_are_covered():
    assert {"lora", "dreambooth", "finetune", "textual_inversion"} <= set(
        tabs_with("dynamo_backend")
    )
    # LeCo and Anima LLLite do not declare it: a launcher flag only (never in the TOML)
    assert LAUNCHER_ONLY_DYNAMO_BACKEND <= set(tabs_with("dynamo_backend"))
    for tab in LAUNCHER_ONLY_DYNAMO_BACKEND:
        assert "dynamo_backend" not in run_toml(tab, dynamo_backend="inductor")


# 2. Anima attn_mode (v1 84a63809, GH #3590): anima_train.py and
# anima_train_control_net_lllite.py pass args.attn_mode (default None) straight
# to the model, which raises "Unsupported attention mode: None".
@pytest.mark.parametrize("attn_mode", ["", "torch", None])
def test_anima_finetune_always_emits_attn_mode(attn_mode):
    assert run_toml("finetune", arch="anima", attn_mode=attn_mode)["attn_mode"] == (
        "torch"
    )


def test_anima_finetune_keeps_a_chosen_attn_mode():
    toml = run_toml("finetune", arch="anima", attn_mode="flash")
    assert toml["attn_mode"] == "flash"


@pytest.mark.parametrize("attn_mode", ["", "torch"])
def test_anima_lllite_always_emits_attn_mode(attn_mode):
    assert run_toml("anima_lllite", attn_mode=attn_mode)["attn_mode"] == "torch"


def test_attn_mode_not_forced_on_other_finetune_archs():
    assert "attn_mode" not in run_toml("finetune", arch="sdxl")


def test_anima_lora_attn_mode_blank_is_fine():
    # anima_train_network.py falls back to torch itself (load_unet_lazily).
    assert "attn_mode" not in run_toml("lora", arch="anima")


# 4. iA3 (v1 7e1f1513, GH #3192): the pinned lycoris has no ia3 algorithm.
def test_lora_type_ia3_is_not_offered():
    assert "LyCORIS/iA3" not in LORA_REGISTRY["LoRA_type"].choices
    for arch in ("sd15", "sdxl", "flux1", "sd3", "anima", "lumina", "hunyuan_image"):
        assert "LyCORIS/iA3" not in _lora_types_for_arch(arch)


def test_legacy_ia3_preset_falls_back_to_a_real_type():
    spec = LORA_REGISTRY["LoRA_type"]
    assert spec.normalize_widget_value("LyCORIS/iA3") == spec.default


def test_ia3_train_on_input_is_never_shown():
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    raw = {s.name: s.default for s in specs}
    for lora_type in LORA_REGISTRY["LoRA_type"].choices:
        raw["LoRA_type"] = lora_type
        assert not field_visibility(specs, "sd15", raw)["train_on_input"]


# 5. Chroma (v1 67960b33, GH #3227).
def _flux(**overrides):
    return run_toml(
        "lora",
        arch="flux1",
        LoRA_type="Flux1",
        clip_l="/m/clip_l.safetensors",
        t5xxl="/m/t5xxl.safetensors",
        **overrides,
    )


def test_flux_emits_no_model_type_and_keeps_clip_l():
    toml = _flux()
    assert "model_type" not in toml
    assert toml["clip_l"] == "/m/clip_l.safetensors"
    assert "apply_t5_attn_mask" not in toml


def test_chroma_run_config():
    toml = _flux(model_type="chroma", guidance_scale=0.0)
    assert toml["model_type"] == "chroma"
    assert "clip_l" not in toml
    assert toml["apply_t5_attn_mask"] is True
    assert toml["guidance_scale"] == 0.0
    assert toml["t5xxl"] == "/m/t5xxl.safetensors"


def test_chroma_forces_apply_t5_attn_mask_even_when_unchecked():
    assert _flux(model_type="chroma", apply_t5_attn_mask=False)["apply_t5_attn_mask"]


def test_stale_chroma_value_does_not_leak_into_sd3():
    toml = run_toml(
        "lora", arch="sd3", model_type="chroma", clip_l="/m/clip_l.safetensors"
    )
    assert "model_type" not in toml
    assert toml["clip_l"] == "/m/clip_l.safetensors"


def _clip_l_visible(arch, model_type):
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    raw = resolve_values(
        specs, arch, {**{s.name: s.default for s in specs}, "model_type": model_type}
    )
    return field_visibility(specs, arch, raw)["clip_l"]


def test_clip_l_is_hidden_for_chroma_only():
    assert _clip_l_visible("flux1", "flux")
    assert not _clip_l_visible("flux1", "chroma")
    assert _clip_l_visible("sd3", "chroma")


def test_input_set_updates_only_on_a_matching_pick():
    sets = LORA_REGISTRY["model_type"].on_input_set
    names = sorted(sets["chroma"])
    picked = input_set_updates(sets, names, "chroma")
    assert [u["value"] for u in picked] == [True, 0.0, "sigmoid"]
    assert all("value" not in u for u in input_set_updates(sets, names, "flux"))


def test_switching_to_chroma_sets_chroma_safe_defaults():
    spec = LORA_REGISTRY["model_type"]
    assert spec.on_input_set["chroma"] == {
        "guidance_scale": 0.0,
        "apply_t5_attn_mask": True,
        "timestep_sampling": "sigmoid",
    }
    assert "flux" not in spec.on_input_set
    for name in spec.on_input_set["chroma"]:
        assert name in LORA_REGISTRY.names()


# 6. max_data_loader_n_workers: a user-set 0 must reach the trainer, sd-scripts
# defaults to 8 when the key is absent (v1 always writes int(...)).
@pytest.mark.parametrize("tab", tabs_with("max_data_loader_n_workers"))
def test_data_loader_workers_zero_survives(tab):
    assert run_toml(tab, max_data_loader_n_workers=0)["max_data_loader_n_workers"] == 0
    assert run_toml(tab, max_data_loader_n_workers=4)["max_data_loader_n_workers"] == 4


@pytest.mark.parametrize("tab", tabs_with("max_data_loader_n_workers"))
@pytest.mark.parametrize("cleared", ["", None])
def test_data_loader_workers_cleared_widget_is_omitted(tab, cleared):
    assert "max_data_loader_n_workers" not in run_toml(
        tab, max_data_loader_n_workers=cleared
    )


# 7b. Dropout controls for the modern native LoRA types (v1 b1cce441, GH #3389).
@pytest.mark.parametrize(
    "arch,lora_type,module",
    [
        ("flux1", "Flux1", "networks.lora_flux"),
        ("anima", "Anima", "networks.lora_anima"),
        ("lumina", "Lumina", "networks.lora_lumina"),
        ("hunyuan_image", "HunyuanImage-2.1", "networks.lora_hunyuan_image"),
    ],
)
def test_modern_lora_types_forward_rank_and_module_dropout(arch, lora_type, module):
    toml = run_toml(
        "lora", arch=arch, LoRA_type=lora_type, rank_dropout=0.1, module_dropout=0.2
    )
    assert toml["network_module"] == module
    assert "rank_dropout=0.1" in toml["network_args"]
    assert "module_dropout=0.2" in toml["network_args"]
    toml = run_toml("lora", arch=arch, LoRA_type=lora_type)
    assert "dropout" not in toml.get("network_args", "")


def test_modern_lora_types_show_rank_and_module_dropout_but_flux_oft_does_not():
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]

    def visible(arch, lora_type):
        raw = {s.name: s.default for s in specs}
        raw["LoRA_type"] = lora_type
        return field_visibility(specs, arch, raw)

    for arch, lora_type in [
        ("flux1", "Flux1"),
        ("anima", "Anima"),
        ("lumina", "Lumina"),
        ("hunyuan_image", "HunyuanImage-2.1"),
    ]:
        vis = visible(arch, lora_type)
        assert vis["rank_dropout"] and vis["module_dropout"], lora_type
    vis = visible("flux1", "Flux1 OFT")
    assert not vis["rank_dropout"] and not vis["module_dropout"]


# 7a. Text encoder LR (v1 09df58ee, GH #3388): a TE LR of 0 means UNet-only and
# nothing else does. The v2 widget is a textbox, so "0" must count as zero.
@pytest.mark.parametrize("te_lr", ["0", 0, "0.0"])
def test_text_encoder_lr_zero_text_means_unet_only(te_lr):
    toml = run_toml("lora", text_encoder_lr=te_lr, unet_lr=0.0001)
    assert toml["network_train_unet_only"] is True
    assert "text_encoder_lr" not in toml


def test_text_encoder_lr_text_value_reaches_the_trainer_as_numbers():
    toml = run_toml("lora", text_encoder_lr="0.00005", unet_lr=0.0001)
    assert toml["text_encoder_lr"] == [0.00005, 0.00005]
    assert "network_train_unet_only" not in toml
    assert "network_train_text_encoder_only" not in toml


# 7c. Image folder preflight (v1 0ca7e6d7, GH #3374), before LoRA, DreamBooth
# and Textual Inversion train without a dataset config.
def test_image_folder_preflight(tmp_path):
    concept = tmp_path / "ok" / "10_subject"
    concept.mkdir(parents=True)
    leaf = tmp_path / "leaf"
    leaf.mkdir()
    ok, bad = str(tmp_path / "ok"), str(leaf)
    for training_type in ("lora", "dreambooth", "textual_inversion"):
        assert image_folder_layout_ok({"train_data_dir": ok}, training_type)
        assert not image_folder_layout_ok({"train_data_dir": bad}, training_type)
        assert not image_folder_layout_ok(
            {"train_data_dir": ok, "reg_data_dir": bad}, training_type
        )
        assert image_folder_layout_ok(
            {"train_data_dir": bad, "dataset_config": "d.toml"}, training_type
        )
    assert image_folder_layout_ok({"train_data_dir": bad}, "finetune")


# 7d. lr_warmup type coercion (v1 bf81f082, GH #3455): the warmup widgets can
# hold text; v1's resolve_lr_warmup_steps reads blank or unparsable as 0.
@pytest.mark.parametrize("tab", ["dreambooth", "finetune", "textual_inversion"])
def test_lr_warmup_text_values_are_coerced(tab):
    def steps(**values):
        # A 0 is dropped from some tabs' run config (the trainer's default is 0).
        return run_toml(tab, **values).get("lr_warmup_steps", 0)

    assert steps(lr_warmup="abc", lr_warmup_steps="") == 0
    assert steps(lr_warmup="5", lr_warmup_steps="") == 0.05
    assert steps(lr_warmup="5", lr_warmup_steps="20") == 20
    assert steps(lr_warmup=None, lr_warmup_steps=None) == 0
