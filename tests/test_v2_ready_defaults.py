"""W4 of the GUI v2 plan: a fresh v2 form holds v1's ready-to-train values.

A new user picks an architecture, fills the model and folder paths and trains.
Nothing here needs a browser (see tests/browser for that) or a GPU:

* the headline values per tab, written out by hand (the oracle for a reader);
* every field v2 shares with v1 holds v1's default, bar a short list of
  documented exceptions (the oracle that reads v1's real widgets);
* no dropdown starts outside its choices, no rank starts at 0;
* picking an architecture sets that architecture's defaults on the fields
  still at the previous architecture's value, and never on an opened config;
* the default form's run TOML and command line pass the target script's own
  `setup_parser()`.
"""

import tempfile
from pathlib import Path

import gradio as gr
import pytest
from test_preset_commands import (
    Parsers,
    cli_problems,
    harness,
    network_problems,
    optimizer_problems,
    split_command,
    toml_problems,
)
from test_v2_v1_parity import TABS

from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.fields import CHOICE_WIDGETS
from kohya_gui_v2.legacy_import import RENAME_MAPS
from kohya_gui_v2.tab_builder import input_set_updates
from kohya_gui_v2.tabs.anima_lllite_tab import ARCHITECTURE_SCRIPTS as LLLITE_SCRIPTS
from kohya_gui_v2.tabs.dreambooth_tab import ARCHITECTURE_SCRIPTS as DREAMBOOTH_SCRIPTS
from kohya_gui_v2.tabs.finetune_tab import ARCHITECTURE_SCRIPTS as FINETUNE_SCRIPTS
from kohya_gui_v2.tabs.leco_tab import ARCHITECTURE_SCRIPTS as LECO_SCRIPTS
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import ARCHITECTURE_SCRIPTS as LORA_SCRIPTS
from kohya_gui_v2.tabs.textual_inversion_tab import (
    ARCHITECTURE_SCRIPTS as TI_SCRIPTS,
)
from kohya_gui_v2.visibility import resolve_values

SCRIPTS = {
    "lora": LORA_SCRIPTS,
    "dreambooth": DREAMBOOTH_SCRIPTS,
    "finetune": FINETUNE_SCRIPTS,
    "textual_inversion": TI_SCRIPTS,
    "leco": LECO_SCRIPTS,
    "anima_lllite": LLLITE_SCRIPTS,
}

# What v1 shows on a fresh form (kohya_gui/class_basic_training.py and the
# class_*.py groups, with each tab's `learning_rate_value`).
COMMON = {
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "cosine",
    "resolution": "512,512",
    "enable_bucket": True,
    "bucket_no_upscale": True,
    "max_bucket_reso": 2048,
    "cache_latents": True,
    "caption_extension": ".txt",
    "mixed_precision": "fp16",
    "save_precision": "fp16",
    "output_name": "last",
    "save_every_n_epochs": 1,
    "clip_skip": 1,
    "max_data_loader_n_workers": 0,
    "sample_sampler": "euler_a",
}
HEADLINE = {
    "lora": {
        **COMMON,
        "learning_rate": 1e-4,
        "unet_lr": 1e-4,
        "network_dim": 8,
        "network_alpha": 1,
    },
    "dreambooth": {**COMMON, "learning_rate": 1e-5, "save_model_as": "safetensors"},
    "finetune": {
        # v1's finetune tab keeps its own scheduler and bucket range.
        **COMMON,
        "lr_scheduler": "constant",
        "max_bucket_reso": 1024,
        "learning_rate": 1e-5,
        "save_model_as": "safetensors",
        "dataset_repeats": 40,
        "train_text_encoder": True,
    },
    "textual_inversion": {
        **COMMON,
        "learning_rate": 1e-5,
        "save_model_as": "safetensors",
        "init_word": "*",
    },
    "leco": {
        "learning_rate": 1e-4,
        "optimizer_type": "AdamW8bit",
        "mixed_precision": "fp16",
        "save_precision": "fp16",
        "output_name": "last",
        "network_dim": 8,
        "network_alpha": 4,
        "gradient_checkpointing": True,
        "max_train_steps": 500,
        "save_every_n_steps": 100,
        "sdpa": True,
    },
    "anima_lllite": {
        "learning_rate": 5e-5,
        "optimizer_type": "AdamW8bit",
        "resolution": "1024",
        "enable_bucket": True,
        "cache_latents": True,
        "caption_extension": ".txt",
        "mixed_precision": "bf16",
        "save_precision": "bf16",
        "save_model_as": "safetensors",
        "output_name": "last",
        "gradient_checkpointing": True,
        "max_train_epochs": 10,
        "attn_mode": "torch",
    },
}


@pytest.mark.parametrize("tab", TABS)
def test_headline_defaults_are_ready_to_train(tab):
    registry = TABS[tab][0]
    wrong = {
        name: (registry[name].default, want)
        for name, want in HEADLINE[tab].items()
        if registry[name].default != want
    }
    assert not wrong, wrong  # name: (v2 default, v1 ready-to-train value)


def test_lora_text_encoder_lr_matches_the_unet_lr():
    # A Textbox, so a string; the run TOML turns it into a number.
    assert float(LORA_REGISTRY["text_encoder_lr"].default) == 1e-4


# Where v2 deliberately differs from v1: (tab or "*", field) -> why.
V1_DIFFERENCES = {
    ("*", "pretrained_model_name_or_path"): (
        "v1 defaults to the SD1.5 hub id, which is wrong for every other "
        "architecture; the model is the one thing a person always picks"
    ),
    ("anima_lllite", "mixed_precision"): (
        "v1 fp16; sd-scripts' Anima LLLite guide and v1's own save precision use bf16"
    ),
    ("leco", "lr_scheduler_num_cycles"): "v1 blank, sd-scripts' default is 1",
    ("anima_lllite", "lr_scheduler_num_cycles"): "v1 blank, sd-scripts' default is 1",
}


def _norm(value):
    """Blank-ish values compare equal ('' / None / 0 / False), numeric strings
    equal their number: what v1 and v2 write to the TOML is the same."""
    if value in ("", None, False, 0):
        return None
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return float(value) if isinstance(value, (int, float)) else value


@pytest.mark.parametrize("tab", TABS)
def test_every_shared_field_matches_v1(tab):
    registry = TABS[tab][0]
    v1 = {name: comp.value for name, comp in harness(tab).registry}
    renames = {v2: v1_name for v1_name, v2 in RENAME_MAPS[tab].items()}
    differences = {}
    for spec in registry:
        v1_name = renames.get(spec.name, spec.name)
        if v1_name not in v1:
            continue
        if (tab, spec.name) in V1_DIFFERENCES or ("*", spec.name) in V1_DIFFERENCES:
            continue
        want = v1[v1_name]
        got = spec.default
        if spec.name in ("xformers", "sdpa"):  # v1 has one dropdown for both
            want = v1["xformers"] == spec.name
        if _norm(got) != _norm(want):
            differences[spec.name] = (got, want)
    assert not differences, differences  # name: (v2 default, v1 default)


@pytest.mark.parametrize("tab", TABS)
def test_dropdown_defaults_are_choices_and_ranks_are_not_zero(tab):
    registry = TABS[tab][0]
    for spec in registry:
        if spec.widget in CHOICE_WIDGETS and spec.choices:
            assert spec.default in spec.choices, spec.name
    for name in ("network_dim", "network_alpha"):
        if name in registry.names():
            assert registry[name].default > 0, name


# --------------------------------------------------------- per-architecture

# Resolution, mixed and save precision per architecture, written out from
# sd-scripts' guides (docs/*_train_network.md) and v1's SDXL notes.
ARCH_RESOLUTION = {
    "sd15": "512,512",
    "sd2": "512,512",
    "base": "512,512",
    "sd_v1v2": "512,512",
    "sdxl": "1024,1024",
    "flux1": "1024,1024",
    "sd3": "1024,1024",
    "hunyuan_image": "1024,1024",
    "anima": "1024,1024",
    "lumina": "1024,1024",
    "moss_image": "1024,1024",
}


@pytest.mark.parametrize("tab", [t for t in TABS if t not in ("leco", "anima_lllite")])
def test_each_architecture_has_its_default_resolution(tab):
    registry = TABS[tab][0]
    table = registry["architecture"].on_input_set
    assert set(table) == set(registry["architecture"].choices)
    for arch, defaults in table.items():
        assert defaults["resolution"] == ARCH_RESOLUTION[arch], arch


def test_leco_has_no_resolution_and_one_architecture_needs_no_table():
    assert "resolution" not in TABS["leco"][0].names()
    assert TABS["anima_lllite"][0]["architecture"].choices == ["anima_lllite"]


def test_newer_architectures_use_bf16():
    table = LORA_REGISTRY["architecture"].on_input_set
    for arch in ("anima", "lumina", "hunyuan_image", "moss_image"):
        assert table[arch]["mixed_precision"] == "bf16", arch
        assert table[arch]["save_precision"] == "bf16", arch
    for arch in ("sd15", "sd2", "sdxl"):
        assert table[arch]["mixed_precision"] == "fp16", arch


def test_moss_image_starts_from_the_guides_example_command():
    """sd-scripts' MOSS-Image guide (section 4): the pre-training timestep
    distribution, cached text encoder outputs (so unet-only) and checkpointing."""
    moss = LORA_REGISTRY["architecture"].on_input_set["moss_image"]
    assert moss["timestep_sampling"] == "truncated_logit_normal"
    assert (moss["logit_mean"], moss["logit_std"]) == (-1.09, 0.95)
    assert moss["discrete_flow_shift"] == 1.0
    assert moss["gradient_checkpointing"] is True
    assert moss["cache_text_encoder_outputs"] is True
    assert moss["network_train_unet_only"] is True
    # xformers attention needs split attention: torch is the guide's default.
    assert (moss["attn_mode"], moss["xformers"]) == ("torch", False)
    # Other architectures keep their own values.
    assert LORA_REGISTRY["architecture"].on_input_set["anima"]["timestep_sampling"] == (
        LORA_REGISTRY["timestep_sampling"].default
    )


def test_hunyuan_image_defaults_to_torch_attention():
    """The trainer reads the form's xformers tick as attention mode xformers,
    which needs split attention: with batch size above 1 and captions of
    different lengths the DiT's block-diagonal bias raises. Torch is the guide's
    default. Anima builds no attention mask and keeps the form's xformers."""
    table = LORA_REGISTRY["architecture"].on_input_set
    assert (
        table["hunyuan_image"]["attn_mode"],
        table["hunyuan_image"]["xformers"],
    ) == (
        "torch",
        False,
    )
    assert table["anima"]["attn_mode"] == LORA_REGISTRY["attn_mode"].default
    assert table["anima"]["xformers"] is True


def _arch_table(tab=None):
    spec = (
        LORA_REGISTRY["architecture"] if tab is None else TABS[tab][0]["architecture"]
    )
    sets = spec.on_input_set
    targets = sorted({name for changes in sets.values() for name in changes})
    return sets, targets


def _current(sets, targets, arch, **edits):
    return [edits.get(name, sets[arch][name]) for name in targets]


def _value(update):
    return update.get("value", "<unchanged>")


def test_picking_sdxl_on_a_fresh_lora_form_sets_1024():
    sets, targets = _arch_table()
    updates = input_set_updates(
        sets, targets, "sdxl", "sd15", _current(sets, targets, "sd15")
    )
    assert _value(dict(zip(targets, updates))["resolution"]) == "1024,1024"


def test_an_edited_value_survives_an_architecture_switch():
    sets, targets = _arch_table()
    current = _current(sets, targets, "sd15", resolution="768,768")
    by_name = dict(
        zip(targets, input_set_updates(sets, targets, "sdxl", "sd15", current))
    )
    assert _value(by_name["resolution"]) == "<unchanged>"
    # The fields left at the old architecture's value still follow the pick.
    assert _value(by_name["mixed_precision"]) == sets["sdxl"]["mixed_precision"]


def test_switching_back_restores_the_first_architectures_value():
    sets, targets = _arch_table()
    current = _current(sets, targets, "sdxl")
    by_name = dict(
        zip(targets, input_set_updates(sets, targets, "sd15", "sdxl", current))
    )
    assert _value(by_name["resolution"]) == "512,512"


def test_weighting_scheme_follows_the_architecture_unless_edited():
    sets, targets = _arch_table()
    assert sets["flux1"]["weighting_scheme"] == "uniform"
    assert sets["sd3"]["weighting_scheme"] == "logit_normal"

    def pick(new, old, **edits):
        current = _current(sets, targets, old, **edits)
        updates = input_set_updates(sets, targets, new, old, current)
        return _value(dict(zip(targets, updates))["weighting_scheme"])

    assert pick("flux1", "sdxl") == "uniform"
    assert pick("sd3", "flux1") == "logit_normal"
    assert pick("sd3", "flux1", weighting_scheme="sigma_sqrt") == "<unchanged>"


def test_a_pick_without_a_previous_value_sets_everything():
    """The Chroma pick (`model_type`) has no previous value and always sets."""
    sets = LORA_REGISTRY["model_type"].on_input_set
    names = sorted(sets["chroma"])
    assert all("value" in u for u in input_set_updates(sets, names, "chroma"))


def test_the_form_applies_architecture_defaults_on_input_only():
    """Opening a config fires `change` (and the Open button), never `input`:
    the defaults hook on the architecture dropdown's `input` event alone."""
    from kohya_gui_v2.tabs.lora_tab import lora_tab

    with gr.Blocks() as blocks:
        architecture, names, components = lora_tab(headless=True)
    resolution = dict(zip(names, components))["resolution"]
    setters = [
        dep
        for dep in blocks.get_config_file()["dependencies"]
        if resolution._id in dep["outputs"]
        and any(t[0] == architecture._id for t in dep["targets"])
        and len(dep["outputs"]) < len(components)  # not the visibility refresh
    ]
    assert setters, "no handler sets the architecture's defaults"
    for dep in setters:
        assert {t[1] for t in dep["targets"]} == {"input"}, dep["targets"]


# ------------------------------------------------- the default form's command


def _form_values(tab, arch, root):
    registry, _derive, _training_type, _ = TABS[tab]
    values = {spec.name: spec.default for spec in registry}
    values.update((registry["architecture"].on_input_set or {}).get(arch, {}))
    values["architecture"] = arch
    values.update(resolve_values(list(registry), arch, values))
    for name, folder in (
        ("train_data_dir", "data"),
        ("output_dir", "out"),
        ("conditioning_data_dir", "data"),
    ):
        if name in values:
            values[name] = str(root / folder)
    for name in ("pretrained_model_name_or_path", "qwen3", "vae"):
        if name in values:
            values[name] = str(root / "model.safetensors")
    if "prompts_file" in values:
        values["prompts_file"] = str(root / "empty.toml")
    return values


@pytest.fixture(scope="module")
def scratch():
    with tempfile.TemporaryDirectory(prefix="ready-defaults-") as tmp:
        root = Path(tmp)
        (root / "data" / "1_img").mkdir(parents=True)
        (root / "out").mkdir()
        (root / "model.safetensors").write_bytes(b"")
        (root / "empty.toml").write_text("")
        yield root


@pytest.fixture(scope="module")
def parsers():
    return Parsers()


CASES = [
    pytest.param(tab, arch, id=f"{tab}-{arch}")
    for tab, (registry, *_rest) in TABS.items()
    for arch in registry["architecture"].choices
]


# The SD3 / Flux sampling fields. v1 sends none of them for Flux, so the Flux
# trainer runs on its own parser defaults; v2 must write the same values.
SAMPLING_FIELDS = (
    "weighting_scheme",
    "logit_mean",
    "logit_std",
    "mode_scale",
    "sigmoid_scale",
    "timestep_cutoff",
    "timestep_uniform_ratio",
    "block_swap_ring_size",
)


@pytest.mark.parametrize("tab", ["lora", "dreambooth", "finetune"])
def test_flux_sampling_fields_keep_the_trainers_own_defaults(tab, scratch, parsers):
    registry, derive, training_type, _ = TABS[tab]
    values = _form_values(tab, "flux1", scratch)
    values.update(derive(values, "flux1"))
    config = build_run_config(
        registry,
        values,
        arch_key="flux1",
        training_type=training_type,
        zero_survives_false=training_type in ("dreambooth", "finetune"),
    )
    name, _args = split_command([SCRIPTS[tab]["flux1"]])
    defaults = {a.dest: a.default for a in parsers.get(name)._actions}
    differs = {
        key: (config[key], defaults[key])
        for key in SAMPLING_FIELDS
        if key in config and config[key] != defaults[key]
    }
    assert not differs, f"(v2, {name} default): {differs}"
    assert "weighting_scheme" in config  # the check above is not vacuous


@pytest.mark.parametrize("tab,arch", CASES)
def test_the_default_form_passes_the_trainers_own_parser(tab, arch, scratch, parsers):
    registry, derive, training_type, _ = TABS[tab]
    values = _form_values(tab, arch, scratch)
    values.update(derive(values, arch))
    config = build_run_config(
        registry,
        values,
        arch_key=arch,
        training_type=training_type,
        zero_survives_false=training_type in ("dreambooth", "finetune"),
    )
    script = SCRIPTS[tab][arch]
    argv = [script, "--config_file", str(scratch / "run.toml")]
    if tab == "leco":
        argv += ["--prompts_file", values["prompts_file"]]
    name, args = split_command(argv)
    parser = parsers.get(name)
    problems = (
        cli_problems(parser, name, args)
        + toml_problems(parser, name, config)
        + network_problems(config, name)
        + optimizer_problems(parser, config, name)
    )
    assert not problems, [str(p) for p in problems]
    # A form that opens ready to train carries the values a run needs.
    for key in ("optimizer_type", "mixed_precision", "output_name"):
        if key in registry.names():
            assert config.get(key), key
