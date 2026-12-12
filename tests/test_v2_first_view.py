"""W7a: what a person sees first on each v2 tab, below the browser.

Essentials first, required task fields up front, scheduler knobs only for the
schedulers that read them, one VAE field per architecture, a single-choice
architecture dropdown hidden, a one-line description, no Preview tab. The DOM
these produce is checked in ``tests/browser/test_v2_gui_browser.py``.
"""

import importlib.util
import os

import gradio as gr
import pytest

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui_v2.config_io import build_run_config, load_config, save_config
from kohya_gui_v2.essentials import ESSENTIALS
from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from kohya_gui_v2.tabs.anima_lllite_tab import anima_lllite_tab
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import lora_tab
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY
from kohya_gui_v2.visibility import field_visibility, resolve_values, section_of

REGISTRIES = {
    "lora": LORA_REGISTRY,
    "dreambooth": DREAMBOOTH_REGISTRY,
    "finetune": FINETUNE_REGISTRY,
    "textual_inversion": TEXTUAL_INVERSION_REGISTRY,
    "leco": LECO_REGISTRY,
    "anima_lllite": ANIMA_LLLITE_REGISTRY,
}
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _visible(registry, arch, **overrides):
    """name -> visible with every field at its default, plus `overrides`."""
    specs = [s for s in registry if s.name != "architecture"]
    raw = {**{s.name: s.default for s in specs}, **overrides}
    return field_visibility(specs, arch, resolve_values(specs, arch, raw))


def _archs(registry):
    return registry["architecture"].choices


# ── Essentials ────────────────────────────────────────────────────────────


def test_essentials_table_covers_every_training_tab():
    assert set(ESSENTIALS) == set(REGISTRIES)


@pytest.mark.parametrize("tab", REGISTRIES)
def test_essentials_fields_exist_and_sit_in_the_essentials_section(tab):
    registry = REGISTRIES[tab]
    names = ESSENTIALS[tab]
    assert len(names) == len(set(names)), "a field listed twice"
    for name in names:
        assert section_of(registry[name]) == "essentials", (tab, name)
    in_section = [s.name for s in registry if section_of(s) == "essentials"]
    assert sorted(in_section) == sorted(names), "a field in the section but not listed"


def test_pretrained_model_comes_first_on_every_tab():
    for tab, names in ESSENTIALS.items():
        assert names[0] == "pretrained_model_name_or_path", tab


def test_lora_essentials_are_what_a_person_sets():
    names = ESSENTIALS["lora"]
    for name in (
        "train_data_dir",
        "output_dir",
        "output_name",
        "resolution",
        "LoRA_type",
        "network_dim",
        "network_alpha",
        "learning_rate",
        "optimizer_type",
        "lr_scheduler",
        "max_train_epochs",
        "train_batch_size",
    ):
        assert name in names, name
    # architecture-specific model paths are listed too (shown only for theirs)
    assert {"clip_l", "t5xxl", "ae", "qwen3", "gemma2"} <= set(names)


def test_textual_inversion_essentials_have_the_token_fields():
    assert {"token_string", "init_word"} <= set(ESSENTIALS["textual_inversion"])


@pytest.mark.parametrize("tab", REGISTRIES)
def test_essentials_are_visible_on_the_default_architecture(tab):
    """Every Essentials field that is not arch- or value-scoped shows on load."""
    registry = REGISTRIES[tab]
    arch = registry["architecture"].default
    visible = _visible(registry, arch)
    shown = [n for n in ESSENTIALS[tab] if visible[n]]
    assert shown[0] == "pretrained_model_name_or_path"
    assert len(shown) >= 8, (tab, shown)


# ── Required task fields ──────────────────────────────────────────────────


def test_leco_prompts_file_is_up_front_with_help():
    spec = LECO_REGISTRY["prompts_file"]
    assert section_of(spec) == "essentials"
    assert _visible(LECO_REGISTRY, "sd15")["prompts_file"]
    assert _visible(LECO_REGISTRY, "sdxl")["prompts_file"]
    assert "TOML" in spec.info and "image dataset" in spec.info


def test_lllite_conditioning_data_dir_is_up_front_with_help():
    spec = ANIMA_LLLITE_REGISTRY["conditioning_data_dir"]
    assert section_of(spec) == "essentials"
    assert _visible(ANIMA_LLLITE_REGISTRY, "anima_lllite")["conditioning_data_dir"]
    assert "same" in spec.info and "training" in spec.info


def test_leco_hides_fields_its_trainer_never_reads():
    """train_leco.py defines cache_latents as a suppressed stub and reads no
    epoch setting (v1: "LECO is step-based only"); it does accumulate gradients."""
    visible = _visible(LECO_REGISTRY, "sd15")
    for name in (
        "cache_latents",
        "cache_latents_to_disk",
        "max_train_epochs",
        "save_every_n_epochs",
        "save_n_epoch_ratio",
    ):
        assert not visible[name], name
    assert visible["gradient_accumulation_steps"]
    assert visible["max_train_steps"]
    # hidden, not removed: the spec still round-trips through Open/Save
    assert "cache_latents" in LECO_REGISTRY.names()


# ── Scheduler knobs ───────────────────────────────────────────────────────

# Which scheduler reads which argument: library/optimizer.py get_scheduler_fix.
KNOB_SCHEDULERS = {
    "lr_scheduler_num_cycles": {
        "cosine_with_restarts",
        "cosine_with_min_lr",
        "warmup_stable_decay",
    },
    "lr_scheduler_power": {"polynomial"},
    "lr_scheduler_min_lr_ratio": {"cosine_with_min_lr", "warmup_stable_decay"},
    "lr_scheduler_timescale": {"inverse_sqrt"},
    "lr_decay_steps": {"warmup_stable_decay"},
}
SCHEDULERS = [
    "adafactor",
    "constant",
    "constant_with_warmup",
    "cosine",
    "cosine_with_restarts",
    "linear",
    "piecewise_constant",
    "polynomial",
    "cosine_with_min_lr",
    "inverse_sqrt",
    "warmup_stable_decay",
]


@pytest.mark.parametrize("tab", REGISTRIES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_scheduler_knobs_show_only_for_the_schedulers_that_read_them(tab, scheduler):
    registry = REGISTRIES[tab]
    arch = registry["architecture"].default
    visible = _visible(registry, arch, lr_scheduler=scheduler)
    for knob, schedulers in KNOB_SCHEDULERS.items():
        assert visible[knob] == (scheduler in schedulers), (tab, scheduler, knob)


def test_a_custom_scheduler_type_replaces_the_named_scheduler_and_its_knobs():
    visible = _visible(
        LORA_REGISTRY,
        "sd15",
        lr_scheduler="cosine_with_restarts",
        lr_scheduler_type="CosineAnnealingLR",
    )
    assert not any(visible[k] for k in KNOB_SCHEDULERS)


def test_default_page_shows_no_scheduler_knob():
    """The ready default is cosine, which reads none of them."""
    visible = _visible(LORA_REGISTRY, "sd15")
    assert not any(visible[k] for k in KNOB_SCHEDULERS)


def test_scheduler_knobs_sit_with_the_scheduler_in_essentials():
    for tab, names in ESSENTIALS.items():
        at = names.index("lr_scheduler")
        assert set(names[at + 1 : at + 1 + len(KNOB_SCHEDULERS)]) == set(
            KNOB_SCHEDULERS
        ), tab


# ── One VAE field per architecture ────────────────────────────────────────


@pytest.mark.parametrize("tab", REGISTRIES)
def test_exactly_one_vae_field_is_visible_per_architecture(tab):
    registry = REGISTRIES[tab]
    names = registry.names()
    for arch in _archs(registry):
        visible = _visible(registry, arch)
        shown = [n for n in ("ae", "vae") if n in names and visible[n]]
        expected = ["ae"] if arch in ("flux1", "lumina") and "ae" in names else ["vae"]
        assert shown == expected, (tab, arch, shown)


def test_flux_calls_its_vae_field_ae_path():
    assert LORA_REGISTRY["ae"].label == "AE path"
    assert LORA_REGISTRY["vae"].label == "VAE path"


def test_both_vae_keys_round_trip_and_only_the_trainers_own_reaches_the_run(tmp_path):
    """A flux config carrying both keys keeps both through Save and Open, but
    sd-scripts' flux trainer reads `ae`, so only that one goes to the run."""
    values = {s.name: s.default for s in LORA_REGISTRY}
    values.update(ae="/m/ae.safetensors", vae="/m/vae.safetensors")
    path = str(tmp_path / "flux.toml")
    save_config(LORA_REGISTRY, values, path)
    loaded = load_config(LORA_REGISTRY, path)
    assert loaded["ae"] == "/m/ae.safetensors"
    assert loaded["vae"] == "/m/vae.safetensors"

    flux = build_run_config(LORA_REGISTRY, values, "flux1", "lora")
    assert flux["ae"] == "/m/ae.safetensors" and "vae" not in flux
    sd15 = build_run_config(LORA_REGISTRY, values, "sd15", "lora")
    assert sd15["vae"] == "/m/vae.safetensors" and "ae" not in sd15


# ── Single-choice architecture, Preview tab, descriptions ─────────────────


def test_single_choice_architecture_dropdown_is_hidden():
    with gr.Blocks():
        lllite_arch, _, _ = anima_lllite_tab(headless=True)
        lora_arch, _, _ = lora_tab(headless=True)
    assert lllite_arch.visible is False
    assert lora_arch.visible is True


def _launcher_ui(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "kohya_gui_launcher_v2_w7a", os.path.join(_REPO_ROOT, "kohya_gui_v2.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = KohyaSSGUIConfig(config_file_path=str(tmp_path / "no-config.toml"))
    ui, _ = module.initialize_ui_interface(config, "", headless=True)
    return ui


def test_no_preview_tab(tmp_path):
    ui = _launcher_ui(tmp_path)
    labels = [
        b.label
        for b in ui.blocks.values()
        if isinstance(b, gr.Tab) and b.parent.parent is ui
    ]
    assert "Preview" not in labels
    assert labels[:6] == [
        "LoRA",
        "DreamBooth",
        "Finetune",
        "Textual Inversion",
        "LeCo",
        "Anima LLLite",
    ]
    assert not os.path.exists(
        os.path.join(_REPO_ROOT, "kohya_gui_v2", "placeholder_tab.py")
    )


def test_every_training_tab_opens_with_a_one_line_description(tmp_path):
    texts = [
        b.value
        for b in _launcher_ui(tmp_path).blocks.values()
        if isinstance(b, gr.Markdown) and "v2-tab-description" in (b.elem_classes or [])
    ]
    assert len(texts) == 6
    assert all("\n" not in t.strip() for t in texts)
    assert any("no image dataset is required" in t for t in texts)
    assert any("ControlNet-LLLite" in t for t in texts)


def test_action_bar_style_is_sticky():
    css = open(os.path.join(_REPO_ROOT, "assets", "style_v2.css")).read()
    rule = css[css.index(".v2-action-bar") :].split("}")[0]
    assert "position: sticky" in rule and "bottom: 0" in rule


def test_start_comes_before_print_in_the_action_bar():
    with gr.Blocks() as demo:
        lora_tab(headless=True)
    buttons = [
        b.value
        for b in demo.blocks.values()
        if isinstance(b, gr.Button)
        and b.value in ("Start training", "Print training command")
    ]
    assert buttons == ["Start training", "Print training command"]
