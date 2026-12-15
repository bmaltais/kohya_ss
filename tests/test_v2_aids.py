"""W7c: v1's newcomer aids in v2 (Dataset Preparation, Presets, Tensorboard,
Utilities, LoRA tools, Guides), the architecture suggestion and the LR warmup
wording. Model level: the Blocks are built, never launched."""

import glob
import os

import gradio as gr
import pytest
from conftest import load_launcher

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.dreambooth_folder_creation_gui import (
    copy_info_to_Folders_tab,
    dreambooth_folder_preparation,
)
from kohya_gui_v2 import aids
from kohya_gui_v2.arch_suggestion import suggest_architecture, suggestion_notice
from kohya_gui_v2.tab_builder import load_form_file
from kohya_gui_v2.tabs.anima_lllite_tab import anima_lllite_tab
from kohya_gui_v2.tabs.dreambooth_tab import dreambooth_tab
from kohya_gui_v2.tabs.finetune_tab import finetune_tab
from kohya_gui_v2.tabs.leco_tab import leco_tab
from kohya_gui_v2.tabs.lora_fields import ARCHITECTURE_CHOICES as LORA_ARCHS
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import lora_tab
from kohya_gui_v2.tabs.textual_inversion_tab import textual_inversion_tab

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TABS = {
    "lora": lora_tab,
    "dreambooth": dreambooth_tab,
    "finetune": finetune_tab,
    "textual_inversion": textual_inversion_tab,
    "leco": leco_tab,
    "anima_lllite": anima_lllite_tab,
}


def build(training_type):
    """(Blocks, {field name: component}) of one v2 tab; the architecture
    dropdown is in the dict as "architecture"."""
    with gr.Blocks() as demo:
        architecture, names, comps = TABS[training_type](headless=True)
    return demo, {**dict(zip(names, comps)), "architecture": architecture}


def fns_named(demo, name):
    return [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name]


def blocks_labelled(demo, label, kind=gr.Accordion):
    return [
        b
        for b in demo.blocks.values()
        if isinstance(b, kind) and getattr(b, "label", None) == label
    ]


# --- launcher: Utilities, LoRA tools, Guides -------------------------------


@pytest.fixture(scope="module")
def v2_launcher():
    module = load_launcher()
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        config = KohyaSSGUIConfig(config_file_path=os.path.join(REPO, "no-config.toml"))
        ui, _ = module.initialize_ui_interface(config, "", headless=True)
    finally:
        os.chdir(cwd)
    return ui


def test_launcher_builds_utilities_lora_tools_and_guides_tabs(v2_launcher):
    top = [
        b.label
        for b in v2_launcher.blocks.values()
        if isinstance(b, gr.Tab) and b.parent.parent is v2_launcher
    ]
    assert top[-5:] == ["Utilities", "LoRA tools", "Guides", "Settings", "About"]
    labels = {b.label for b in v2_launcher.blocks.values() if isinstance(b, gr.Tab)}
    # v1's own sub-tabs came with them
    assert {
        "Captioning",
        "Merge LoRA",
        "Resize LoRA",
        "Convert LoRA format",
        "LoRA post-hoc EMA",
    } <= labels


def test_guides_show_the_lora_and_finetuning_documents(v2_launcher):
    texts = [
        b.value
        for b in v2_launcher.blocks.values()
        if isinstance(b, gr.Markdown) and isinstance(b.value, str)
    ]
    for doc in ("LoRA", "Finetuning"):
        with open(
            os.path.join(REPO, "docs", doc, "top_level.md"), encoding="utf-8"
        ) as f:
            first_line = f.readline().strip()
        assert any(first_line in t for t in texts), doc


# --- Dataset Preparation ---------------------------------------------------


@pytest.mark.parametrize(
    "training_type", ["lora", "dreambooth", "textual_inversion", "finetune"]
)
def test_dataset_preparation_is_a_closed_accordion_after_essentials(training_type):
    demo, _ = build(training_type)
    titles = [b.label for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
    assert titles.index("Dataset Preparation") == titles.index("Essentials") + 1
    (prep,) = blocks_labelled(demo, "Dataset Preparation")
    assert prep.open is False


def test_dataset_preparation_table():
    assert aids.DATASET_PREPARATION_TYPES == (
        "lora",
        "dreambooth",
        "textual_inversion",
        "finetune",
    )


def test_dataset_preparation_only_where_v1_has_it():
    demo, _ = build("leco")
    assert not blocks_labelled(demo, "Dataset Preparation")
    demo, _ = build("finetune")  # its own content, not the folder builder
    assert not fns_named(demo, "copy_info_to_Folders_tab")


@pytest.mark.parametrize("training_type", ["lora", "dreambooth", "textual_inversion"])
def test_dataset_preparation_fills_the_v2_folder_fields(training_type, tmp_path):
    demo, comps = build(training_type)
    (copy_fn,) = fns_named(demo, "copy_info_to_Folders_tab")
    expected = [
        comps[n]
        for n in ("train_data_dir", "reg_data_dir", "output_dir", "logging_dir")
    ]
    assert list(copy_fn.outputs) == expected

    # v1's helper on a real folder: prepare, then copy the info over.
    images = tmp_path / "src"
    images.mkdir()
    (images / "a.png").write_bytes(b"x")
    dest = tmp_path / "training"
    msg = dreambooth_folder_preparation(str(images), 5, "sks", "", 1, "dog", str(dest))
    assert msg.startswith("Done"), msg
    img, reg, model, log = (u.value for u in copy_fn.fn(str(dest)))
    assert img == os.path.join(dest, "img")
    assert reg == ""  # no reg folder was made
    assert model == os.path.join(dest, "model")
    assert log == os.path.join(dest, "log")
    assert copy_info_to_Folders_tab(str(dest))[0].value == img


# --- Presets ---------------------------------------------------------------


def test_preset_tables():
    assert aids.PRESET_FOLDERS == {"lora": "lora", "finetune": "finetune"}
    assert aids.preset_choices("lora")[0] == "none"
    names = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(REPO, "presets", "lora", "*.json"))
    }
    assert names <= set(aids.preset_choices("lora"))
    assert aids.preset_choices("leco") == []


@pytest.mark.parametrize("training_type", ["lora", "finetune"])
def test_presets_dropdown_only_on_the_tabs_v1_has_it(training_type):
    demo, _ = build(training_type)
    (presets,) = blocks_labelled(demo, "Presets", gr.Dropdown)
    assert presets.value == "none"
    for other in ("dreambooth", "textual_inversion", "leco"):
        demo, _ = build(other)
        assert not blocks_labelled(demo, "Presets", gr.Dropdown)


def _lora_presets():
    return sorted(glob.glob(os.path.join(REPO, "presets", "lora", "*.json")))


@pytest.mark.parametrize(
    "path", _lora_presets(), ids=[os.path.basename(p) for p in _lora_presets()]
)
def test_every_lora_preset_loads_into_v2(path):
    values, arch, unrecognized = load_form_file(LORA_REGISTRY, "lora", "sd15", path)
    assert arch in LORA_ARCHS
    assert values["learning_rate"] not in (None, "")
    assert isinstance(unrecognized, list)


def test_loading_a_preset_sets_the_architecture_from_the_file():
    path = os.path.join(REPO, "presets", "lora", "flux1D - adamw8bit fp8.json")
    _, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", path)
    assert arch == "flux1"


def test_a_preset_selection_goes_through_the_legacy_import():
    # One loader for Open on a .json and for a preset: one place for the warning.
    demo, _ = build("lora")
    names = {getattr(f.fn, "__name__", "") for f in demo.fns.values()}
    assert {"do_open", "do_load_preset"} <= names


# --- Tensorboard -----------------------------------------------------------


@pytest.mark.parametrize(
    "training_type", ["lora", "dreambooth", "finetune", "textual_inversion"]
)
def test_tensorboard_buttons_are_fed_by_the_logging_dir_field(training_type):
    demo, comps = build(training_type)
    (start,) = fns_named(demo, "start_tensorboard")
    assert list(start.inputs) == [comps["logging_dir"]]
    assert fns_named(demo, "stop_process")


def test_leco_has_no_tensorboard_as_in_v1():
    demo, _ = build("leco")
    assert not fns_named(demo, "start_tensorboard")


# --- architecture suggestion -----------------------------------------------

SUGGEST = [
    # (model, current, choices, suggested)
    ("/models/juggernautXL_v9.safetensors", "sd15", LORA_ARCHS, "sdxl"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "sd15", LORA_ARCHS, "sdxl"),
    ("/m/sd_xl_base_1.0.safetensors", "sd15", LORA_ARCHS, "sdxl"),
    ("/m/sdxl-turbo.safetensors", "sd15", LORA_ARCHS, "sdxl"),
    ("black-forest-labs/FLUX.1-dev", "sd15", LORA_ARCHS, "flux1"),
    ("/m/flux1-dev.safetensors", "sdxl", LORA_ARCHS, "flux1"),
    ("stabilityai/stable-diffusion-3.5-large", "sd15", LORA_ARCHS, "sd3"),
    ("/m/sd3_medium.safetensors", "sdxl", LORA_ARCHS, "sd3"),
    ("Alpha-VLLM/Lumina-Image-2.0", "sd15", LORA_ARCHS, "lumina"),
    ("/m/anima-preview.safetensors", "sd15", LORA_ARCHS, "anima"),
    ("tencent/HunyuanImage-2.1", "sd15", LORA_ARCHS, "hunyuan_image"),
    ("OpenMOSS-Team/MOSS-Image-Base", "sd15", LORA_ARCHS, "moss_image"),
    ("/m/moss_image_sft_int8_convrot.safetensors", "sdxl", LORA_ARCHS, "moss_image"),
    ("stabilityai/stable-diffusion-2-1", "sd15", LORA_ARCHS, "sd2"),
    ("runwayml/stable-diffusion-v1-5", "sdxl", LORA_ARCHS, "sd15"),
    ("C:\\models\\foo-SDXL.safetensors", "sd15", LORA_ARCHS, "sdxl"),
]
NO_SUGGESTION = [
    ("", "sd15", LORA_ARCHS),
    ("/models/juggernautXL_v9.safetensors", "sdxl", LORA_ARCHS),  # already picked
    ("/models/animagine-xl-3.1.safetensors", "sdxl", LORA_ARCHS),  # not "anima"
    ("/models/mossy-forest-v2.safetensors", "sd15", LORA_ARCHS),  # not "moss"
    ("/models/my-pixel-art.safetensors", "sd15", LORA_ARCHS),  # "xel", not "xl"
    ("/models/dreamshaper_8.safetensors", "sd15", LORA_ARCHS),  # no hint
    ("/models/flux-and-sdxl-merge.safetensors", "sd15", LORA_ARCHS),  # ambiguous
    ("/models/xlarge.safetensors", "sd15", LORA_ARCHS),
    ("/sdxl/dreamshaper_8.safetensors", "sd15", LORA_ARCHS),  # folder is no hint
    ("/m/sd15.safetensors", "base", ["base", "sdxl"]),  # not an offered choice
    ("/m/foo-sdxl.safetensors", "anima_lllite", ["anima_lllite"]),  # nothing to pick
]


@pytest.mark.parametrize("model,current,choices,expected", SUGGEST)
def test_architecture_is_suggested_from_the_model_name(
    model, current, choices, expected
):
    assert suggest_architecture(model, current, choices) == expected
    notice = suggestion_notice(model, current, choices)
    assert expected in notice and current in notice


@pytest.mark.parametrize("model,current,choices", NO_SUGGESTION)
def test_no_suggestion_when_unclear_or_already_right(model, current, choices):
    assert suggest_architecture(model, current, choices) is None
    assert suggestion_notice(model, current, choices) == ""


@pytest.mark.parametrize(
    "training_type", ["lora", "dreambooth", "finetune", "textual_inversion", "leco"]
)
def test_the_suggestion_never_touches_the_architecture_dropdown(training_type):
    demo, comps = build(training_type)
    (suggest,) = fns_named(demo, "show_suggestion")
    assert comps["pretrained_model_name_or_path"] in suggest.inputs
    assert comps["architecture"] in suggest.inputs
    (notice,) = suggest.outputs
    assert isinstance(notice, gr.Markdown) and notice.visible is False


def test_a_tab_with_one_architecture_has_no_suggestion():
    demo, _ = build("anima_lllite")
    assert not fns_named(demo, "show_suggestion")


# --- LR warmup -------------------------------------------------------------


@pytest.mark.parametrize("training_type", list(TABS))
def test_lr_warmup_steps_says_it_takes_a_fraction_of_the_total_steps(training_type):
    from kohya_gui_v2.legacy_import import REGISTRIES

    spec = REGISTRIES[training_type]["lr_warmup_steps"]
    text = f"{spec.label} {spec.info}".lower()
    assert "fraction" in text and "steps" in text


def test_lr_warmup_steps_keeps_a_fraction_as_a_float_for_sd_scripts():
    # sd-scripts' --lr_warmup_steps is int_or_float: a float below 1 is a ratio
    # of the training steps, so no separate percent field is needed.
    spec = LORA_REGISTRY["lr_warmup_steps"]
    assert spec.to_toml("0.1") == 0.1
    assert spec.to_toml("100") == 100
