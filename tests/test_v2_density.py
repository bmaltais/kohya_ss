"""W7b: density and wording of the v2 pages, below the browser.

Rows packed by field width, radios for short choices (values unchanged through
Open/Save), sentence-case labels without raw argument names, curated help on
the essentials, sliders with a range and example placeholders, and the
learning-rate help that is true in both GUIs. The DOM these produce is checked
in ``tests/browser/test_v2_gui_browser.py``.
"""

import re

import gradio as gr
import pytest

from kohya_gui_v2.builder import build_components
from kohya_gui_v2.config_io import load_config, save_config
from kohya_gui_v2.essentials import ESSENTIALS
from kohya_gui_v2.fields import FieldRegistry, FieldSpec, Widget
from kohya_gui_v2.layout_map import CURATED_ALLOW_CUSTOM, path_kind_for
from kohya_gui_v2.row_packing import ROW_CAPACITY, pack_rows, row_weight
from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY
from kohya_gui_v2.wording import KEEP_CASE

REGISTRIES = {
    "lora": LORA_REGISTRY,
    "dreambooth": DREAMBOOTH_REGISTRY,
    "finetune": FINETUNE_REGISTRY,
    "textual_inversion": TEXTUAL_INVERSION_REGISTRY,
    "leco": LECO_REGISTRY,
    "anima_lllite": ANIMA_LLLITE_REGISTRY,
}


def _spec(name, widget=Widget.NUMBER, **kw):
    return FieldSpec(name=name, widget=widget, default=kw.pop("default", 0), **kw)


def _shown(registry):
    return [s for s in registry if not s.hidden and s.name != "architecture"]


# ── row packing ────────────────────────────────────────────────────────────


def test_small_fields_without_a_row_key_share_a_row():
    specs = [_spec(f"zz_small_{i}") for i in range(9)]
    rows = pack_rows(specs)
    assert [len(r) for r in rows] == [4, 4, 1]


def test_at_most_two_path_fields_share_a_row():
    specs = [_spec(n, Widget.TEXTBOX, default="") for n in ("vae", "clip_l", "t5xxl")]
    assert all(path_kind_for(s.name) for s in specs)
    assert [len(r) for r in pack_rows(specs)] == [2, 1]


def test_long_text_gets_a_row_to_itself():
    specs = [
        _spec("learning_rate"),
        _spec("optimizer_args", Widget.TEXTBOX, default=""),
        _spec("seed"),
    ]
    assert [[s.name for s in r] for r in pack_rows(specs)] == [
        ["learning_rate"],
        ["optimizer_args"],
        ["seed"],
    ]


@pytest.mark.parametrize("tab", REGISTRIES)
def test_no_real_row_is_over_capacity_or_holds_three_paths(tab):
    rows = pack_rows(_shown(REGISTRIES[tab]), ignore_row_keys=True)
    for row in rows:
        assert sum(row_weight(s) for s in row) <= ROW_CAPACITY, [s.name for s in row]
        assert sum(1 for s in row if path_kind_for(s.name)) <= 2, [s.name for s in row]


def test_fields_without_a_row_key_no_longer_get_a_card_each():
    """Gradient accumulation, LR decay steps and Save every N steps share rows."""
    names = ["gradient_accumulation_steps", "lr_decay_steps", "save_every_n_steps"]
    rows = pack_rows([LORA_REGISTRY[n] for n in names])
    assert len(rows) == 1


def test_lora_essentials_pack_into_few_rows():
    specs = [LORA_REGISTRY[n] for n in ESSENTIALS["lora"]]
    rows = pack_rows(specs, ignore_row_keys=True)
    assert len(rows) <= 11, [[s.name for s in r] for r in rows]


# ── radios ─────────────────────────────────────────────────────────────────


def _radio_candidates(registry):
    return [
        s
        for s in registry
        if s.widget in (Widget.DROPDOWN, Widget.RADIO)
        and s.choices is not None
        and len(s.choices) <= 4
        and s.choices_for_arch is None
        and s.name != "architecture"
        and s.name not in CURATED_ALLOW_CUSTOM
        and not s.hidden
    ]


@pytest.mark.parametrize("tab", REGISTRIES)
def test_short_choices_are_radios_with_a_default(tab):
    for spec in _radio_candidates(REGISTRIES[tab]):
        if spec.default in ("", None):
            assert spec.widget is Widget.DROPDOWN, spec.name  # blank is a choice
        else:
            assert spec.widget is Widget.RADIO, spec.name
            assert spec.default in spec.choices, spec.name


def test_known_short_choices_became_radios():
    for name in ("save_precision", "mixed_precision", "loss_type", "max_token_length"):
        assert LORA_REGISTRY[name].widget is Widget.RADIO, name


def test_radio_values_round_trip_through_open_and_save(tmp_path):
    registry = FieldRegistry(
        [LORA_REGISTRY["save_precision"], LORA_REGISTRY["max_token_length"]]
    )
    values = {"save_precision": "bf16", "max_token_length": 150}
    path = str(tmp_path / "c.toml")
    save_config(registry, values, path)
    assert load_config(registry, path) == values
    # a legacy JSON value that is a string still lands on the choice
    assert registry["max_token_length"].normalize_widget_value("225") == 225
    assert registry["save_precision"].normalize_widget_value("nope") == "fp16"


def test_radio_component_accepts_every_choice_and_the_default():
    spec = LORA_REGISTRY["save_precision"]
    with gr.Blocks():
        comp = build_components(FieldRegistry([spec]))["save_precision"]
    assert isinstance(comp, gr.Radio)
    for _label, value in comp.choices:
        assert comp.preprocess(value) == value
    assert comp.value == spec.default


# ── labels ─────────────────────────────────────────────────────────────────


def _visible_labels():
    for tab, registry in REGISTRIES.items():
        for spec in _shown(registry):
            yield tab, spec


def test_every_visible_label_is_sentence_case_without_underscores():
    bad = {}
    for tab, spec in _visible_labels():
        label = spec.label or spec.name
        words = label.split()
        problems = []
        if "_" in label:
            problems.append("underscore")
        if not (
            words[0][0].isupper() or words[0] in KEEP_CASE or words[0][0].isdigit()
        ):
            problems.append("first word lower case")
        for word in words[1:]:
            core = word.strip("()+,.:/")
            if core != core.lower() and core not in KEEP_CASE:
                problems.append(f"capital in {word!r}")
        if label.lower().replace(" ", "") == spec.name.replace("_", "").lower() and (
            "_" in spec.name
        ):
            problems.append("raw argument name")
        if problems:
            bad[f"{tab}.{spec.name}"] = (label, problems)
    assert not bad, "\n".join(f"{k}: {v}" for k, v in sorted(bad.items()))


def test_raw_names_are_reworded():
    labels = {n: LORA_REGISTRY[n].label for n in LORA_REGISTRY.names()}
    assert labels["v2"] != "v2" and labels["v_parameterization"] != "v_param"
    assert labels["highvram"] != "highvram" and labels["sdpa"] != "Sdpa"
    assert labels["lr_scheduler"] == "LR scheduler"
    assert labels["img_attn_dim"] != "img_attn_dim"


# ── help ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tab", ESSENTIALS)
def test_every_essential_field_has_one_line_help(tab):
    registry = REGISTRIES[tab]
    for name in ESSENTIALS[tab]:
        info = registry[name].info
        assert info and len(info) <= 160, (name, info)
        assert "\n" not in info and "set to 0 to not train" not in info.lower(), name


def test_learning_rate_help_is_true_in_v2():
    info = LORA_REGISTRY["learning_rate"].info
    assert "not train the unet" not in info.lower()
    assert "text encoder" in info.lower() and "U-Net" in info


def test_learning_rate_help_is_true_in_v1():
    from kohya_gui.class_basic_training import BasicTraining

    for kwargs in ({}, {"finetuning": True}, {"dreambooth": True}):
        with gr.Blocks():
            basic = BasicTraining(
                learning_rate_value=1e-4,
                lr_scheduler_value="cosine",
                lr_warmup_value=0,
                sdxl_checkbox=gr.Checkbox(value=False),
                **kwargs,
            )
        assert "not train the unet" not in basic.learning_rate.info.lower(), kwargs
    with gr.Blocks():
        basic = BasicTraining(
            learning_rate_value=1e-4,
            lr_scheduler_value="cosine",
            lr_warmup_value=0,
            sdxl_checkbox=gr.Checkbox(value=False),
        )
    assert "base" in basic.learning_rate.info.lower()


# ── sliders and placeholders ───────────────────────────────────────────────


def test_bounded_fields_are_sliders_with_a_range_that_holds_their_default():
    sliders = [s for s in LORA_REGISTRY if s.widget is Widget.SLIDER]
    names = {s.name for s in sliders}
    assert {
        "network_dim",
        "network_alpha",
        "network_dropout",
        "rank_dropout",
        "module_dropout",
        "train_batch_size",
        "caption_dropout_rate",
        "noise_offset",
    } <= names
    for s in sliders:
        assert s.minimum is not None and s.maximum is not None and s.step, s.name
        assert s.minimum <= s.default <= s.maximum, (s.name, s.default)
    assert LORA_REGISTRY["network_dim"].maximum == 512
    assert LORA_REGISTRY["network_dropout"].maximum == 1


def test_slider_component_shows_its_range():
    with gr.Blocks():
        comp = build_components(FieldRegistry([LORA_REGISTRY["network_dropout"]]))[
            "network_dropout"
        ]
    assert isinstance(comp, gr.Slider)
    assert (comp.minimum, comp.maximum) == (0, 1)


@pytest.mark.parametrize(
    "name", ["optimizer_args", "lr_scheduler_args", "network_args"]
)
def test_free_text_argument_fields_have_an_example_placeholder(name):
    placeholder = LORA_REGISTRY[name].placeholder
    assert placeholder and re.search(r"eg:|e\.g\.", placeholder), name
    with gr.Blocks():
        comp = build_components(FieldRegistry([LORA_REGISTRY[name]]))[name]
    assert comp.placeholder == placeholder
