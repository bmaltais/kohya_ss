"""Visibility rules of the v2 tabs, below the browser.

The rules decide what a person sees on first load and after each change, so
they are checked here directly (cheap) and, for the DOM they produce, in
``tests/browser``.
"""

from dataclasses import replace

import gradio as gr
import pytest

from kohya_gui_v2 import tab_builder
from kohya_gui_v2.arch_scope import scope_archs
from kohya_gui_v2.fields import FieldSpec, Widget
from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_fields import (
    ARCHITECTURE_CHOICES,
    LORA_REGISTRY,
    _lora_types_for_arch,
)
from kohya_gui_v2.tabs.lora_tab import lora_tab
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY
from kohya_gui_v2.visibility import (
    field_visibility,
    group_visibility,
    resolve_values,
    section_visibility,
)

# (registry, architectures that use v2, architectures that use v_parameterization)
V2_SCOPES = [
    (LORA_REGISTRY, {"sd15", "sd2"}, {"sd15", "sd2", "sdxl"}),
    (DREAMBOOTH_REGISTRY, {"sd15", "sd2"}, {"sd15", "sd2", "sdxl"}),
    (FINETUNE_REGISTRY, {"base"}, {"base", "sdxl"}),
    (TEXTUAL_INVERSION_REGISTRY, {"sd_v1v2"}, {"sd_v1v2", "sdxl"}),
    (LECO_REGISTRY, {"sd15", "sd2"}, {"sd15", "sd2"}),
    (ANIMA_LLLITE_REGISTRY, set(), set()),
]
ALL_REGISTRIES = [r for r, _, _ in V2_SCOPES]


def _vis(registry, arch, **overrides):
    specs = [s for s in registry if s.name != "architecture"]
    raw = resolve_values(
        specs, arch, {**{s.name: s.default for s in specs}, **overrides}
    )
    return field_visibility(specs, arch, raw)


@pytest.mark.parametrize("registry,v2_archs,v_param_archs", V2_SCOPES)
def test_v2_and_v_parameterization_only_on_trainers_that_use_them(
    registry, v2_archs, v_param_archs
):
    assert registry["v2"].archs == frozenset(v2_archs)
    assert registry["v_parameterization"].archs == frozenset(v_param_archs)


def test_lora_v2_flags_hidden_off_the_sd_family():
    for arch in ("sdxl", "flux1", "anima", "sd3", "lumina", "hunyuan_image"):
        assert not _vis(LORA_REGISTRY, arch)["v2"], arch
    assert _vis(LORA_REGISTRY, "sd15")["v2"]
    assert _vis(LORA_REGISTRY, "sdxl")["v_parameterization"]
    assert not _vis(LORA_REGISTRY, "flux1")["v_parameterization"]


@pytest.mark.parametrize("registry", ALL_REGISTRIES)
def test_training_type_bookkeeping_field_is_hidden_but_still_a_field(registry):
    assert registry["training_type"].hidden
    arch = next(iter(registry["architecture"].choices))
    assert not _vis(registry, arch)["training_type"]


def test_architecture_default_hides_other_architectures_fields():
    vis = _vis(LORA_REGISTRY, "sd15")
    assert not any(vis[n] for n in ("clip_l", "t5xxl", "clip_g", "ae"))
    assert _vis(LORA_REGISTRY, "flux1")["clip_l"]
    assert _vis(LORA_REGISTRY, "sd3")["clip_g"]


def test_visible_when_follows_the_lora_type():
    assert not _vis(LORA_REGISTRY, "sd15", LoRA_type="Standard")["conv_dim"]
    assert _vis(LORA_REGISTRY, "sd15", LoRA_type="LyCORIS/LoCon")["conv_dim"]


@pytest.mark.parametrize("arch", ARCHITECTURE_CHOICES)
def test_lora_types_offered_per_architecture(arch):
    spec = LORA_REGISTRY["LoRA_type"]
    offered = spec.choices_for(arch)
    assert offered and set(offered) <= set(spec.choices)
    assert spec.choice_for_arch(arch, spec.default) in offered


def test_lora_type_choices_match_each_trainer():
    spec = LORA_REGISTRY["LoRA_type"]
    sd15 = spec.choices_for("sd15")
    assert "Standard" in sd15
    assert not {"Flux1", "Flux1 OFT", "Lumina", "Anima", "HunyuanImage-2.1"} & set(sd15)
    assert not {"Kohya LoHa", "Kohya LoKr"} & set(sd15)
    assert {"Kohya LoHa", "Kohya LoKr"} <= set(spec.choices_for("sdxl"))
    assert spec.choices_for("flux1")[:2] == ["Flux1", "Flux1 OFT"]
    assert "Standard" not in spec.choices_for("flux1")
    assert spec.choices_for("lumina") == ["Lumina"]
    assert spec.choices_for("anima")[0] == "Anima"
    # Every type is offered by at least one architecture.
    offered = {t for a in ARCHITECTURE_CHOICES for t in _lora_types_for_arch(a)}
    assert offered == set(spec.choices)


def test_a_type_from_another_architecture_is_replaced_by_one_it_offers():
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    resolved = resolve_values(specs, "flux1", {"LoRA_type": "Standard"})
    assert resolved["LoRA_type"] == "Flux1"
    resolved = resolve_values(specs, "sd15", {"LoRA_type": "Flux1"})
    assert resolved["LoRA_type"] == "Standard"
    # A type the architecture offers is kept.
    resolved = resolve_values(specs, "flux1", {"LoRA_type": "LyCORIS/LoKr"})
    assert resolved["LoRA_type"] == "LyCORIS/LoKr"


def test_a_section_and_a_row_show_only_while_a_field_in_them_does():
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    vis = field_visibility(specs, "sd15", {})
    sections = section_visibility(specs, vis)
    assert sections["model"] and sections["basic"]
    assert not sections["architecture"]  # only the hidden training_type box
    assert group_visibility([["clip_l", "t5xxl"], ["clip_l", "v2"]], vis) == [
        False,
        True,
    ]


def test_scope_archs_replaces_only_the_named_fields_and_rejects_unknown_names():
    base = [
        FieldSpec(name="a", widget=Widget.CHECKBOX),
        FieldSpec(name="b", widget=Widget.CHECKBOX),
    ]
    out = scope_archs(base, {"a": {"x"}})
    assert out[0].archs == frozenset({"x"}) and out[1] == base[1]
    assert out[0] == replace(base[0], archs=frozenset({"x"}))
    with pytest.raises(ValueError, match="nope"):
        scope_archs(base, {"nope": {"x"}})


def _components_by_elem_id(blocks):
    return {b.elem_id: b for b in blocks.blocks.values() if getattr(b, "elem_id", None)}


def test_the_tab_is_built_with_the_default_architectures_visibility():
    """No event has fired yet: the components themselves start correct."""
    with gr.Blocks() as blocks:
        lora_tab(headless=True)
    by_id = _components_by_elem_id(blocks)
    assert not by_id["v2_lora_clip_l"].visible
    assert not by_id["v2_lora_conv_dim"].visible  # LoRA type "Standard"
    assert by_id["v2_lora_v2"].visible
    assert by_id["v2_lora_pretrained_model_name_or_path"].visible
    assert not by_id["v2_lora_section_architecture"].visible
    lora_type = by_id["v2_lora_LoRA_type"]
    assert "Flux1" not in [c[0] for c in lora_type.choices]
    assert "Standard" in [c[0] for c in lora_type.choices]


def test_headless_never_opens_a_native_file_dialog(tmp_path):
    """v1 hides its dialog buttons when headless; v2 must never call a dialog."""
    from unittest.mock import patch

    config = tmp_path / "c.toml"
    config.write_text("")
    with (
        patch.object(
            tab_builder, "get_file_path", side_effect=AssertionError("dialog")
        ),
        patch.object(
            tab_builder, "get_saveasfile_path", side_effect=AssertionError("dialog")
        ),
        patch.object(tab_builder.gr, "Warning") as warning,
    ):
        assert tab_builder.pick_open_path("", headless=True) == ""
        assert tab_builder.pick_open_path(str(tmp_path / "no.toml"), True) == ""
        assert tab_builder.pick_open_path(str(config), True) == str(config)
        assert tab_builder.pick_save_path("", False, headless=True) == ""
        assert tab_builder.pick_save_path("x.toml", True, headless=True) == ""
        assert tab_builder.pick_save_path("x.toml", False, True) == "x.toml"
    assert warning.call_count == 4

    # With a person at the machine the dialog is used.
    with patch.object(tab_builder, "get_saveasfile_path", return_value="/p.toml"):
        assert tab_builder.pick_save_path("", False, headless=False) == "/p.toml"
    with patch.object(tab_builder, "get_file_path", return_value=str(config)):
        assert tab_builder.pick_open_path("", headless=False) == str(config)


def test_headless_tab_has_no_visible_browse_button():
    with gr.Blocks() as blocks:
        lora_tab(headless=True)
    buttons = [
        b
        for b in blocks.blocks.values()
        if "v2-path-browse" in (getattr(b, "elem_classes", None) or [])
    ]
    assert buttons and not any(b.visible for b in buttons)


@pytest.mark.parametrize("save_as", [False, True])
def test_save_never_writes_over_a_classic_json(tmp_path, monkeypatch, save_as):
    """Save writes TOML: over an opened .json, neither GUI could read it again."""
    said = []
    monkeypatch.setattr(tab_builder.gr, "Warning", said.append)
    monkeypatch.setattr(tab_builder.gr, "Info", lambda m: None)
    # The dialog gives back the opened path (its answer to Cancel, too).
    monkeypatch.setattr(tab_builder, "get_saveasfile_path", lambda p, **kw: p)
    opened = str(tmp_path / "mine.JSON")
    target = tmp_path / "mine.toml"
    pick = tab_builder.pick_save_path
    assert pick(opened, save_as, headless=False) == str(target)
    target.write_text("x = 1")
    assert pick(opened, save_as, headless=False) == ""
    assert str(target) in said[0]
