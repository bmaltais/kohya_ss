"""Greptile's review findings on the v2 form: LyCORIS ranks, custom values,
presets that omit paths, help wording, the architecture hint, imports.

One file for the batch (the findings span `controls`, `fields`, `tab_builder`,
`wording`, `essentials`, `arch_suggestion` and `legacy_import`)."""

import ast
import inspect
import json
from pathlib import Path

import gradio as gr
import pytest

from kohya_gui_v2 import legacy_import
from kohya_gui_v2.legacy_import import import_json
from kohya_gui_v2.tab_builder import load_form_file
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import lora_tab

REPO = Path(__file__).resolve().parent.parent
LOKR_PRESET = REPO / "presets" / "lora" / "sd15 - LoKr v2.0.json"


def _apply_visibility_updates(blocks, **overrides):
    """What the tab's visibility event returns for the form's defaults with
    `overrides` applied: {component elem_id: update dict}."""
    fn = next(f for f in blocks.fns.values() if f.fn.__name__ == "apply_visibility")
    inputs = list(fn.inputs)
    values = []
    for comp in inputs:
        name = (comp.elem_id or "").replace("v2_lora_", "", 1)
        values.append(overrides.get(name, comp.value))
    # inputs[0] is the architecture dropdown (no elem prefix match needed).
    values[0] = overrides.get("architecture", "sd15")
    out = fn.fn(*values)
    return {
        comp.elem_id: update
        for comp, update in zip(fn.outputs, out)
        if getattr(comp, "elem_id", None)
    }


# ── C blocking: LyCORIS ranks above the slider's 512 ──────────────────────


def test_the_lokr_preset_ranks_pass_the_slider_checks_the_tab_applies():
    values, _, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(LOKR_PRESET))
    assert values["network_dim"] == values["conv_dim"] == 100000
    with gr.Blocks() as blocks:
        lora_tab(headless=True)
    updates = _apply_visibility_updates(blocks, LoRA_type=values["LoRA_type"])
    for name in ("network_dim", "conv_dim"):
        maximum = updates[f"v2_lora_{name}"]["maximum"]
        slider = gr.Slider(minimum=1, maximum=maximum)
        assert slider.preprocess(values[name]) == 100000
    # The default (Standard) type keeps v1's 512 cap.
    standard = _apply_visibility_updates(blocks, LoRA_type="Standard")
    assert standard["v2_lora_network_dim"]["maximum"] == 512
    with pytest.raises(Exception, match="greater than maximum"):
        gr.Slider(minimum=1, maximum=512).preprocess(100000)


# ── B blocking: custom values on dropdowns that allow them ────────────────


@pytest.mark.parametrize(
    "name, custom",
    [
        ("optimizer_type", "my_pkg.MyOptimizer"),
        ("lr_scheduler", "my_pkg.MySched"),
        ("caption_extension", ".caption2"),
    ],
)
def test_a_custom_value_survives_open_where_the_dropdown_allows_it(name, custom):
    assert LORA_REGISTRY[name].normalize_widget_value(custom) == custom


def test_a_value_outside_the_choices_still_falls_back_where_custom_is_not_allowed():
    spec = LORA_REGISTRY["dynamo_backend"]
    assert spec.normalize_widget_value("not_a_backend") == spec.default
    # A blank custom value is no value.
    assert LORA_REGISTRY["optimizer_type"].normalize_widget_value(" ") == (
        LORA_REGISTRY["optimizer_type"].default
    )


# ── C: a preset that omits a key keeps what is typed in the form ─────────


def test_a_preset_without_paths_keeps_the_typed_paths():
    from kohya_gui_v2.tab_builder import form_updates

    path = str(REPO / "presets" / "lora" / "SDXL - LoRA AI_Now ADamW v1.0.json")
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sdxl", path)
    assert arch == "sdxl"
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    updates = dict(zip((s.name for s in specs), form_updates(specs, values, arch)))
    for name in (
        "pretrained_model_name_or_path",
        "train_data_dir",
        "output_dir",
        "output_name",
    ):
        assert "value" not in updates[name], name  # gr.update(): no change
    assert updates["learning_rate"]["value"] == values["learning_rate"]


def test_a_toml_open_still_takes_every_value_from_the_file(tmp_path):
    from kohya_gui_v2.config_io import save_config
    from kohya_gui_v2.tab_builder import form_updates

    cfg = tmp_path / "c.toml"
    save_config(LORA_REGISTRY, {"output_name": "mine"}, str(cfg))
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(cfg))
    specs = [s for s in LORA_REGISTRY if s.name != "architecture"]
    updates = dict(zip((s.name for s in specs), form_updates(specs, values, arch)))
    assert updates["output_name"]["value"] == "mine"
    assert "value" in updates["train_data_dir"]


# ── B: legacy import (converter architecture, Finetune folders) ──────────


def test_converted_presets_reopen_on_their_own_architecture(tmp_path):
    import shutil
    import sys

    from kohya_gui_v2.config_io import load_config
    from kohya_gui_v2.legacy_import import REGISTRIES

    sys.path.insert(0, str(REPO / "tools"))
    try:
        from convert_presets_to_toml import convert_all
    finally:
        sys.path.remove(str(REPO / "tools"))

    root = tmp_path / "presets"
    shutil.copytree(REPO / "presets", root)
    results = convert_all(str(root))
    assert results
    archs = set()
    for json_path, toml_path, training_type, _ in results:
        expected = import_json(json_path, training_type=training_type).architecture
        reopened = load_config(REGISTRIES[training_type], toml_path)["architecture"]
        assert reopened == expected, json_path
        archs.add(expected)
    assert {"sdxl", "flux1"} <= archs  # the case that reopened as sd15


def _finetune_json(tmp_path, **keys):
    import json

    path = tmp_path / "ft.json"
    path.write_text(json.dumps({"use_latent_files": "Yes", **keys}), encoding="utf-8")
    return str(path)


def test_a_v1_finetune_json_keeps_its_image_folder_and_metadata_file(tmp_path):
    path = _finetune_json(
        tmp_path,
        image_folder="/data/images",
        train_dir="/data/meta",
        caption_metadata_filename="cap.json",
        latent_metadata_filename="lat.json",
        dataset_repeats=3,
    )
    result = import_json(path, training_type="finetune")
    assert result.values["train_data_dir"] == "/data/images"
    assert result.values["in_json"] == "/data/meta/lat.json"
    for key in ("image_folder", "train_dir", "latent_metadata_filename"):
        assert key not in result.unrecognized_keys
    caption = import_json(
        _finetune_json(tmp_path, use_latent_files="No", train_dir="/m"),
        training_type="finetune",
    )
    assert caption.values["in_json"] == "/m/meta_cap.json"
    # No metadata folder, no composed file.
    bare = import_json(_finetune_json(tmp_path), training_type="finetune")
    assert not bare.values["in_json"]


# ── C: help that told the wrong thing ────────────────────────────────────


def test_help_matches_what_the_trainers_need():
    from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
    from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
    from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY

    # anima_train_control_net_lllite.py loads args.vae unconditionally.
    assert ANIMA_LLLITE_REGISTRY["vae"].info.startswith("Required")
    assert "unless Anima" in LORA_REGISTRY["vae"].info
    # Finetune reads the images straight from the folder, not N_name subfolders.
    assert "10_my_subject" not in FINETUNE_REGISTRY["train_data_dir"].info
    assert "10_my_subject" in DREAMBOOTH_REGISTRY["train_data_dir"].info


def test_the_warmup_fraction_the_help_offers_reaches_every_tab_unchanged():
    from kohya_gui_v2.tabs import (
        dreambooth_derivations,
        finetune_derivations,
        textual_inversion_derivations,
    )

    for module in (
        dreambooth_derivations,
        finetune_derivations,
        textual_inversion_derivations,
    ):
        assert module.derive({"lr_warmup_steps": 0.1}, "sdxl")["lr_warmup_steps"] == 0.1


# ── C: the architecture hint on tabs that key SD 1.x/2.x differently ─────


@pytest.mark.parametrize(
    "model, current, choices, expected",
    [
        ("runwayml/stable-diffusion-v1-5", "sdxl", ["base", "sdxl", "flux1"], "base"),
        ("/m/sd2-base.safetensors", "sdxl", ["base", "sdxl", "flux1"], "base"),
        ("runwayml/stable-diffusion-v1-5", "sdxl", ["sd_v1v2", "sdxl"], "sd_v1v2"),
        ("runwayml/stable-diffusion-v1-5", "base", ["base", "sdxl"], None),
        ("runwayml/stable-diffusion-v1-5", "sdxl", ["sd15", "sdxl"], "sd15"),
        ("/m/foo-sdxl.safetensors", "base", ["base", "sdxl"], "sdxl"),
    ],
)
def test_sd1_names_are_suggested_under_the_tabs_own_key(
    model, current, choices, expected
):
    from kohya_gui_v2.arch_suggestion import suggest_architecture

    assert suggest_architecture(model, current, choices) == expected


# ── C: sync_gap_reference --check on a table row the parser lost ─────────


def test_check_mode_fails_on_a_row_whose_argument_left_the_parser(
    tmp_path, monkeypatch, capsys
):
    import sys

    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    sys.modules.pop("sync_gap_reference", None)
    import sync_gap_reference as sync

    table = tmp_path / "gap-analysis-lora.md"
    table.write_text(
        "# Table\n\n## `fake.py` (2 args)\n\nGap candidates: 1\n\n"
        "| `kept` | gap candidate | expose-advanced | note |\n"
        "| `gone` | port | done | note |\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sync, "gap_analysis_path", lambda tab: str(table))
    monkeypatch.setattr(sync, "parser_dests", lambda script: {"kept"})
    monkeypatch.setattr(sync, "TABS", ["lora"])
    monkeypatch.setattr(sys, "argv", ["sync_gap_reference.py", "--check"])
    before = table.read_text(encoding="utf-8")
    assert sync.main() == 1
    assert "out of date: lora" in capsys.readouterr().out
    assert table.read_text(encoding="utf-8") == before  # --check writes nothing
    # A table that matches the parser passes.
    monkeypatch.setattr(sync, "parser_dests", lambda script: {"kept", "gone"})
    assert sync.main() == 0


# ── the generators reproduce the committed generated field files ─────────


@pytest.mark.parametrize(
    "tab",
    ["lora", "dreambooth", "finetune", "textual_inversion", "leco", "anima_lllite"],
)
def test_regenerating_the_field_specs_reproduces_the_committed_file(
    tab, tmp_path, monkeypatch
):
    """A hand edit of a `*_fields_generated.py` fails here: move it into the
    generator's tables (scripts/gen_fields_common.py, layout_map.py)."""
    import importlib

    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    monkeypatch.syspath_prepend(str(REPO / "sd-scripts"))
    generator = importlib.import_module(f"gen_{tab}_fields")
    generator.main(str(tmp_path))
    name = f"{tab}_fields_generated.py"
    committed = (REPO / "kohya_gui_v2" / "tabs" / name).read_text(encoding="utf-8")
    assert (tmp_path / name).read_text(encoding="utf-8") == committed


def test_opening_the_lokr_preset_raises_the_rank_maximum_with_the_value():
    # Greptile on #3676: the event chained after Open reads every field, so a
    # 100000 rank must arrive with its maximum or Gradio rejects it there.
    from kohya_gui_v2.tab_builder import form_updates

    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(LOKR_PRESET))
    specs = [s for s in LORA_REGISTRY if s.name in ("network_dim", "conv_dim")]
    for spec, update in zip(specs, form_updates(specs, values, arch)):
        assert update["value"] == 100000
        assert update["maximum"] >= 100000


def test_a_partial_finetune_json_does_not_supply_empty_derived_paths(tmp_path):
    # Greptile on #3676: derive() always returns in_json and vae; when the file
    # gives neither, they must not count as supplied (Open would blank them).
    partial = tmp_path / "partial.json"
    partial.write_text('{"learning_rate": 1e-05}')
    result = import_json(str(partial), training_type="finetune")
    assert "in_json" not in result.supplied_keys
    assert "vae" not in result.supplied_keys
    assert "learning_rate" in result.supplied_keys


def _supplied(tmp_path, training_type, cfg):
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return import_json(str(path), training_type=training_type).supplied_keys


def test_an_explicit_false_in_a_preset_is_supplied(tmp_path):
    # Greptile on #3676: derive() turns the false into None, but the file does
    # give the setting, so Open must turn it off in the form.
    cfg = {"sdxl_checkbox": True, "sdxl_cache_text_encoder_outputs": False}
    assert "cache_text_encoder_outputs" in _supplied(tmp_path, "finetune", cfg)
    cfg = {"sdxl": True, "sdxl_no_half_vae": False}
    supplied = _supplied(tmp_path, "lora", cfg)
    assert "no_half_vae" in supplied
    assert "vae" not in supplied


def test_a_derived_false_or_zero_the_file_does_not_give_is_not_supplied(tmp_path):
    supplied = _supplied(tmp_path, "finetune", {"learning_rate": 1e-05})
    assert "fused_backward_pass" not in supplied
    assert "lr_warmup_steps" not in supplied


# Keys that only switch a derivation on or off; they are not the field's value.
_GATES = {"dataset_config", "stop_text_encoder_training"}


def _compared_literals(module) -> set:
    """Every string a derivation module compares a value with, such as
    "style template": the values a generic probe would never hit."""
    return {
        constant.value
        for node in ast.walk(ast.parse(inspect.getsource(module)))
        if isinstance(node, ast.Compare)
        for constant in ast.walk(node)
        if isinstance(constant, ast.Constant) and isinstance(constant.value, str)
    }


@pytest.mark.parametrize("training_type", sorted(legacy_import.DERIVE_FUNCS))
def test_every_key_a_derivation_reads_is_a_known_source_of_its_field(training_type):
    derive = legacy_import.DERIVE_FUNCS[training_type]
    module = legacy_import.DERIVATION_MODULES[training_type]
    fields = {spec.name for spec in legacy_import.REGISTRIES[training_type]}
    # The whole module: derive() also reads keys through its helpers.
    keys = legacy_import._composite_source_keys_for(training_type) | set(
        legacy_import._SOURCE_KEY_PATTERN.findall(inspect.getsource(module))
    )
    probes = [True, "7", 3, *sorted(_compared_literals(module))]
    unknown = set()
    for arch in ("sd15", "base", "sdxl", "sd3", "flux1", "anima", "lumina"):
        before = derive({}, arch)
        for key in keys - _GATES:
            for probe in probes:
                try:
                    after = derive({key: probe}, arch)
                except (TypeError, ValueError):
                    continue  # not a value this key can hold
                for name in fields & set(after):
                    if after[name] != before.get(name) and (
                        key not in legacy_import.derived_sources(name)
                    ):
                        unknown.add((name, key))
    assert not unknown


@pytest.mark.parametrize("choice", ["object template", "style template"])
def test_a_saved_template_choice_is_supplied(tmp_path, choice):
    # Greptile on #3676: v1's one dropdown becomes two checkboxes.
    supplied = _supplied(tmp_path, "textual_inversion", {"template": choice})
    assert {"use_object_template", "use_style_template"} <= supplied


def test_every_shipped_preset_supplies_all_the_settings_it_changes():
    missing = set()
    for path in sorted((REPO / "presets").rglob("*.json")):
        result = import_json(str(path))
        for spec in legacy_import.REGISTRIES[result.training_type]:
            value = result.values.get(spec.name)
            changed = value not in (None, "", False) and (
                value != spec.normalize_widget_value(spec.default)
            )
            # load_form_file returns the architecture on its own.
            if changed and spec.name not in result.supplied_keys | {"architecture"}:
                missing.add((path.name, spec.name))
    assert not missing
