---
name: add-training-option
description: Use when adding a new sd-scripts flag or a new model family to a kohya_gui training tab (LoRA, DreamBooth, fine-tune, textual inversion, LeCo, Anima LLLite), or when a flag that exists upstream is missing from the GUI.
---

# Add a training option

A field has to reach sd-scripts, be saved in presets, and survive a reload. The steps below wire all three. Do them in order.

## Add one flag

1. Find the flag in the target script's parser and note its `dest`, type, `choices` and default: `grep -rn "<flag>" sd-scripts/library/args.py sd-scripts/<script>.py`. The TOML key is the `dest`, with underscores.
2. Put the widget in the shared group that fits, so every tab that needs it gets it. Common options go in `kohya_gui/class_basic_training.py` or `kohya_gui/class_advanced_training.py`. Family options go in that family's group (`class_flux1.py`, `class_sd3.py`, `class_anima.py`, `class_lumina.py`, `class_hunyuan_image.py`, `class_sdxl_parameters.py`). Read the default with `self.config.get("<section>.<name>", <default>)` and add the same key to `config example.toml` if the section has one.
3. In each tab that offers the option (`kohya_gui/lora_gui.py`, `dreambooth_gui.py`, `finetune_gui.py`, `textual_inversion_gui.py`), add the name at the same position in four places: the `save_configuration` signature, the `open_configuration` signature, the `train_model` signature, and the `FIELD_REGISTRY` list as `("<name>", <group>.<widget>)`. The registry order must equal the signature order, and the tab's test fails when it does not.
4. In `train_model`, add the key to `config_toml_data` under the exact `dest`. Gate it on the family checkbox when only some families accept it, and give `None` when it does not apply: the dict drops `""`, `False` and `None`. Never send a key the target script does not declare.
5. Add a test beside the tab's test file in `tests/` that sets the field, runs `train_model` through the helpers in `tests/conftest.py`, and asserts the TOML key and value.
6. Add translations to `localizations/zh-CN.json` and `zh-TW.json`, keyed by the exact English label and info text. Skip a language you cannot write.

## Add a model family

1. Read the new script's `setup_parser()` first. List its arguments before designing the group.
2. Create `kohya_gui/class_<family>.py` that follows `class_lumina.py`, add a family checkbox to `kohya_gui/class_source_model.py`, and route the script name in the tab's script selection (in `lora_gui.py`, the chain that appends `sd-scripts/<script>.py` to `run_cmd`).
3. Add the family's fields as in "Add one flag". Gate every family key on its checkbox.
4. Register the family in `tests/test_preset_commands.py`: a `FAMILIES` entry for the tab, and a `LORA_TYPE_FAMILY` entry when it adds a LoRA type. A new tab goes in `TABS`.
5. Add a preset under `presets/<tab>/` only when a known-good set of values exists. The preset check picks it up by itself.

## Done when

- `uv run pytest -q tests/test_preset_commands.py` passes with no new `KNOWN_MISMATCHES` entry. Add one only for a real mismatch you cannot fix, with the reason.
- `uv run pytest -q tests/ test/test_allowed_paths.py` passes.
- The new test fails without your change and passes with it.
- Saving a config and reopening it restores the value, and the `print_only` command shows the flag in the TOML.
- `uv run black --check` is clean on the changed files.
