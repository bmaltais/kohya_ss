# kohya_gui/

## Purpose

Gradio UI package that builds every tab in the kohya_ss app and translates form inputs into `sd-scripts` CLI invocations. Owned by the root `AGENTS.md`; see it for submodule and dependency rules.

## Ownership

Part of the GUI front end. No files here belong to `sd-scripts`. This package only calls it as a subprocess and does not import its internals.

## Local Contracts

- `<feature>_gui.py` files (e.g. `lora_gui.py`, `dreambooth_gui.py`, `finetune_gui.py`) each build one Gradio tab and are self-contained entry points.
- `class_*.py` files are shared, stateful widget groups reused across multiple tabs (e.g. `class_basic_training.py`, `class_advanced_training.py`, `class_source_model.py`, `class_folders.py`, `class_accelerate_launch.py`) — extend these instead of duplicating widget layout in a feature file.
- `common_gui.py` holds shared helpers (path pickers, config load/save, validation) used across both `class_*` and `*_gui.py` files — put new cross-tab utilities here, not in a feature file.
- `command_runner.py` runs one long command with no widget and no Gradio import: `CommandRunner` (start, kill the process tree, wait and report how it ended), the output tee and `kill_process_tree`. `class_command_executor.py` is its tab part: `CommandExecutor(CommandRunner)` adds the Start and Stop buttons and the failure dialog, and training tabs hand their command to it. The v2 training queue (`kohya_gui_v2/training_queue.py`) uses the runner directly. The merge, resize, Convert LoRA format, LoRA post-hoc EMA and Florence-2 caption tabs run through `ToolRunner` (`class_tool_runner.py`: `Popen` plus a Stop button that kills the process tree with the same `kill_process_tree` as `CommandExecutor`). The other caption tabs and the convert and extract tabs still call `subprocess.run` directly with an argv list. Every subprocess call takes an argv list and no shell.
- Each training tab keeps a `FIELD_REGISTRY` list of `(name, component)` pairs. Its order must equal the parameter order of `save_configuration`, `open_configuration` and `train_model`, and the tab's test checks it. Add a field in all four places (the `add-training-option` skill has the steps).
- `train_model` writes its settings to a TOML file (`config_toml_data`, then `write_toml_config` in `common_gui.py`) and passes it with `--config_file`. The dict drops `""`, `False` and `None`, so a key that is `None` is not sent. Every key must be a `dest` of the target script's parser. Write TOML with `dump_toml` (`toml_dump.py`), never `toml.dump`: that one breaks Windows paths with `\x` in them.
- A training command starts with `ACCELERATE_LAUNCH` (`accelerate_command.py`), in both GUIs. Never run the `accelerate` console script or `uv run accelerate`: Windows Smart App Control blocks the unsigned `.exe` (#3723).
- `redaction.py` hides secret values. Anything that logs, prints or saves settings must pass them through it.
- `launcher_common.py` holds what `kohya_gui.py` and the classic GUI (`classic_ui.py`) share: the argument parser, startup, launch parameters, the exposure warning and the launch call. A launcher change goes here, so both stay equal.
- `class_gui_config.py` reads the user's `config.toml` defaults. `class_configuration_file.py` is the widget that picks a saved settings file. `SaveConfigFile` in `common_gui.py` writes the JSON files under `presets/`, and each tab's `open_configuration` reads them. Do not write a second serializer.
- `localization.py` / `localization_ext.py` load the translation files in `localizations/`. A file maps an English label to its translation.

## Work Guidance

- When adding a new training method tab, follow the existing `*_gui.py` + shared `class_*` composition pattern rather than inlining a monolithic tab.
- Keep widget classes decoupled from each other; compose them inside the feature file instead of having one `class_*` reach into another.

## Verification

- Unit tests for this package live in `tests/` (run `uv run pytest tests/`); smoke-test new or changed tabs by launching the GUI (`./gui-uv.sh` / `gui-uv.bat`) and exercising the tab.
- **Launching as an agent (non-interactive/background shell):** use the same invocation as the `gui-uv.*` launcher scripts, not a bare `uv run python kohya_gui.py`:
  - Cross-platform baseline (matches `gui-uv.sh`): `uv run kohya_gui.py`
  - Windows (matches `gui-uv.bat`): add `--link-mode=copy --index-strategy unsafe-best-match` before the script name, i.e. `uv run --link-mode=copy --index-strategy unsafe-best-match kohya_gui.py`
  When stdout is piped to a background-process log file (not a TTY), Python buffers it — the `* Running on local URL: ...` line may not appear in the log for a long time even though the server is already up. Don't treat a quiet log as a hang: poll the HTTP endpoint instead (`curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/`, expect `200`) rather than grepping the log for the ready banner.

## Child DOX Index

None — no subdirectories with independent scope.
