# tools/

## Purpose

Standalone CLI scripts for dataset prep, model/LoRA conversion, and one-off maintenance tasks. Independent of the Gradio app — each script runs with `uv run python tools/<script>.py`.

## Ownership

Utility layer. Only a few scripts back a GUI tab: `caption.py`, `caption_florence2.py`, `group_images.py`, `lcm_convert.py`, `lycoris_locon_extract.py`, `merge_lycoris.py` and `sample_images.py`. A change to their command line must change the matching `kohya_gui/*_gui.py` in the same PR.

## Local Contracts

- Each script is self-contained with its own argparse CLI — no shared entry point or package `__init__.py`.
- Several scripts import sd-scripts' `library` package (for example `resize_lora.py` and `lycoris_locon_extract.py`), so they need the project environment. Run them with `uv run`.
- `lycoris_utils.py` holds LyCORIS helper functions. No script imports it today. Check for callers before you change or delete it.
- Image dataset scripts (`crop_images_to_n_buckets.py`, `group_images.py`, `group_images_recommended_size.py`, `create_txt_from_images.py`, `rename_depth_mask.py`) operate in place on a target folder passed via CLI arg — they mutate/rename files, so treat them as destructive unless run with a `--dry-run`-style flag where supported.
- Model/LoRA conversion and merge scripts (`extract_locon.py`, `extract_loha_from_model.py`, `extract_lora_from_models-new.py`, `extract_model_difference.py`, `merge_lycoris.py`, `resize_lora.py`, `prune.py`, `lcm_convert.py`) read/write `.safetensors` files and should not modify inputs in place — always write to a new output path.

- `sample_images.py` makes a trained LoRA's sample images without training (the v2 LoRA tab's Make sample images, `kohya_gui_v2/sample_images.py`). It runs the `NetworkTrainer` subclass of a `*train_network.py` script on a one-image stub dataset with the LoRA as `network_weights`, samples at step 0 and stops (`SamplingDone`): nothing is trained or saved. It parses `--lora` and `--work_dir` and gives the rest to the script's own `setup_parser()` through `sys.argv`, because `read_config_from_file` parses it again. `apply_overrides` resets what only a training needs to the script's parser defaults (dataset and optimizer settings by what `library.args` adds, the rest by a list): a new training-only argument that can fail a one-step run goes in `RESET_TO_DEFAULT`. The network comes from the LoRA's own metadata, but only a module in `NETWORK_MODULES` (a test keeps it equal to what `lora_derivations.py` can pick) is ever imported. A trainer that returns before sampling, or a LoRA with no module in the network, is exit code 1. `tests/test_sample_images_tool.py` covers it with a fake trainer; the CPU smoke case runs it for real.

## Work Guidance

- New one-off maintenance scripts belong here, not in `kohya_gui/`, unless they need a GUI tab.
- Keep LyCORIS format logic in one place instead of copying it into each script.

## Verification

`tests/test_resize_lora_model.py` covers `resize_lora.py`, `tests/test_florence2_caption.py` covers `caption_florence2.py` and `tests/test_sample_images_tool.py` covers `sample_images.py`. Nothing else here has a test, so verify any other script by hand against a sample model or dataset, and add a test when you fix a bug in one.

## Child DOX Index

None — no subdirectories with independent scope.
