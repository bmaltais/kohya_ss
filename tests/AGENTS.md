# tests/

## Purpose

Pytest/unittest regression suite for `kohya_gui/` behavior that's cheap to isolate (no GPU, no model weights).

## Ownership

Mirrors `kohya_gui/` — tests here target that package's pure-Python logic (e.g. `class_tensorboard.py`'s AVX/tensorboard-availability detection).

## Local Contracts

- Name a test file after the module or the feature it covers (`test_<module>.py`, or `test_<feature>.py` when one change spans several modules, as `test_tool_runner.py` and `test_merge_ratio_sliders.py` do); do not split or rename a file only to match a module. Use `importlib.reload` on the target module inside each test when the module has import-time side effects that need re-triggering under different mocked conditions (see `test_tensorboard_visibility.py`).
- Mock external/environment dependencies (`shutil.which`, `cpuinfo.get_cpu_info`, hardware/OS checks) — this suite must run without a GPU or real tensorboard/cpuinfo state.
- Distinct from `test/` (singular) at the repo root, which holds manual end-to-end scratch fixtures and outputs, not unit tests — see `test/AGENTS.md`.

- `test_preset_commands.py` is the layer-1 command check of #3621: it drives each training tab's own print-command entry for every shipped preset, the tab defaults and every LoRA type, then checks the command and TOML against the target sd-scripts script's `setup_parser()`. It needs the `sd-scripts` submodule checked out. A new tab goes in `TABS`; a preset under `presets/<tab>/` is picked up by itself. A mismatch that is a real bug to triage goes in `KNOWN_MISMATCHES` (strict xfail, with the reason); a key the GUI consumes itself that never reaches sd-scripts goes in `GUI_ONLY_TOML_KEYS`.

## Smoke runner (`tests/smoke/`, layer 2 of #3621)

Opt-in GPU runs that prove each training mode still starts and trains 4 steps: `uv run pytest -m smoke tests/smoke` (a plain `pytest tests/` deselects them). One run at a time, about 9 minutes for the whole matrix on a 24 GB card (Flux is 2 of them when its 24 GB file is not in the page cache). It needs network the first time (sd-scripts fetches the CLIP tokenizers).

- `matrix.py` is the table: one `Case` per run, in the GUI's own field names, on top of `SMOKE_BASE` (4 steps, 128 px, batch 1, no sampling) and the family's fields. `Env("KOHYA_SMOKE_X")` reads a path from the environment and skips the case when it is unset. The command comes from the tab's print-command entry (`test_preset_commands.print_command`, the layer-1 path), then runs for real. `commands.py` builds it either way: `v1_argv` (layer 1) or `v2_argv`, which calls the `do_train(architecture, True, ...)` of the v2 tab's Blocks, the function v2's Print button runs (field names renamed for v2, launcher swapped for the real `accelerate`).
- Models: sd-scripts builds SD1/SDXL/Flux from fixed architectures, so the tiny `hf-internal-testing` pipes do not train; every family needs a real checkpoint. Variables: `KOHYA_SMOKE_SD15`, `KOHYA_SMOKE_SDXL` (single-file checkpoints), `KOHYA_SMOKE_FLUX` (bf16 `flux1-dev.safetensors`), `KOHYA_SMOKE_FLUX_AE`, `KOHYA_SMOKE_FLUX_CLIP_L`, `KOHYA_SMOKE_FLUX_T5XXL`. No local model, no case: SD3, Anima, Lumina, HunyuanImage and MOSS are not in the matrix yet. Add one with a `FAMILY_*` dict and a row.
- The CPU case (`cpu-sd15-lora`, marker `cpu`) needs no GPU and no download: `random_sd15.py` writes a random-init SD1.5 single-file checkpoint through sd-scripts' own saver (2 GB, about 30 s), and the case trains 4 steps at 64 px in fp32 (no mixed precision, xformers or bitsandbytes), with `CUDA_VISIBLE_DEVICES=""` so a GPU box runs it on the CPU too. Run it alone with `uv run pytest -m "smoke and cpu" tests/smoke` (about 45 s locally). CI runs it on ubuntu and windows (`.github/workflows/tests.yml`); it is the only place the Windows launch path (`accelerate.exe`, a dataset path with spaces, the console encoding) is exercised.
- Each run asserts exit code 0, 4 steps with a finite loss, the output file, and its contents: LoRA keys and rank (`network_dim`, plus the conv rank in `other_ranks`) and a load-back through the network module's own `create_network_from_weights` on the family's architecture built without weights (no missing or extra key); a model save keeps the base checkpoint's keys and shapes; a textual-inversion file is `emb_params` with `num_vectors` rows.
- v2 runs: `V2_CASES` in `matrix.py` (the CPU case and one LoRA per family, ids `v2-<case>`, marker `v2`) run a second time through `v2_argv`: `uv run pytest -m "smoke and v2" tests/smoke` (about 3 minutes on a 24 GB card; the v2 CPU case is also in `-m "smoke and cpu"`, so CI runs it). `tests/test_v2_smoke_commands.py` (no GPU, in the normal suite) builds every matrix case both ways and requires the same script, arguments and TOML keys; each allowed difference is listed there with its reason (`DELIBERATE`, or a rule: v2 sends the trainer's default, v1 an empty list, v2 a 0 for "off").
- A known failure is a strict xfail with its reason (`load_xfail` on the case): today the LyCORIS LoKr load-back. Fixing it fails the run until the entry is removed.
- The dataset is `fixtures/img with spaces/1_smoke subject` (4 captioned 128 px images, so path quoting is exercised). `dataset_config.toml` and `finetune_metadata.json` feed the fine-tune case, `leco_prompts.toml` the LECO case.

## Browser tests (`tests/browser/`)

Opt-in headless-Chromium checks of the v2 GUI (`kohya_gui_v2.py`): `uv run pytest -m browser tests/browser` (about 4 minutes for 30 tests; a plain `pytest tests/` deselects them, like `smoke`). They assert what a person sees: real DOM visibility (an element has a layout box), not Gradio's config. Cover per-tab default-architecture fields, switching the architecture, the live filter and its three ways of clearing, console errors, and one end-to-end run per training tab.

- `conftest.py` registers the `browser` marker and holds the fixtures. `gui_url` (session scope) launches `kohya_gui_v2.py --headless` on a free localhost port with `GRADIO_ANALYTICS_ENABLED=False`, an unbuffered log and a config path that does not exist (never the user's `config.toml`), waits for the ready line Gradio's `launch()` prints (no fixed sleep) and kills it by PID at the end. `page` is a fresh page per test; a console error or uncaught page error fails the test. `first_view_page` is the module's one shared page, put back in its first view before each test (LoRA tab, only Essentials open, 1400 px, scrolled to the top).
- A test that only looks goes in `test_v2_gui_views.py` (shared page, the module's `page` fixture is `first_view_page`); a test that changes a value, the architecture or the page goes in `test_v2_gui_browser.py` (fresh page, about 5 s to load). Do not leave state behind on the shared page that `reset_first_view` does not undo.
- `test_v2_e2e_train_commands.py` is the newcomer path per tab (LoRA, DreamBooth, Finetune, Textual Inversion, LeCo, Anima LLLite): open the tab, pick an architecture (the default and one other where there is a choice), type the model, the smoke fixture dataset, an output folder and the tab's task fields, press Print, read the command from v2's toast and the run TOML from the output folder. It asserts the architecture's script, the typed values in the TOML, and that the command line and TOML parse with the script's own `setup_parser()` (layer 1's `cli_problems` / `toml_problems`). A new tab or architecture is a row in `RUNS`.
- Playwright for Python (a dev dependency, pinned to a release whose Chromium build is the one already cached: `uv run playwright install chromium` fetches it). One GUI launch per run; keep the run short by sharing a page across read-only tests, not by raising timeouts.
- Gradio renders a closed accordion's fields only when it is opened, and a hidden component not at all. Open the sections (`open_sections`) before listing visible fields, and poll for a state (`eventually`) after an action rather than sleeping.
- The first-view rules (Essentials table, scheduler knobs, one VAE field, hidden fields, the single-choice architecture, tab descriptions, no Preview tab) are unit-tested in `test_v2_first_view.py`; the browser tests cover what shows on load, the sticky action bar and a scheduler switch.
- W7b (density and wording): rows packed by width, radios, sentence-case labels, help, sliders and placeholders are unit-tested in `test_v2_density.py`. The browser tests cover the default LoRA page height (at most 1.3 times v1's 1,370 px, measured in the same harness), no empty bands on sdxl, paths readable at 800 px, the filter's clear button inside its box and the Browse buttons (the one test that starts a second GUI without `--headless`, `desktop_gui_url`, so the buttons exist; it never clicks one).
- W7c (v1's aids): `test_v2_aids.py` builds the Blocks (never launches them) and checks the Utilities, LoRA tools and Guides tabs, Dataset Preparation filling the v2 folder fields (v1's helper on a tmp dir), every preset loading through `load_form_file`, the Tensorboard wiring, the architecture-suggestion rule table (positive and negative) and the LR warmup help. The browser tests cover the new tabs rendering, a preset changing visible fields, the suggestion showing without touching Architecture, and the Tensorboard buttons existing (never clicked: a click starts a real Tensorboard). The GUI is slower to load with v1's tabs in it (about 4.7 s a page, v1 itself 6 s), which is why read-only tests share a page.
- `test_v2_finetune_prep.py` covers the Finetune tab's Dataset Preparation (`kohya_gui_v2/finetune_prep.py`): the argv against the caption script's own parser, the checks before it runs, success replacing the file and filling `in_json`, a failed or stopped run leaving both alone (a fake runner), and one real run of the script on a tmp folder (stale entries do not survive). The browser test for the accordion is the last one in `test_v2_gui_views.py`.
- `test_v2_form_review_fixes.py` holds the fixes for Greptile's review of the v2 form (LyCORIS rank cap, custom dropdown values, presets that omit paths, help wording, the architecture hint, legacy imports, `sync_gap_reference --check`). It also regenerates each `kohya_gui_v2/tabs/*_fields_generated.py` with its `scripts/gen_*_fields.py` (Black-formatted) into a tmp folder and requires the committed file byte for byte: change a generated file through the generator's tables, never by hand.
- Visibility rules that need no browser (`kohya_gui_v2/visibility.py`, the per-architecture LoRA types, the `v2` scoping) are unit-tested in `test_v2_visibility.py`.

## Work Guidance

- New pure-logic additions to `kohya_gui/` (config parsing, capability detection, validation helpers) should get a unit test here rather than only being smoke-tested through the GUI.

## Verification

- Run with `uv run pytest tests/`.

## Child DOX Index

None.
