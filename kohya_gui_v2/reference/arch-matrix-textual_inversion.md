# Architecture Matrix — Textual Inversion tab (`kohya_gui/textual_inversion_gui.py`)

Extracted 2026-07-11 by reading `train_model()` (lines 398–962) and the
`ti_tab()` `FIELD_REGISTRY` (lines 1145–1307) on branch
`feat/gradio-6.17.3-info-tooltip` @ `ee9fc17`. Confirmed against
`D:\kohya_ss\sd-scripts\train_textual_inversion.py` and
`D:\kohya_ss\sd-scripts\sdxl_train_textual_inversion.py` (both exist in the
submodule).

## 1. Architecture selector → sd-scripts entry script

This tab has exactly **one** branch point (`train_model`, lines 743–746):

| Architecture selector | sd-scripts entry script invoked | Notes |
|---|---|---|
| `source_model.sdxl_checkbox` **unchecked** (`sdxl=False`) | `sd-scripts/train_textual_inversion.py` | Also the path for SD1.x/SD2.x. `v2` and `v_parameterization` checkboxes (also from `SourceModel`) do **not** change which script runs — they are plain TOML flags (`v2`, `v_parameterization`) consumed by `train_textual_inversion.py` itself to select SD1.x vs SD2.x behavior internally. |
| `source_model.sdxl_checkbox` **checked** (`sdxl=True`) | `sd-scripts/sdxl_train_textual_inversion.py` | `SDXLParameters` block (`disable_mmap_load_safetensors`, `sdxl_no_half_vae` → TOML `no_half_vae`) becomes visually relevant; the GUI does not hide these fields from the emitted TOML when `sdxl` is off — see §3. |

Only **two** architectures are supported by this tab: `sd_v1v2` (implicit,
non-SDXL) and `sdxl`. There is no Flux/SD3/Lumina/Anima/Hunyuan branch in
this file — unlike LoRA/DreamBooth/Finetune, TI has no model-checkbox row
beyond `sdxl`.

## 2. `config_toml_data` keys

The dict literal is built at lines 759–896 (113 keys), then filtered to drop
any value in `["", False, None]` (lines 898–904), then **one key is
re-inserted unconditionally after the filter**: `max_data_loader_n_workers`
(line 906) — this is the only key guaranteed to survive even when falsy
(`0`). Total distinct TOML keys emitted by this tab: **114**.

Legend for "Arch gating": *universal* = written regardless of `sdxl`;
*sdxl-only (soft)* = sourced from a widget that's part of the SDXL-specific
`SDXLParameters` block but the code has no `if sdxl:` guard around emitting
the key — it is emitted with its (harmless/default) value even when `sdxl`
is unchecked, since it's simply excluded by the falsy-filter in that case.

| TOML key | GUI variable (if different) | Arch gating | Special-handling notes |
|---|---|---|---|
| `adaptive_noise_scale` | — | universal | `None` if GUI value `== 0` |
| `async_upload` | — | universal | — |
| `bucket_no_upscale` | — | universal | — |
| `bucket_reso_steps` | — | universal | — |
| `cache_latents` | — | universal | — |
| `cache_latents_to_disk` | — | universal | — |
| `caption_dropout_every_n_epochs` | — | universal | forced `int()` |
| `caption_extension` | — | universal | — |
| `clip_skip` | — | universal | `None` if `== 0` |
| `color_aug` | — | universal | — |
| `dataset_config` | — | universal | when set, skips the folder-scan `max_train_steps` calculation (see §3) |
| `disable_mmap_load_safetensors` | `sdxl_params.disable_mmap_load_safetensors` | sdxl-only (soft) | — |
| `dynamo_backend` | `accelerate_launch.dynamo_backend` | universal | accelerate-launch arg, also duplicated onto CLI via `AccelerateLaunch.run_cmd` |
| `enable_bucket` | — | universal | — |
| `epoch` | — | universal | forced `int()` |
| `flip_aug` | — | universal | — |
| `full_fp16` | — | universal | — |
| `gradient_accumulation_steps` | — | universal | forced `int()` |
| `gradient_checkpointing` | — | universal | — |
| `huber_c` | — | universal | — |
| `huber_scale` | — | universal | — |
| `huber_schedule` | — | universal | — |
| `huggingface_repo_id` | — | universal | — |
| `huggingface_token` | — | universal | — |
| `huggingface_repo_type` | — | universal | — |
| `huggingface_repo_visibility` | — | universal | — |
| `huggingface_path_in_repo` | — | universal | — |
| `init_word` | — | universal | required — GUI blocks train if empty (line 598–600) |
| `ip_noise_gamma` | — | universal | `None` if `== 0` |
| `ip_noise_gamma_random_strength` | — | universal | — |
| `keep_tokens` | — | universal | forced `int()` |
| `learning_rate` | — | universal | — |
| `logging_dir` | — | universal | — |
| `log_config` | — | universal | — |
| `log_tracker_name` | — | universal | — |
| `log_tracker_config` | — | universal | — |
| `loss_type` | — | universal | — |
| `lr_scheduler` | — | universal | — |
| `lr_scheduler_args` | — | universal | **derived**: `str(lr_scheduler_args).replace('"','').split()` — see §3 |
| `lr_scheduler_num_cycles` | — | universal | **derived**: `int(value)` if not `""`, else falls back to `int(epoch)` |
| `lr_scheduler_power` | — | universal | — |
| `lr_scheduler_type` | — | universal | `None` if `""` |
| `lr_warmup_steps` | — | universal | **derived** pre-dict (lines 699–708) from `lr_warmup` (percent) and `lr_warmup_steps` (absolute) — see §3 |
| `max_bucket_reso` | — | universal | — |
| `max_timestep` | — | universal | `None` if `== 0` |
| `max_token_length` | — | universal | forced `int()` |
| `max_train_epochs` | — | universal | `None` if `int(value) == 0` |
| `max_train_steps` | — | universal | **derived** pre-dict — folder-scan-based auto-calc when `== 0` and no `dataset_config`; see §3. Final dict value `None` if `int() == 0` |
| `mem_eff_attn` | — | universal | — |
| `metadata_author` | — | universal | — |
| `metadata_description` | — | universal | — |
| `metadata_license` | — | universal | — |
| `metadata_tags` | — | universal | — |
| `metadata_title` | — | universal | — |
| `min_bucket_reso` | — | universal | forced `int()` |
| `min_snr_gamma` | — | universal | `None` if `== 0` |
| `min_timestep` | — | universal | `None` if `== 0` |
| `mixed_precision` | `accelerate_launch.mixed_precision` | universal | — |
| `multires_noise_discount` | — | universal | — |
| `multires_noise_iterations` | — | universal | `None` if `== 0` |
| `no_half_vae` | `sdxl_params.sdxl_no_half_vae` | sdxl-only (soft) | — |
| `no_token_padding` | — | universal | — |
| `noise_offset` | — | universal | `None` if `== 0` |
| `noise_offset_random_strength` | — | universal | — |
| `noise_offset_type` | — | universal | — |
| `num_vectors_per_token` | — | universal | forced `int()` |
| `optimizer_type` | `optimizer` | universal | renamed |
| `optimizer_args` | — | universal | **derived**: same string→list parse as `lr_scheduler_args` |
| `output_dir` | — | universal | — |
| `output_name` | — | universal | — |
| `persistent_data_loader_workers` | — | universal | forced `int()` |
| `pretrained_model_name_or_path` | — | universal | — |
| `prior_loss_weight` | — | universal | — |
| `random_crop` | — | universal | — |
| `reg_data_dir` | — | universal | used only for folder-scan step-count doubling (`reg_factor`), not a TI-specific arg per se |
| `resolution` | `max_resolution` | universal | renamed |
| `resume` | — | universal | — |
| `resume_from_huggingface` | — | universal | — |
| `sample_every_n_epochs` | — | universal | `None` if `== 0` |
| `sample_every_n_steps` | — | universal | `None` if `== 0` |
| `sample_prompts` | — | universal | **derived**: `create_prompt_file(sample_prompts, output_dir)` — writes prompt text to a file, TOML value is the resulting file path, not the raw textbox content |
| `sample_sampler` | — | universal | — |
| `save_every_n_epochs` | — | universal | `None` if `== 0` |
| `save_every_n_steps` | — | universal | `None` if `== 0` |
| `save_last_n_steps` | — | universal | `None` if `== 0` |
| `save_last_n_steps_state` | — | universal | `None` if `== 0` |
| `save_last_n_epochs` | — | universal | `None` if `== 0` |
| `save_last_n_epochs_state` | — | universal | `None` if `== 0` |
| `save_model_as` | — | universal | — |
| `save_precision` | — | universal | — |
| `save_state` | — | universal | — |
| `save_state_on_train_end` | — | universal | — |
| `save_state_to_huggingface` | — | universal | — |
| `scale_v_pred_loss_like_noise_pred` | — | universal | — |
| `sdpa` | `xformers` (dropdown) | universal | **derived**: `True` if `xformers == "sdpa"` else `None` — see §3 (one widget → two keys) |
| `seed` | — | universal | `None` if `int(value) == 0` |
| `shuffle_caption` | — | universal | — |
| `skip_cache_check` | — | universal | — |
| `token_string` | — | universal | required — GUI blocks train if empty (line 594–596) |
| `train_batch_size` | — | universal | — |
| `train_data_dir` | — | universal | required unless `dataset_config` set |
| `log_with` | — | universal | — |
| `v2` | — | universal | selects SD1.x vs SD2.x behavior *inside* `train_textual_inversion.py`; irrelevant when `sdxl=True` but still emitted |
| `v_parameterization` | — | universal | see `v2` note |
| `v_pred_like_loss` | — | universal | `None` if `== 0` |
| `vae` | — | universal | — |
| `vae_batch_size` | — | universal | `None` if `== 0` |
| `wandb_api_key` | — | universal | — |
| `wandb_run_name` | — | universal | **derived**: falls back to `output_name` if `""` |
| `weights` | — | universal | path to existing embedding to resume from |
| `use_object_template` | `template` (dropdown) | universal | **derived**: `True` if `template == "object template"` else `None` — see §3 |
| `use_style_template` | `template` (dropdown) | universal | **derived**: `True` if `template == "style template"` else `None` — see §3 |
| `xformers` | `xformers` (dropdown) | universal | **derived**: `True` if `xformers == "xformers"` else `None` — companion of `sdpa` above |
| `max_data_loader_n_workers` | — | universal | re-inserted **after** the falsy filter (line 906) — the only key guaranteed present even at value `0`; forced `int()`, defaults to `0` if `""`/`None` |

Keys with **no** TOML entry despite having a GUI widget/`train_model`
parameter (see §3 for why): `stop_text_encoder_training_pct`, `model_list`
(explicitly marked "unused here" in code comment, line 460),
`additional_parameters` (goes to CLI, not TOML — see §3),
`num_processes`/`num_machines`/`multi_gpu`/`gpu_ids`/`main_process_port`/
`num_cpu_threads_per_process`/`dynamo_mode`/`dynamo_use_fullgraph`/
`dynamo_use_dynamic`/`extra_accelerate_launch_args` (these are
accelerate-**launch** CLI flags built by `AccelerateLaunch.run_cmd`, not
TOML keys — `dynamo_backend` and `mixed_precision` are the only
accelerate-launch-sourced values that are *also* duplicated into the TOML).

## 3. Derived/composite fields

Fields whose TOML value is not a direct 1:1 copy of one GUI widget:

- **`lr_warmup_steps`** (lines 699–708) — combines two widgets:
  `lr_warmup` (percentage) and `lr_warmup_steps` (absolute step count). If
  `lr_warmup_steps > 0` it wins (and a warning is logged if `lr_warmup` was
  also set); else if `lr_warmup != 0` it's computed as `lr_warmup / 100`;
  else `0`.
- **`max_train_steps`** (lines 607–696) — if `dataset_config` is set, the
  folder-scan calculation is skipped entirely and the raw widget value is
  used (with `0` meaning "let sd-scripts default to 1600"). Otherwise, when
  `max_train_steps == 0`, it is computed by scanning `train_data_dir`
  subfolders named `<repeats>_<name>`, counting images
  (`.jpg/.jpeg/.png/.webp`) per folder, multiplying `repeats * num_images`,
  summing, doubling if `reg_data_dir` is set (`reg_factor = 2`), then
  `ceil(total_steps / train_batch_size / gradient_accumulation_steps *
  epoch * reg_factor)`.
- **`lr_scheduler_args`** / **`optimizer_args`** — free-text widgets holding
  space-separated `key=value` strings; both go through the same transform
  `str(value).replace('"', "").split()` to become a TOML array of strings.
- **`sample_prompts`** — the raw multi-line prompt textbox content is passed
  through `create_prompt_file(sample_prompts, output_dir)`, which writes it
  to a file under `output_dir` and returns that file's path; the TOML value
  is the path, not the textbox text.
- **`xformers` / `sdpa`** — a single dropdown widget (`xformers`, choices
  presumably include `"xformers"`, `"sdpa"`, and others/none) fans out into
  **two independent boolean TOML keys**: `xformers = True` only if the
  dropdown is `"xformers"`; `sdpa = True` only if `"sdpa"`; any other choice
  yields `None` for both (dropped by the falsy filter).
- **`template`** — a 3-choice dropdown (`"caption"`, `"object template"`,
  `"style template"`) fans out into **two boolean TOML keys**:
  `use_object_template` and `use_style_template`, mutually exclusive;
  `"caption"` yields `None`/`None` (both dropped).
- **`wandb_run_name`** — falls back to `output_name` when the widget is
  empty.
- **`lr_scheduler_num_cycles`** — falls back to `epoch` when the widget is
  `""`.
- **TI-specific token/embedding-init fields** (flag for the new registry —
  these are the widgets unique to this tab, not shared with LoRA/DB/FT):
  - `token_string` — the placeholder token being trained (e.g. `<my-style>`
    conceptually, though the field hint shows `eg: cat`); **required**,
    blocks training if empty.
  - `init_word` — the word used to seed/initialize the new token's
    embedding vector(s); **required** (defaults to `"*"` in the widget but
    the GUI still errors if the field is somehow made empty), blocks
    training if empty.
  - `num_vectors_per_token` — slider (1–75) controlling how many embedding
    vectors the new token expands to; forced `int()`.
  - `weights` — optional path to an existing `.pt`/`.ckpt`/`.safetensors`
    embedding file to resume/continue training from (populated via a
    folder-scanning dropdown + refresh button + file-picker, not a plain
    textbox).
- **`stop_text_encoder_training_pct`** — present as a `train_model`
  parameter and as a `BasicTraining.stop_text_encoder_training` widget, and
  is explicitly commented out of `config_toml_data` (lines 714–717,
  879–880): *"neither `train_textual_inversion.py` nor
  `sdxl_train_textual_inversion.py` accept it"* — it is calculated/logged
  nowhere and never reaches the TOML. It **is** still preserved in the
  JSON save/open round-trip via a param-name alias
  (`_TRAIN_TO_CONFIG_ALIASES = {"stop_text_encoder_training_pct":
  "stop_text_encoder_training"}`, lines 1325–1331) purely so the widget's
  JSON persistence key matches the historical config schema — this is a
  JSON-layer alias only, not a TOML key, and the new registry's importer
  should treat it as `gui_only=True` with no TOML target.
- **`model_list`** — GUI-only widget (model family picker used for
  autofill/labels elsewhere), explicitly marked with an inline comment as
  unused by `train_model` (line 460) despite being a required positional
  parameter of the function (kept only for the shared function-signature
  contract with other tabs).
- **`additional_parameters`** — not part of `config_toml_data` at all; it is
  appended directly onto the `accelerate launch` CLI command as a raw extra
  argument string via `run_cmd_advanced_training(run_cmd, additional_parameters=...)`
  (line 926–931), bypassing the TOML file entirely.
- **Falsy-drop filter** (lines 898–904) — the entire dict is filtered to
  remove any value `in ["", False, None]` *before* `max_data_loader_n_workers`
  is force-added back. This means every plain boolean TOML key (e.g.
  `cache_latents`, `flip_aug`, `shuffle_caption`) is **omitted from the file
  entirely when `False`** rather than written as `false` — the sd-scripts
  parser's default for that arg must be `False`/absent-safe. Numerous
  numeric fields use an explicit `if value != 0 else None` guard for the
  same reason (to omit rather than write a literal `0`), which is the same
  "documented falsy pitfall" flagged in the wargame plan for the LoRA tab —
  it is present here too and should be captured by the registry's
  `keep_if_falsy` mechanism designed in Move 3.
