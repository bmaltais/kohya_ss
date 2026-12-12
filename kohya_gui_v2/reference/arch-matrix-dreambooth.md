# Architecture Matrix — DreamBooth Tab (`kohya_gui/dreambooth_gui.py`)

Extracted by reading `dreambooth_gui.py` in full (1686 lines), branch `feat/gradio-6.17.3-info-tooltip` @ `ee9fc17`. Source of truth for the `config_toml_data` dict lives in `train_model()`, lines 935–1145 (dict literal) and 1148–1155 (falsy-drop filter). Architecture selection lives at lines 875–882. GUI-name → TOML-key mapping is cross-checked against `FIELD_REGISTRY` (lines 1337–1558), which is the tab's own order-of-truth for save/open/train wiring.

All four sd-scripts entry scripts referenced below were confirmed to exist under `D:\kohya_ss\sd-scripts\`: `train_db.py`, `sdxl_train.py`, `sd3_train.py`, `flux_train.py`.

## 1. Architecture selector → sd-scripts entry script

Selection is a plain `if/elif/elif/else` chain (`dreambooth_gui.py:875-882`), evaluated in this priority order — note `sdxl` is checked *before* `sd3_checkbox`/`flux1_checkbox`, so if a caller somehow set more than one flag true, `sdxl` wins.

| Priority | Architecture selector (exact condition) | sd-scripts entry script | Notes |
|---|---|---|---|
| 1 | `sdxl == True` (checkbox: `source_model.sdxl_checkbox`) | `sd-scripts/sdxl_train.py` | SDXL DreamBooth. |
| 2 | `sdxl == False` and `sd3_checkbox == True` (`source_model.sd3_checkbox`) | `sd-scripts/sd3_train.py` | Stable Diffusion 3 / 3.5. |
| 3 | `sdxl == False`, `sd3_checkbox == False`, `flux1_checkbox == True` (`source_model.flux1_checkbox`) | `sd-scripts/flux_train.py` | FLUX.1. |
| 4 (else) | none of the above (implicitly: SD1.x/2.x, gated by `v2`/`v_parameterization` checkboxes which do NOT affect script choice) | `sd-scripts/train_db.py` | Default/base case — covers SD1.5 and SD2.x (the `v2`/`v_parameterization` checkboxes only set TOML flags, they never change which script runs). |

There is no separate "lumina", "anima", or "hunyuan_image" architecture in this tab — those checkboxes exist in other tabs (per the wargame plan's recon notes) but are **not present** in `dreambooth_gui.py`. This tab supports exactly **4 architectures**: SD1.x/2.x (default), SDXL, SD3, FLUX.1.

## 2. `config_toml_data` keys

Full enumeration of every key in the `config_toml_data` dict literal (`dreambooth_gui.py:935-1145`), in source order. "Architecture gating" reflects the literal ternary/conditional in the value expression, not intent. After the dict is built, a **falsy-drop filter** (lines 1148-1153) removes every key whose value is `""`, `False`, or `None` — this is a blanket filter, not per-key, and is a documented pitfall (a legitimate `0.0`/`0` value that is NOT wrapped in a `!= 0 → else None` guard would survive, but any key whose value is literally `False`/`""`/`None` at this point is dropped, including intentional `False` booleans like `cache_latents=False`). One key (`max_data_loader_n_workers`) is force-set back in *after* the filter (line 1155), guaranteeing it's always present even if `0`.

| TOML key | GUI variable name (if different) | Architecture gating | Notes |
|---|---|---|---|
| `adaptive_noise_scale` | same | universal | `None` if `== 0` (falsy-drop-safe pattern). |
| `async_upload` | same (from `huggingface.async_upload`) | universal | Bool; dropped if `False`. |
| `bucket_no_upscale` | same | universal | Bool; dropped if `False`. |
| `bucket_reso_steps` | same | universal | int-like widget value, no coercion. |
| `cache_latents` | same | universal | Forced `False` if `train_inpainting` is true (see Derived section). Bool; dropped if `False`. |
| `cache_latents_to_disk` | same | universal | Same forced-`False` override as above. |
| `cache_text_encoder_outputs` | derived, no direct GUI var | SDXL / SD3 / FLUX.1 only | Composite: `(sdxl and sdxl_cache_text_encoder_outputs) or (sd3_checkbox and sd3_cache_text_encoder_outputs) or (flux1_checkbox and flux1_cache_text_encoder_outputs)`. Always `False`/dropped for base SD1.x/2.x. |
| `cache_text_encoder_outputs_to_disk` | derived, no direct GUI var | SD3 / FLUX.1 only | Composite: `(sd3_checkbox and sd3_cache_text_encoder_outputs_to_disk) or (flux1_checkbox and flux1_cache_text_encoder_outputs_to_disk)`. Not available for SDXL. |
| `caption_dropout_every_n_epochs` | same | universal | Forced `int(...)`. |
| `caption_dropout_rate` | same | universal | — |
| `caption_extension` | same | universal | — |
| `clip_l` | GUI has two source widgets: `flux1_clip_l` (FLUX1Training.clip_l) / `clip_l` (sd3Training.clip_l) | FLUX.1 or SD3 only | `flux1_clip_l if flux1_checkbox else (clip_l if sd3_checkbox else None)`. Two different GUI components map to the same TOML key depending on architecture — **name collision to watch in the registry** (`clip_l` also appears again later, see SD3-specific row; it's the same key written once). |
| `clip_skip` | same | universal | `None` if `== 0`. |
| `color_aug` | same | universal | Bool; dropped if `False`. |
| `dataset_config` | same | universal | Path to external dataset TOML; when set, bypasses folder-based step calculation (see Derived section). |
| `debiased_estimation_loss` | same | universal | Bool. |
| `disable_mmap_load_safetensors` | same (from `sdxl_params.disable_mmap_load_safetensors`) | universal (GUI widget lives under SDXLParameters component but not architecture-gated in the dict) | — |
| `dynamo_backend` | same | universal | Accelerate-launch level setting. |
| `enable_bucket` | same | universal | Bool. |
| `epoch` | same | universal | Forced `int(...)`. |
| `flip_aug` | same | universal | Bool. |
| `fp8_base` | same | universal | Bool. |
| `full_bf16` | same | universal | Bool. |
| `full_fp16` | same | universal | Bool. |
| `fused_backward_pass` | derived (`fused_backward_pass_value`) | universal, value source varies | `sd3_fused_backward_pass` if SD3, `flux_fused_backward_pass` if FLUX1, else GUI `fused_backward_pass` (SDXL/base). Three different GUI widgets collapse to one TOML key. |
| `fused_optimizer_groups` | same | universal | `int(...)` if `> 0` else `None`. |
| `gradient_accumulation_steps` | same | universal | Forced `int(...)`. |
| `gradient_checkpointing` | same | universal | Bool. |
| `huber_c` | same | universal | — |
| `huber_scale` | same | universal | — |
| `huber_schedule` | same | universal | — |
| `huggingface_path_in_repo` | same | universal | — |
| `huggingface_repo_id` | same | universal | — |
| `huggingface_repo_type` | same | universal | — |
| `huggingface_repo_visibility` | same | universal | — |
| `huggingface_token` | same | universal | — |
| `ip_noise_gamma` | same | universal | `None` if `== 0`. |
| `ip_noise_gamma_random_strength` | same | universal | Bool. |
| `keep_tokens` | same | universal | Forced `int(...)`. |
| `learning_rate` | same | universal | Used by both SD1.x/2.x and SDXL. |
| `learning_rate_te` | same | SD1.x/2.x only (`not sdxl`) | `None` when `sdxl` is true. |
| `learning_rate_te1` | same | SDXL only | `None` unless `sdxl`. |
| `learning_rate_te2` | same | SDXL only | `None` unless `sdxl`. |
| `logging_dir` | same | universal | — |
| `log_config` | same | universal | Bool. |
| `log_tracker_config` | same | universal | Path. |
| `log_tracker_name` | same | universal | — |
| `log_with` | same | universal | — |
| `loss_type` | same | universal | — |
| `lr_scheduler` | same | universal | — |
| `lr_scheduler_args` | same | universal | **Type coercion pitfall**: `str(lr_scheduler_args).replace('"', "").split()` — turns a free-text string into a list of tokens by stripping quotes and whitespace-splitting; not a simple TOML round-trip (a saved list re-entered as text must re-serialize the same way for idempotence). |
| `lr_scheduler_num_cycles` | same | universal | `int(lr_scheduler_num_cycles)` if not `""` else `int(epoch)` — **derived fallback to `epoch`**, not a fixed default. |
| `lr_scheduler_power` | same | universal | — |
| `lr_scheduler_type` | same | universal | `None` if `== ""`. |
| `lr_warmup_steps` | derived, see Derived section | universal | Not the raw GUI `lr_warmup_steps` widget value — recomputed from `lr_warmup`/`lr_warmup_steps` interplay before the dict is built (lines 834-844). |
| `masked_loss` | same | universal | Bool. |
| `max_bucket_reso` | same | universal | — |
| `max_grad_norm` | same | universal | — |
| `max_timestep` | same | universal | `None` if `== 0`. |
| `max_token_length` | same | universal | Forced `int(...)`. |
| `max_train_epochs` | same | universal | `int(...)` if `!= 0` else `None`. |
| `max_train_steps` | derived, see Derived section | universal | Recomputed from dataset-folder step counting when `dataset_config` is empty and `max_train_steps == 0` (lines 746-830); then `int(...)` if `!= 0` else `None` in the dict. |
| `mem_eff_attn` | same | universal | Bool. |
| `metadata_author` | same | universal | — |
| `metadata_description` | same | universal | — |
| `metadata_license` | same | universal | — |
| `metadata_tags` | same | universal | — |
| `metadata_title` | same | universal | — |
| `min_bucket_reso` | same | universal | Forced `int(...)`. |
| `min_snr_gamma` | same | universal | `None` if `== 0`. |
| `min_timestep` | same | universal | `None` if `== 0`. |
| `mixed_precision` | same | universal | — |
| `multires_noise_discount` | same | universal | — |
| `multires_noise_iterations` | same | universal | `None` if `== 0`. |
| `no_half_vae` | derived (`no_half_vae`) | SDXL only | `sdxl and sdxl_no_half_vae` — GUI var is `sdxl_params.sdxl_no_half_vae`, only meaningful under SDXL. |
| `no_token_padding` | same | universal | Bool. |
| `noise_offset` | same | universal | `None` if `== 0`. |
| `noise_offset_random_strength` | same | universal | Bool. |
| `noise_offset_type` | same | universal | — |
| `optimizer_args` | same | universal | Same quote-strip/split coercion as `lr_scheduler_args`; `None` if `optimizer_args == ""`. |
| `optimizer_type` | GUI name is `optimizer` | universal | **Renamed**: GUI field `optimizer` maps to TOML key `optimizer_type`. |
| `output_dir` | same | universal | — |
| `output_name` | same | universal | — |
| `persistent_data_loader_workers` | same | universal | Forced `int(...)`. |
| `pretrained_model_name_or_path` | same | universal | — |
| `prior_loss_weight` | same | universal | — |
| `random_crop` | same | universal | Bool. |
| `reg_data_dir` | same | universal | — |
| `resolution` | GUI name is `max_resolution` | universal | **Renamed**: GUI field `max_resolution` (`basic_training.max_resolution`) maps to TOML key `resolution`. |
| `resume` | same | universal | — |
| `resume_from_huggingface` | same | universal | — |
| `sample_every_n_epochs` | same | universal | `None` if `== 0`. |
| `sample_every_n_steps` | same | universal | `None` if `== 0`. |
| `sample_prompts` | derived | universal | `create_prompt_file(sample_prompts, output_dir)` — the raw GUI textbox content is passed through a helper that writes a prompt file and returns its path; TOML value is a file path, not the raw text. |
| `sample_sampler` | same | universal | — |
| `save_every_n_epochs` | same | universal | `None` if `== 0`. |
| `save_every_n_steps` | same | universal | `None` if `== 0`. |
| `save_last_n_epochs` | same | universal | `None` if `== 0`. |
| `save_last_n_epochs_state` | same | universal | `None` if `== 0`. |
| `save_last_n_steps` | same | universal | `None` if `== 0`. |
| `save_last_n_steps_state` | same | universal | `None` if `== 0`. |
| `save_model_as` | same | universal | — |
| `save_precision` | same | universal | — |
| `save_state` | same | universal | Bool. |
| `save_state_on_train_end` | same | universal | Bool. |
| `save_state_to_huggingface` | same | universal | Bool. |
| `scale_v_pred_loss_like_noise_pred` | same | universal | Bool. |
| `sdpa` | derived from `xformers` | universal | `True if xformers == "sdpa" else None` — GUI dropdown `xformers` (values include `"xformers"`/`"sdpa"`/others) is split into two mutually-exclusive TOML booleans (`sdpa`, `xformers` below). |
| `seed` | same | universal | `int(seed)` if `!= 0` else `None`. |
| `shuffle_caption` | same | universal | Bool. |
| `skip_cache_check` | same | universal | Bool. |
| `stop_text_encoder_training` | same | universal | `None` if `== 0`. |
| `t5xxl` | GUI has two source widgets: `t5xxl` (sd3Training.t5xxl) / `flux1_t5xxl` (flux1Training.t5xxl) | SD3 or FLUX.1 only | `t5xxl if sd3_checkbox else (flux1_t5xxl if flux1_checkbox else None)` — same key-collision pattern as `clip_l`. |
| `train_batch_size` | same | universal | — |
| `train_data_dir` | same | universal | — |
| `train_inpainting` | derived, see Derived section | SD1.x/2.x and SDXL only (forced off for SD3/FLUX.1) | `train_inpainting and not (sd3_checkbox or flux1_checkbox)` — silently disabled for SD3/FLUX.1 even if the checkbox is on; also forces `cache_latents`/`cache_latents_to_disk` to `False` when true. |
| `train_text_encoder` | derived (`train_text_encoder`) | SDXL only | `(learning_rate_te1 is not None and > 0) or (learning_rate_te2 is not None and > 0)` computed only inside the `if sdxl:` branch (line 921); referenced in the dict as `train_text_encoder if sdxl else None` — **note**: if `sdxl` is `False`, `train_text_encoder` local variable may be *undefined* going into the dict literal on some code paths, but the ternary short-circuits to `None` before evaluating the possibly-undefined name only because Python evaluates `sdxl` first; still fragile pattern to be aware of when porting. |
| `v2` | same | universal (semantically SD1.x/2.x only, but not gated — always emitted per the raw checkbox value) | Bool. |
| `v_parameterization` | same | universal (same caveat as `v2`) | Bool. |
| `v_pred_like_loss` | same | universal | `None` if `== 0`. |
| `vae` | same | universal | — |
| `vae_batch_size` | same | universal | `None` if `== 0`. |
| `wandb_api_key` | same | universal | — |
| `wandb_run_name` | same | universal | Falls back to `output_name` if `== ""` (derived default). |
| `weighted_captions` | same | universal | Bool. |
| `xformers` | derived from `xformers` dropdown | universal | `True if xformers == "xformers" else None` (paired with `sdpa` above — same source widget, two keys). |
| `clip_g` | same | SD3 only | `clip_g if sd3_checkbox else None`. |
| `logit_mean` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `logit_std` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `mode_scale` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `save_clip` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `save_t5xxl` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `t5xxl_device` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `t5xxl_dtype` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `text_encoder_batch_size` | GUI name is `sd3_text_encoder_batch_size` | SD3 only | **Renamed**: GUI field `sd3_text_encoder_batch_size` maps to TOML key `text_encoder_batch_size`. |
| `weighting_scheme` | same | SD3 only | `None` unless `sd3_checkbox`. |
| `ae` | same | FLUX.1 only | `ae if flux1_checkbox else None`. |
| `discrete_flow_shift` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `model_prediction_type` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `timestep_sampling` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `split_mode` | GUI widget exists (`flux1_training.split_mode`) but **value is hardcoded to `None`** | never emitted | Comment in source (line 1117-1119): "split_mode/train_blocks are LoRA-only (flux_train_network.py); this tab only ever targets flux_train.py, which does not accept them." The GUI widget is present in `FIELD_REGISTRY` (save/open round-trips it) but `train_model` never writes its value to TOML — always `None` → dropped. |
| `train_blocks` | GUI widget exists (`flux1_training.train_blocks`) but **value is hardcoded to `None`** | never emitted | Same as `split_mode` — dead field for this tab's TOML output despite being present in the save/open field list. |
| `t5xxl_max_token_length` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `guidance_scale` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `blockwise_fused_optimizers` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `cpu_offload_checkpointing` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `blocks_to_swap` | same (GUI: `advanced_training.blocks_to_swap`) | FLUX.1 or SD3 | `blocks_to_swap if (flux1_checkbox or sd3_checkbox) else None` — shared across both, unlike most SD3/FLUX-specific keys which are architecture-exclusive. |
| `single_blocks_to_swap` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `double_blocks_to_swap` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `show_timesteps` | same (GUI: `advanced_training.show_timesteps`) | FLUX.1 or SD3, AND only if `show_timesteps` itself truthy | `show_timesteps if (flux1_checkbox or sd3_checkbox) and show_timesteps else None` — double-gated (architecture AND own truthiness). |
| `show_timesteps_resolution` | same | FLUX.1 or SD3, same double-gate as above | `show_timesteps_resolution if (flux1_checkbox or sd3_checkbox) and show_timesteps else None` — gated on `show_timesteps` (a *different* field), not on itself. |
| `mem_eff_save` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `apply_t5_attn_mask` | same | FLUX.1 only | `None` unless `flux1_checkbox`. |
| `max_data_loader_n_workers` | same | universal | **Special**: set *after* the falsy-drop filter (line 1155) so it always survives even when `0` — the only key exempted from the blanket drop by being re-inserted post-filter. Coerced from `""`/`None` → `0`, else `int(...)`, at lines 911-914 (before the dict is even built). |

**Total TOML keys enumerated: 116** (counting `split_mode`/`train_blocks` as present-but-always-`None`/never-emitted; counting `sdpa`/`xformers` and `clip_l`/`t5xxl` as separate keys since each is one dict entry even though sourced from shared/derived expressions).

## 3. Derived/composite fields (GUI widget value ≠ direct 1:1 TOML key)

| GUI widget(s) | Derivation | Notes for registry design |
|---|---|---|
| `train_data_dir`, `reg_data_dir`, `epoch`, `train_batch_size`, `gradient_accumulation_steps` | `max_train_steps` (when `dataset_config` is empty and GUI `max_train_steps == 0`) | Walks `train_data_dir` subfolders, parses `N_` repeat prefix from folder names, counts image files (`.jpg/.jpeg/.png/.webp`), computes `total_steps`; if `reg_data_dir` is set, `reg_factor = 2` else `1`; `max_train_steps = ceil(total_steps / train_batch_size / gradient_accumulation_steps * epoch * reg_factor)`. This is pure GUI-side business logic with no 1:1 TOML source key — it's a **derivation function**, not a field. Skipped entirely if `dataset_config` is set (external TOML dataset definition takes over). |
| `lr_warmup`, `lr_warmup_steps` (raw widget) | `lr_warmup_steps` (TOML) | Two GUI widgets feed one TOML key: if raw `lr_warmup_steps > 0`, use it directly (and warn if `lr_warmup` is also set, since it's now ignored); else if `lr_warmup != 0`, compute `lr_warmup_steps = lr_warmup / 100` (treats `lr_warmup` as a percentage); else `0`. Classic "two knobs for one field, with priority order" derivation. |
| `train_inpainting` (checkbox) | `train_inpainting`, `cache_latents`, `cache_latents_to_disk` (TOML) | Architecture veto: forced `False` for SD3/FLUX.1 regardless of checkbox state. When effectively `True`, also force-overrides `cache_latents=False` and `cache_latents_to_disk=False` (masks are generated randomly per step, incompatible with latent caching) — one widget mutates three TOML outputs. The GUI's own `parameters` list (used for the JSON side-save) is patched post-hoc to reflect these overrides (lines 900-910), so the saved JSON config also reflects the corrected values, not the raw widget state. |
| `sdxl_cache_text_encoder_outputs`, `sd3_cache_text_encoder_outputs`, `flux1_cache_text_encoder_outputs` | `cache_text_encoder_outputs` (TOML) | Three architecture-specific checkboxes OR'd together, each only meaningful when its architecture is active. |
| `sd3_cache_text_encoder_outputs_to_disk`, `flux1_cache_text_encoder_outputs_to_disk` | `cache_text_encoder_outputs_to_disk` (TOML) | Same OR-pattern, two sources (SDXL has no "to disk" variant). |
| `sdxl_no_half_vae` | `no_half_vae` (TOML) | Gated: `sdxl and sdxl_no_half_vae`. |
| `fused_backward_pass` (base), `sd3_fused_backward_pass`, `flux_fused_backward_pass` | `fused_backward_pass` (TOML) | Three GUI widgets (one per architecture family), exactly one selected value flows to the single TOML key based on which architecture checkbox is active; base/SDXL uses the plain `fused_backward_pass` widget. |
| `learning_rate_te1`, `learning_rate_te2` | `train_text_encoder` (TOML, SDXL only) | Computed as `(te1 is not None and te1 > 0) or (te2 is not None and te2 > 0)`, only inside `if sdxl:` — a boolean derived from two rate widgets, not stored directly as those rates. |
| `xformers` (dropdown: values like `"xformers"`, `"sdpa"`, others) | `xformers` (bool) and `sdpa` (bool) TOML keys | Single dropdown fans out into two independent boolean TOML keys, mutually exclusive by construction (`True if dropdown == "xformers"`/`"sdpa"` respectively, else `None` for both, i.e. dropped). |
| `sample_prompts` (raw textbox) | `sample_prompts` (TOML) | Passed through `create_prompt_file(sample_prompts, output_dir)`, which writes the prompt text to a file under `output_dir` and returns the file path — TOML stores a path, not the raw prompt text. |
| `lr_scheduler_args`, `optimizer_args` (free-text widgets) | same-named TOML keys, but as lists | `str(value).replace('"', "").split()` — quote-stripped, whitespace-tokenized into a list. A round-trip-safe FieldSpec coercer needs a matching `to_toml`/`from_toml` pair (join with spaces on load) to avoid drift. |
| `wandb_run_name` | `wandb_run_name` (TOML) | Falls back to `output_name` when the widget is empty — a default that depends on another field's value, not a static default. |
| `lr_scheduler_num_cycles` | `lr_scheduler_num_cycles` (TOML) | Falls back to `int(epoch)` when the widget is `""` — same cross-field-default pattern as `wandb_run_name`. |
| `flux1_training.split_mode`, `flux1_training.train_blocks` | *(no TOML output — always `None`)* | Present as save/open-able GUI widgets (round-tripped through JSON config) but structurally dead in the TOML the trainer receives, because `flux_train.py` (this tab's only FLUX target) doesn't accept them — they belong to `flux_train_network.py` (LoRA tab). A v2 registry must mark these `gui_only=True` with **zero** TOML emission for the DreamBooth training type, even though the same-named fields ARE live for the LoRA training type. |
| `clip_l`, `t5xxl` | single TOML key each, sourced from one of two GUI widgets depending on architecture | Not a derivation in the computed sense, but a **routing** pattern: `sd3Training.clip_l`/`t5xxl` vs `flux1Training.clip_l`(as `flux1_clip_l`)/`t5xxl`(as `flux1_t5xxl`) are separate GUI components that alias to the same TOML key based on which architecture is active. Registry must model this as "two FieldSpecs, same TOML name, mutually exclusive by `archs`" rather than one shared widget. |

## Source references

- Architecture selection: `dreambooth_gui.py:875-882`
- `config_toml_data` dict literal: `dreambooth_gui.py:935-1145`
- Falsy-drop filter + `max_data_loader_n_workers` re-insert: `dreambooth_gui.py:1148-1155`
- `FIELD_REGISTRY` (GUI-name/order source of truth for save/open/train wiring): `dreambooth_gui.py:1337-1558`
- Dataset-folder step-counting derivation: `dreambooth_gui.py:746-832`
- `lr_warmup`/`lr_warmup_steps` derivation: `dreambooth_gui.py:834-844`
- `train_inpainting` override + `parameters` patch-back: `dreambooth_gui.py:893-910`
- sd-scripts entry scripts confirmed present: `sd-scripts/train_db.py`, `sd-scripts/sdxl_train.py`, `sd-scripts/sd3_train.py`, `sd-scripts/flux_train.py`
