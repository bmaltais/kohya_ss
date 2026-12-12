# Gap Analysis -- Finetune tab (checkpoint B0, Move 4)

Cross-references `wargame/reference/arch-matrix-finetune.md` (what the CURRENT
`kohya_gui/finetune_gui.py` emits into `config_toml_data`, 173 keys) against
`wargame/reference/trainer-args-full.md` (full `setup_parser()` introspection of the
six finetune-tab entry scripts: `sdxl_train.py`, `sd3_train.py`, `flux_train.py`,
`anima_train.py`, `lumina_train.py`, `fine_tune.py`).

Per architecture, every parser arg is classified exactly one of:
- **port** -- GUI-emits and parser both have it; carries over unchanged to the v2 FieldSpec.
- **defect/dead** -- GUI writes the key into `config_toml_data` but the architecture's actual
  entry script does not declare it as an argparse dest, so the value can never reach the
  trainer even though the GUI dict has a slot for it. Cited to the arch-matrix line/note.
- **gap candidate** -- the parser declares it but the GUI never writes it at all. Every
  gap candidate gets a disposition: `expose` / `expose-advanced` (default) / `exclude`
  (meta-args, deprecated aliases, distributed-internals) / `defer`.

**Already-known defects surfacing here** (per the wargame plan's seed list): `split_mode`
and `train_blocks` are hardcoded to `None` in `finetune_gui.py` (arch-matrix-finetune.md:198-199,
329) and therefore never appear as live dict values -- they are excluded from the GUI-emits
set used below (never actually written) rather than flagged per-arch as defects, since they
are not real per-architecture parser mismatches, just permanently-dead placeholders. The
plan's other seeded finding -- a divergent param-name aliasing bug between `train_model` and
`save_configuration`/`open_configuration` -- **does** surface here: `finetune_gui.py:2023-2026`
defines `_TRAIN_TO_CONFIG_ALIASES = {"generate_caption_database": "create_caption",
"generate_image_buckets": "create_buckets"}`, confirming `train_model`'s parameter names
diverge from `save_configuration`/`open_configuration`'s for these two GUI-only (non-TOML)
checkboxes. This aliasing does not touch a TOML/parser key directly (both checkboxes gate
pre-training pipeline scripts, §3 below, not `config_toml_data`), so it is noted here as
context but does not produce a defect/dead row in the tables (no TOML key is involved).

## SDXL (`sdxl_train.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 117 keys. Parser (SDXL (`sdxl_train.py`)): 180 args. Port: 116. Defect/dead: 1. Gap candidates: 64.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (sdxl) and parser both declare it |
| `async_upload` | port | port | GUI-emits (sdxl) and parser both declare it |
| `block_lr` | port | port | GUI-emits (sdxl) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (sdxl) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (sdxl) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (sdxl) and parser both declare it |
| `cache_text_encoder_outputs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (sdxl) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (sdxl) and parser both declare it |
| `clip_skip` | port | port | GUI-emits (sdxl) and parser both declare it |
| `color_aug` | port | port | GUI-emits (sdxl) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (sdxl) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (sdxl) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (sdxl) and parser both declare it |
| `disable_mmap_load_safetensors` | port | port | GUI-emits (sdxl) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (sdxl) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (sdxl) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (sdxl) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (sdxl) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (sdxl) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (sdxl) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (sdxl) and parser both declare it |
| `fused_optimizer_groups` | port | port | GUI-emits (sdxl) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huber_c` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (sdxl) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (sdxl) and parser both declare it |
| `in_json` | port | port | GUI-emits (sdxl) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (sdxl) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (sdxl) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (sdxl) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (sdxl) and parser both declare it |
| `learning_rate_te1` | port | port | GUI-emits (sdxl) and parser both declare it |
| `learning_rate_te2` | port | port | GUI-emits (sdxl) and parser both declare it |
| `log_config` | port | port | GUI-emits (sdxl) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (sdxl) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (sdxl) and parser both declare it |
| `log_with` | port | port | GUI-emits (sdxl) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (sdxl) and parser both declare it |
| `loss_type` | port | port | GUI-emits (sdxl) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (sdxl) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (sdxl) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (sdxl) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `masked_loss` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_token_length` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (sdxl) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (sdxl) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (sdxl) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (sdxl) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (sdxl) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (sdxl) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (sdxl) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (sdxl) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (sdxl) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (sdxl) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (sdxl) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (sdxl) and parser both declare it |
| `no_half_vae` | port | port | GUI-emits (sdxl) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (sdxl) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (sdxl) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (sdxl) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (sdxl) and parser both declare it |
| `output_dir` | port | port | GUI-emits (sdxl) and parser both declare it |
| `output_name` | port | port | GUI-emits (sdxl) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (sdxl) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (sdxl) and parser both declare it |
| `random_crop` | port | port | GUI-emits (sdxl) and parser both declare it |
| `resolution` | port | port | GUI-emits (sdxl) and parser both declare it |
| `resume` | port | port | GUI-emits (sdxl) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (sdxl) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (sdxl) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_precision` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_state` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (sdxl) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (sdxl) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (sdxl) and parser both declare it |
| `sdpa` | port | port | GUI-emits (sdxl) and parser both declare it |
| `seed` | port | port | GUI-emits (sdxl) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (sdxl) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (sdxl) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (sdxl) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (sdxl) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (sdxl) and parser both declare it |
| `train_text_encoder` | port | port | GUI-emits (sdxl) and parser both declare it |
| `v2` | port | port | GUI-emits (sdxl) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (sdxl) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (sdxl) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (sdxl) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (sdxl) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (sdxl) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (sdxl) and parser both declare it |
| `xformers` | port | port | GUI-emits (sdxl) and parser both declare it |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cache_text_encoder_outputs_to_disk` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `conditioning_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `diffusers_xformers` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `reg_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `torch_compile` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## SD3/3.5 (`sd3_train.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 130 keys. Parser (SD3/3.5 (`sd3_train.py`)): 213 args. Port: 127. Defect/dead: 3. Gap candidates: 86.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (sd3) and parser both declare it |
| `async_upload` | port | port | GUI-emits (sd3) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (sd3) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (sd3) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (sd3) and parser both declare it |
| `cache_text_encoder_outputs` | port | port | GUI-emits (sd3) and parser both declare it |
| `cache_text_encoder_outputs_to_disk` | port | port | GUI-emits (sd3) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (sd3) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (sd3) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (sd3) and parser both declare it |
| `clip_g` | port | port | GUI-emits (sd3) and parser both declare it |
| `clip_l` | port | port | GUI-emits (sd3) and parser both declare it |
| `clip_skip` | port | port | GUI-emits (sd3) and parser both declare it |
| `color_aug` | port | port | GUI-emits (sd3) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (sd3) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (sd3) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (sd3) and parser both declare it |
| `disable_mmap_load_safetensors` | port | port | GUI-emits (sd3) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (sd3) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (sd3) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (sd3) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (sd3) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (sd3) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (sd3) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (sd3) and parser both declare it |
| `fused_optimizer_groups` | port | port | GUI-emits (sd3) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (sd3) and parser both declare it |
| `huber_c` | port | port | GUI-emits (sd3) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (sd3) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (sd3) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (sd3) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (sd3) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (sd3) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (sd3) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (sd3) and parser both declare it |
| `in_json` | port | port | GUI-emits (sd3) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (sd3) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (sd3) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (sd3) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (sd3) and parser both declare it |
| `log_config` | port | port | GUI-emits (sd3) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (sd3) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (sd3) and parser both declare it |
| `log_with` | port | port | GUI-emits (sd3) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (sd3) and parser both declare it |
| `logit_mean` | port | port | GUI-emits (sd3) and parser both declare it |
| `logit_std` | port | port | GUI-emits (sd3) and parser both declare it |
| `loss_type` | port | port | GUI-emits (sd3) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (sd3) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (sd3) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (sd3) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `masked_loss` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_token_length` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (sd3) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (sd3) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (sd3) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (sd3) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (sd3) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (sd3) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (sd3) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (sd3) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (sd3) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (sd3) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (sd3) and parser both declare it |
| `mode_scale` | port | port | GUI-emits (sd3) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (sd3) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (sd3) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (sd3) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (sd3) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (sd3) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (sd3) and parser both declare it |
| `output_dir` | port | port | GUI-emits (sd3) and parser both declare it |
| `output_name` | port | port | GUI-emits (sd3) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (sd3) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (sd3) and parser both declare it |
| `random_crop` | port | port | GUI-emits (sd3) and parser both declare it |
| `resolution` | port | port | GUI-emits (sd3) and parser both declare it |
| `resume` | port | port | GUI-emits (sd3) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (sd3) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (sd3) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (sd3) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_clip` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_precision` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_state` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (sd3) and parser both declare it |
| `save_t5xxl` | port | port | GUI-emits (sd3) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (sd3) and parser both declare it |
| `sdpa` | port | port | GUI-emits (sd3) and parser both declare it |
| `seed` | port | port | GUI-emits (sd3) and parser both declare it |
| `show_timesteps` | port | port | GUI-emits (sd3) and parser both declare it |
| `show_timesteps_resolution` | port | port | GUI-emits (sd3) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (sd3) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (sd3) and parser both declare it |
| `t5xxl` | port | port | GUI-emits (sd3) and parser both declare it |
| `t5xxl_device` | port | port | GUI-emits (sd3) and parser both declare it |
| `t5xxl_dtype` | port | port | GUI-emits (sd3) and parser both declare it |
| `text_encoder_batch_size` | port | port | GUI-emits (sd3) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (sd3) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (sd3) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (sd3) and parser both declare it |
| `train_text_encoder` | port | port | GUI-emits (sd3) and parser both declare it |
| `v2` | port | port | GUI-emits (sd3) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (sd3) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (sd3) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (sd3) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (sd3) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (sd3) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (sd3) and parser both declare it |
| `weighting_scheme` | port | port | GUI-emits (sd3) and parser both declare it |
| `xformers` | port | port | GUI-emits (sd3) and parser both declare it |
| `block_lr` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:65 -- `block_lr` written universal (`sdxl_train.py` only accepts it); GUI comment notes it's labeled SDXL-only but not gated by `sdxl_checkbox` in the dict build |
| `learning_rate_te` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:105 -- gated 'NOT sdxl'; not declared by sd3/flux1/anima/lumina/base parsers except `fine_tune.py` and `sdxl_train.py`'s own `learning_rate_te1/2` |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `apply_lg_attn_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `apply_t5_attn_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `block_swap_h2d_only` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `blocks_to_swap` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `blockwise_fused_optimizers` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `clip_g_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `clip_l_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `conditioning_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_scaled_pos_embed` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `learning_rate_te1` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `learning_rate_te2` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `learning_rate_te3` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `num_last_block_to_freeze` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `pos_emb_random_crop_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `reg_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `show_timesteps_offset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_latents_validity_check` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `t5_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `t5xxl_max_token_length` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_cutoff` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `torch_compile` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `train_t5xxl` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `training_shift` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_t5xxl_cache_only` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## FLUX.1 (`flux_train.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 133 keys. Parser (FLUX.1 (`flux_train.py`)): 206 args. Port: 129. Defect/dead: 4. Gap candidates: 77.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (flux1) and parser both declare it |
| `ae` | port | port | GUI-emits (flux1) and parser both declare it |
| `apply_t5_attn_mask` | port | port | GUI-emits (flux1) and parser both declare it |
| `async_upload` | port | port | GUI-emits (flux1) and parser both declare it |
| `blocks_to_swap` | port | port | GUI-emits (flux1) and parser both declare it |
| `blockwise_fused_optimizers` | port | port | GUI-emits (flux1) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (flux1) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (flux1) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (flux1) and parser both declare it |
| `cache_text_encoder_outputs` | port | port | GUI-emits (flux1) and parser both declare it |
| `cache_text_encoder_outputs_to_disk` | port | port | GUI-emits (flux1) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (flux1) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (flux1) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (flux1) and parser both declare it |
| `clip_l` | port | port | GUI-emits (flux1) and parser both declare it |
| `clip_skip` | port | port | GUI-emits (flux1) and parser both declare it |
| `color_aug` | port | port | GUI-emits (flux1) and parser both declare it |
| `cpu_offload_checkpointing` | port | port | GUI-emits (flux1) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (flux1) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (flux1) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (flux1) and parser both declare it |
| `disable_mmap_load_safetensors` | port | port | GUI-emits (flux1) and parser both declare it |
| `discrete_flow_shift` | port | port | GUI-emits (flux1) and parser both declare it |
| `double_blocks_to_swap` | port | port | GUI-emits (flux1) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (flux1) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (flux1) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (flux1) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (flux1) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (flux1) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (flux1) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (flux1) and parser both declare it |
| `fused_optimizer_groups` | port | port | GUI-emits (flux1) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (flux1) and parser both declare it |
| `guidance_scale` | port | port | GUI-emits (flux1) and parser both declare it |
| `huber_c` | port | port | GUI-emits (flux1) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (flux1) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (flux1) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (flux1) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (flux1) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (flux1) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (flux1) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (flux1) and parser both declare it |
| `in_json` | port | port | GUI-emits (flux1) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (flux1) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (flux1) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (flux1) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (flux1) and parser both declare it |
| `log_config` | port | port | GUI-emits (flux1) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (flux1) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (flux1) and parser both declare it |
| `log_with` | port | port | GUI-emits (flux1) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (flux1) and parser both declare it |
| `loss_type` | port | port | GUI-emits (flux1) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (flux1) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (flux1) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (flux1) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `masked_loss` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_token_length` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (flux1) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (flux1) and parser both declare it |
| `mem_eff_save` | port | port | GUI-emits (flux1) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (flux1) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (flux1) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (flux1) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (flux1) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (flux1) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (flux1) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (flux1) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (flux1) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (flux1) and parser both declare it |
| `model_prediction_type` | port | port | GUI-emits (flux1) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (flux1) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (flux1) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (flux1) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (flux1) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (flux1) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (flux1) and parser both declare it |
| `output_dir` | port | port | GUI-emits (flux1) and parser both declare it |
| `output_name` | port | port | GUI-emits (flux1) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (flux1) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (flux1) and parser both declare it |
| `random_crop` | port | port | GUI-emits (flux1) and parser both declare it |
| `resolution` | port | port | GUI-emits (flux1) and parser both declare it |
| `resume` | port | port | GUI-emits (flux1) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (flux1) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (flux1) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (flux1) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_precision` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_state` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (flux1) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (flux1) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (flux1) and parser both declare it |
| `sdpa` | port | port | GUI-emits (flux1) and parser both declare it |
| `seed` | port | port | GUI-emits (flux1) and parser both declare it |
| `show_timesteps` | port | port | GUI-emits (flux1) and parser both declare it |
| `show_timesteps_resolution` | port | port | GUI-emits (flux1) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (flux1) and parser both declare it |
| `single_blocks_to_swap` | port | port | GUI-emits (flux1) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (flux1) and parser both declare it |
| `t5xxl` | port | port | GUI-emits (flux1) and parser both declare it |
| `t5xxl_max_token_length` | port | port | GUI-emits (flux1) and parser both declare it |
| `timestep_sampling` | port | port | GUI-emits (flux1) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (flux1) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (flux1) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (flux1) and parser both declare it |
| `v2` | port | port | GUI-emits (flux1) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (flux1) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (flux1) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (flux1) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (flux1) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (flux1) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (flux1) and parser both declare it |
| `xformers` | port | port | GUI-emits (flux1) and parser both declare it |
| `block_lr` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:65 -- `block_lr` written universal (`sdxl_train.py` only accepts it); GUI comment notes it's labeled SDXL-only but not gated by `sdxl_checkbox` in the dict build |
| `learning_rate_te` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:105 -- gated 'NOT sdxl'; not declared by sd3/flux1/anima/lumina/base parsers except `fine_tune.py` and `sdxl_train.py`'s own `learning_rate_te1/2` |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `train_text_encoder` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:173 -- local `train_text_encoder` checkbox written universal; not declared by `sd3_train.py`/`anima_train.py`/`lumina_train.py` parsers (they have their own text-encoder training toggles or none) |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `block_swap_h2d_only` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `conditioning_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `controlnet_model_name_or_path` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_mean` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_std` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mode_scale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `model_type` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `reg_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `show_timesteps_offset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sigmoid_scale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_latents_validity_check` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `text_encoder_batch_size` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_cutoff` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `torch_compile` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `weighting_scheme` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## Anima (`anima_train.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 139 keys. Parser (Anima (`anima_train.py`)): 217 args. Port: 134. Defect/dead: 5. Gap candidates: 83.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (anima) and parser both declare it |
| `async_upload` | port | port | GUI-emits (anima) and parser both declare it |
| `attn_mode` | port | port | GUI-emits (anima) and parser both declare it |
| `blocks_to_swap` | port | port | GUI-emits (anima) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (anima) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (anima) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (anima) and parser both declare it |
| `cache_text_encoder_outputs` | port | port | GUI-emits (anima) and parser both declare it |
| `cache_text_encoder_outputs_to_disk` | port | port | GUI-emits (anima) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (anima) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (anima) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (anima) and parser both declare it |
| `color_aug` | port | port | GUI-emits (anima) and parser both declare it |
| `compile` | port | port | GUI-emits (anima) and parser both declare it |
| `compile_backend` | port | port | GUI-emits (anima) and parser both declare it |
| `compile_cache_size_limit` | port | port | GUI-emits (anima) and parser both declare it |
| `compile_dynamic` | port | port | GUI-emits (anima) and parser both declare it |
| `compile_fullgraph` | port | port | GUI-emits (anima) and parser both declare it |
| `compile_mode` | port | port | GUI-emits (anima) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (anima) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (anima) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (anima) and parser both declare it |
| `disable_mmap_load_safetensors` | port | port | GUI-emits (anima) and parser both declare it |
| `discrete_flow_shift` | port | port | GUI-emits (anima) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (anima) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (anima) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (anima) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (anima) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (anima) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (anima) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (anima) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (anima) and parser both declare it |
| `huber_c` | port | port | GUI-emits (anima) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (anima) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (anima) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (anima) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (anima) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (anima) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (anima) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (anima) and parser both declare it |
| `in_json` | port | port | GUI-emits (anima) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (anima) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (anima) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (anima) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (anima) and parser both declare it |
| `llm_adapter_path` | port | port | GUI-emits (anima) and parser both declare it |
| `log_config` | port | port | GUI-emits (anima) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (anima) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (anima) and parser both declare it |
| `log_with` | port | port | GUI-emits (anima) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (anima) and parser both declare it |
| `loss_type` | port | port | GUI-emits (anima) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (anima) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (anima) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (anima) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `masked_loss` | port | port | GUI-emits (anima) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (anima) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (anima) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (anima) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (anima) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (anima) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (anima) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (anima) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (anima) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (anima) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (anima) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (anima) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (anima) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (anima) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (anima) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (anima) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (anima) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (anima) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (anima) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (anima) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (anima) and parser both declare it |
| `output_dir` | port | port | GUI-emits (anima) and parser both declare it |
| `output_name` | port | port | GUI-emits (anima) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (anima) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (anima) and parser both declare it |
| `qwen3` | port | port | GUI-emits (anima) and parser both declare it |
| `qwen3_max_token_length` | port | port | GUI-emits (anima) and parser both declare it |
| `qwen_image_vae_2d` | port | port | GUI-emits (anima) and parser both declare it |
| `random_crop` | port | port | GUI-emits (anima) and parser both declare it |
| `resolution` | port | port | GUI-emits (anima) and parser both declare it |
| `resume` | port | port | GUI-emits (anima) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (anima) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (anima) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (anima) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (anima) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (anima) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (anima) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (anima) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (anima) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (anima) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (anima) and parser both declare it |
| `save_precision` | port | port | GUI-emits (anima) and parser both declare it |
| `save_state` | port | port | GUI-emits (anima) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (anima) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (anima) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (anima) and parser both declare it |
| `sdpa` | port | port | GUI-emits (anima) and parser both declare it |
| `seed` | port | port | GUI-emits (anima) and parser both declare it |
| `show_timesteps` | port | port | GUI-emits (anima) and parser both declare it |
| `show_timesteps_resolution` | port | port | GUI-emits (anima) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (anima) and parser both declare it |
| `sigmoid_scale` | port | port | GUI-emits (anima) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (anima) and parser both declare it |
| `split_attn` | port | port | GUI-emits (anima) and parser both declare it |
| `t5_max_token_length` | port | port | GUI-emits (anima) and parser both declare it |
| `t5_tokenizer_path` | port | port | GUI-emits (anima) and parser both declare it |
| `timestep_sampling` | port | port | GUI-emits (anima) and parser both declare it |
| `torch_compile` | port | port | GUI-emits (anima) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (anima) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (anima) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (anima) and parser both declare it |
| `unsloth_offload_checkpointing` | port | port | GUI-emits (anima) and parser both declare it |
| `v2` | port | port | GUI-emits (anima) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (anima) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (anima) and parser both declare it |
| `vae` | port | port | GUI-emits (anima) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (anima) and parser both declare it |
| `vae_chunk_size` | port | port | GUI-emits (anima) and parser both declare it |
| `vae_disable_cache` | port | port | GUI-emits (anima) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (anima) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (anima) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (anima) and parser both declare it |
| `xformers` | port | port | GUI-emits (anima) and parser both declare it |
| `block_lr` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:65 -- `block_lr` written universal (`sdxl_train.py` only accepts it); GUI comment notes it's labeled SDXL-only but not gated by `sdxl_checkbox` in the dict build |
| `fused_optimizer_groups` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:89 -- `sdxl_params.fused_optimizer_groups` written universal; only `sdxl_train.py` (and coincidentally `sd3_train.py`/`flux_train.py`/`lumina_train.py`, which DO declare it) accept it -- dead for `anima_train.py`/`fine_tune.py` |
| `learning_rate_te` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:105 -- gated 'NOT sdxl'; not declared by sd3/flux1/anima/lumina/base parsers except `fine_tune.py` and `sdxl_train.py`'s own `learning_rate_te1/2` |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `train_text_encoder` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:173 -- local `train_text_encoder` checkbox written universal; not declared by `sd3_train.py`/`anima_train.py`/`lumina_train.py` parsers (they have their own text-encoder training toggles or none) |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `block_swap_h2d_only` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `clip_skip` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `conditioning_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cross_attn_lr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cuda_allow_tf32` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cuda_cudnn_benchmark` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `gradient_checkpointing_skip_blocks` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `llm_adapter_lr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_mean` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_std` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_token_length` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mlp_lr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mod_lr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mode_scale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `reg_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `self_attn_lr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `show_timesteps_offset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_latents_validity_check` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `text_encoder_batch_size` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_cutoff` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `weighting_scheme` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## Lumina (`lumina_train.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 127 keys. Parser (Lumina (`lumina_train.py`)): 203 args. Port: 123. Defect/dead: 4. Gap candidates: 80.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (lumina) and parser both declare it |
| `ae` | port | port | GUI-emits (lumina) and parser both declare it |
| `async_upload` | port | port | GUI-emits (lumina) and parser both declare it |
| `blocks_to_swap` | port | port | GUI-emits (lumina) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (lumina) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (lumina) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (lumina) and parser both declare it |
| `cache_text_encoder_outputs` | port | port | GUI-emits (lumina) and parser both declare it |
| `cache_text_encoder_outputs_to_disk` | port | port | GUI-emits (lumina) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (lumina) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (lumina) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (lumina) and parser both declare it |
| `color_aug` | port | port | GUI-emits (lumina) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (lumina) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (lumina) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (lumina) and parser both declare it |
| `disable_mmap_load_safetensors` | port | port | GUI-emits (lumina) and parser both declare it |
| `discrete_flow_shift` | port | port | GUI-emits (lumina) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (lumina) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (lumina) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (lumina) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (lumina) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (lumina) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (lumina) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (lumina) and parser both declare it |
| `fused_optimizer_groups` | port | port | GUI-emits (lumina) and parser both declare it |
| `gemma2` | port | port | GUI-emits (lumina) and parser both declare it |
| `gemma2_max_token_length` | port | port | GUI-emits (lumina) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (lumina) and parser both declare it |
| `huber_c` | port | port | GUI-emits (lumina) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (lumina) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (lumina) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (lumina) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (lumina) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (lumina) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (lumina) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (lumina) and parser both declare it |
| `in_json` | port | port | GUI-emits (lumina) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (lumina) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (lumina) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (lumina) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (lumina) and parser both declare it |
| `log_config` | port | port | GUI-emits (lumina) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (lumina) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (lumina) and parser both declare it |
| `log_with` | port | port | GUI-emits (lumina) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (lumina) and parser both declare it |
| `loss_type` | port | port | GUI-emits (lumina) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (lumina) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (lumina) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (lumina) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `masked_loss` | port | port | GUI-emits (lumina) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (lumina) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (lumina) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (lumina) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (lumina) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (lumina) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (lumina) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (lumina) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (lumina) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (lumina) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (lumina) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (lumina) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (lumina) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (lumina) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (lumina) and parser both declare it |
| `model_prediction_type` | port | port | GUI-emits (lumina) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (lumina) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (lumina) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (lumina) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (lumina) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (lumina) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (lumina) and parser both declare it |
| `output_dir` | port | port | GUI-emits (lumina) and parser both declare it |
| `output_name` | port | port | GUI-emits (lumina) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (lumina) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (lumina) and parser both declare it |
| `random_crop` | port | port | GUI-emits (lumina) and parser both declare it |
| `resolution` | port | port | GUI-emits (lumina) and parser both declare it |
| `resume` | port | port | GUI-emits (lumina) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (lumina) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (lumina) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (lumina) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_precision` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_state` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (lumina) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (lumina) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (lumina) and parser both declare it |
| `sdpa` | port | port | GUI-emits (lumina) and parser both declare it |
| `seed` | port | port | GUI-emits (lumina) and parser both declare it |
| `show_timesteps` | port | port | GUI-emits (lumina) and parser both declare it |
| `show_timesteps_resolution` | port | port | GUI-emits (lumina) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (lumina) and parser both declare it |
| `sigmoid_scale` | port | port | GUI-emits (lumina) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (lumina) and parser both declare it |
| `system_prompt` | port | port | GUI-emits (lumina) and parser both declare it |
| `timestep_sampling` | port | port | GUI-emits (lumina) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (lumina) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (lumina) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (lumina) and parser both declare it |
| `use_flash_attn` | port | port | GUI-emits (lumina) and parser both declare it |
| `use_sage_attn` | port | port | GUI-emits (lumina) and parser both declare it |
| `v2` | port | port | GUI-emits (lumina) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (lumina) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (lumina) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (lumina) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (lumina) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (lumina) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (lumina) and parser both declare it |
| `xformers` | port | port | GUI-emits (lumina) and parser both declare it |
| `block_lr` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:65 -- `block_lr` written universal (`sdxl_train.py` only accepts it); GUI comment notes it's labeled SDXL-only but not gated by `sdxl_checkbox` in the dict build |
| `learning_rate_te` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:105 -- gated 'NOT sdxl'; not declared by sd3/flux1/anima/lumina/base parsers except `fine_tune.py` and `sdxl_train.py`'s own `learning_rate_te1/2` |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `train_text_encoder` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:173 -- local `train_text_encoder` checkbox written universal; not declared by `sd3_train.py`/`anima_train.py`/`lumina_train.py` parsers (they have their own text-encoder training toggles or none) |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `block_swap_h2d_only` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `blockwise_fused_optimizers` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `clip_skip` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `conditioning_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_mean` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `logit_std` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_token_length` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mem_eff_save` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `mode_scale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `reg_data_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_batch_size` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `show_timesteps_offset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_latents_validity_check` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `text_encoder_batch_size` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_cutoff` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `torch_compile` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `weighting_scheme` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## Base SD1.x/SD2.x (`fine_tune.py`)

GUI-emits (universal + this-arch-gated, from arch-matrix-finetune.md): 115 keys. Parser (Base SD1.x/SD2.x (`fine_tune.py`)): 171 args. Port: 109. Defect/dead: 6. Gap candidates: 62.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | port | GUI-emits (base) and parser both declare it |
| `async_upload` | port | port | GUI-emits (base) and parser both declare it |
| `bucket_no_upscale` | port | port | GUI-emits (base) and parser both declare it |
| `bucket_reso_steps` | port | port | GUI-emits (base) and parser both declare it |
| `cache_latents` | port | port | GUI-emits (base) and parser both declare it |
| `cache_latents_to_disk` | port | port | GUI-emits (base) and parser both declare it |
| `caption_dropout_every_n_epochs` | port | port | GUI-emits (base) and parser both declare it |
| `caption_dropout_rate` | port | port | GUI-emits (base) and parser both declare it |
| `caption_extension` | port | port | GUI-emits (base) and parser both declare it |
| `clip_skip` | port | port | GUI-emits (base) and parser both declare it |
| `color_aug` | port | port | GUI-emits (base) and parser both declare it |
| `dataset_config` | port | port | GUI-emits (base) and parser both declare it |
| `dataset_repeats` | port | port | GUI-emits (base) and parser both declare it |
| `debiased_estimation_loss` | port | port | GUI-emits (base) and parser both declare it |
| `dynamo_backend` | port | port | GUI-emits (base) and parser both declare it |
| `enable_bucket` | port | port | GUI-emits (base) and parser both declare it |
| `flip_aug` | port | port | GUI-emits (base) and parser both declare it |
| `fp8_base` | port | port | GUI-emits (base) and parser both declare it |
| `full_bf16` | port | port | GUI-emits (base) and parser both declare it |
| `full_fp16` | port | port | GUI-emits (base) and parser both declare it |
| `fused_backward_pass` | port | port | GUI-emits (base) and parser both declare it |
| `gradient_accumulation_steps` | port | port | GUI-emits (base) and parser both declare it |
| `gradient_checkpointing` | port | port | GUI-emits (base) and parser both declare it |
| `huber_c` | port | port | GUI-emits (base) and parser both declare it |
| `huber_scale` | port | port | GUI-emits (base) and parser both declare it |
| `huber_schedule` | port | port | GUI-emits (base) and parser both declare it |
| `huggingface_path_in_repo` | port | port | GUI-emits (base) and parser both declare it |
| `huggingface_repo_id` | port | port | GUI-emits (base) and parser both declare it |
| `huggingface_repo_type` | port | port | GUI-emits (base) and parser both declare it |
| `huggingface_repo_visibility` | port | port | GUI-emits (base) and parser both declare it |
| `huggingface_token` | port | port | GUI-emits (base) and parser both declare it |
| `in_json` | port | port | GUI-emits (base) and parser both declare it |
| `ip_noise_gamma` | port | port | GUI-emits (base) and parser both declare it |
| `ip_noise_gamma_random_strength` | port | port | GUI-emits (base) and parser both declare it |
| `keep_tokens` | port | port | GUI-emits (base) and parser both declare it |
| `learning_rate` | port | port | GUI-emits (base) and parser both declare it |
| `learning_rate_te` | port | port | GUI-emits (base) and parser both declare it |
| `log_config` | port | port | GUI-emits (base) and parser both declare it |
| `log_tracker_config` | port | port | GUI-emits (base) and parser both declare it |
| `log_tracker_name` | port | port | GUI-emits (base) and parser both declare it |
| `log_with` | port | port | GUI-emits (base) and parser both declare it |
| `logging_dir` | port | port | GUI-emits (base) and parser both declare it |
| `loss_type` | port | port | GUI-emits (base) and parser both declare it |
| `lr_scheduler` | port | port | GUI-emits (base) and parser both declare it |
| `lr_scheduler_args` | port | port | GUI-emits (base) and parser both declare it |
| `lr_scheduler_type` | port | port | GUI-emits (base) and parser both declare it |
| `lr_warmup_steps` | port | port | GUI-emits (base) and parser both declare it |
| `max_bucket_reso` | port | port | GUI-emits (base) and parser both declare it |
| `max_data_loader_n_workers` | port | port | GUI-emits (base) and parser both declare it |
| `max_timestep` | port | port | GUI-emits (base) and parser both declare it |
| `max_token_length` | port | port | GUI-emits (base) and parser both declare it |
| `max_train_epochs` | port | port | GUI-emits (base) and parser both declare it |
| `max_train_steps` | port | port | GUI-emits (base) and parser both declare it |
| `mem_eff_attn` | port | port | GUI-emits (base) and parser both declare it |
| `metadata_author` | port | port | GUI-emits (base) and parser both declare it |
| `metadata_description` | port | port | GUI-emits (base) and parser both declare it |
| `metadata_license` | port | port | GUI-emits (base) and parser both declare it |
| `metadata_tags` | port | port | GUI-emits (base) and parser both declare it |
| `metadata_title` | port | port | GUI-emits (base) and parser both declare it |
| `min_bucket_reso` | port | port | GUI-emits (base) and parser both declare it |
| `min_snr_gamma` | port | port | GUI-emits (base) and parser both declare it |
| `min_timestep` | port | port | GUI-emits (base) and parser both declare it |
| `mixed_precision` | port | port | GUI-emits (base) and parser both declare it |
| `multires_noise_discount` | port | port | GUI-emits (base) and parser both declare it |
| `multires_noise_iterations` | port | port | GUI-emits (base) and parser both declare it |
| `noise_offset` | port | port | GUI-emits (base) and parser both declare it |
| `noise_offset_random_strength` | port | port | GUI-emits (base) and parser both declare it |
| `optimizer_args` | port | port | GUI-emits (base) and parser both declare it |
| `optimizer_type` | port | port | GUI-emits (base) and parser both declare it |
| `output_dir` | port | port | GUI-emits (base) and parser both declare it |
| `output_name` | port | port | GUI-emits (base) and parser both declare it |
| `persistent_data_loader_workers` | port | port | GUI-emits (base) and parser both declare it |
| `pretrained_model_name_or_path` | port | port | GUI-emits (base) and parser both declare it |
| `random_crop` | port | port | GUI-emits (base) and parser both declare it |
| `resolution` | port | port | GUI-emits (base) and parser both declare it |
| `resume` | port | port | GUI-emits (base) and parser both declare it |
| `resume_from_huggingface` | port | port | GUI-emits (base) and parser both declare it |
| `sample_every_n_epochs` | port | port | GUI-emits (base) and parser both declare it |
| `sample_every_n_steps` | port | port | GUI-emits (base) and parser both declare it |
| `sample_prompts` | port | port | GUI-emits (base) and parser both declare it |
| `sample_sampler` | port | port | GUI-emits (base) and parser both declare it |
| `save_every_n_epochs` | port | port | GUI-emits (base) and parser both declare it |
| `save_every_n_steps` | port | port | GUI-emits (base) and parser both declare it |
| `save_last_n_epochs` | port | port | GUI-emits (base) and parser both declare it |
| `save_last_n_epochs_state` | port | port | GUI-emits (base) and parser both declare it |
| `save_last_n_steps` | port | port | GUI-emits (base) and parser both declare it |
| `save_last_n_steps_state` | port | port | GUI-emits (base) and parser both declare it |
| `save_model_as` | port | port | GUI-emits (base) and parser both declare it |
| `save_precision` | port | port | GUI-emits (base) and parser both declare it |
| `save_state` | port | port | GUI-emits (base) and parser both declare it |
| `save_state_on_train_end` | port | port | GUI-emits (base) and parser both declare it |
| `save_state_to_huggingface` | port | port | GUI-emits (base) and parser both declare it |
| `scale_v_pred_loss_like_noise_pred` | port | port | GUI-emits (base) and parser both declare it |
| `sdpa` | port | port | GUI-emits (base) and parser both declare it |
| `seed` | port | port | GUI-emits (base) and parser both declare it |
| `shuffle_caption` | port | port | GUI-emits (base) and parser both declare it |
| `skip_cache_check` | port | port | GUI-emits (base) and parser both declare it |
| `train_batch_size` | port | port | GUI-emits (base) and parser both declare it |
| `train_data_dir` | port | port | GUI-emits (base) and parser both declare it |
| `train_inpainting` | port | port | GUI-emits (base) and parser both declare it |
| `train_text_encoder` | port | port | GUI-emits (base) and parser both declare it |
| `v2` | port | port | GUI-emits (base) and parser both declare it |
| `v_parameterization` | port | port | GUI-emits (base) and parser both declare it |
| `v_pred_like_loss` | port | port | GUI-emits (base) and parser both declare it |
| `vae_batch_size` | port | port | GUI-emits (base) and parser both declare it |
| `wandb_api_key` | port | port | GUI-emits (base) and parser both declare it |
| `wandb_run_name` | port | port | GUI-emits (base) and parser both declare it |
| `weighted_captions` | port | port | GUI-emits (base) and parser both declare it |
| `xformers` | port | port | GUI-emits (base) and parser both declare it |
| `block_lr` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:65 -- `block_lr` written universal (`sdxl_train.py` only accepts it); GUI comment notes it's labeled SDXL-only but not gated by `sdxl_checkbox` in the dict build |
| `cache_text_encoder_outputs_to_disk` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:71 -- derived OR of 4 arch-gated pairs (sd3/flux1/anima/lumina only, no sdxl term); `fine_tune.py` does not declare this arg (base SD1.x has no external text encoder to cache) |
| `disable_mmap_load_safetensors` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:81 -- `sdxl_params.disable_mmap_load_safetensors` written universal; `fine_tune.py` does not declare this arg |
| `fused_optimizer_groups` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:89 -- `sdxl_params.fused_optimizer_groups` written universal; only `sdxl_train.py` (and coincidentally `sd3_train.py`/`flux_train.py`/`lumina_train.py`, which DO declare it) accept it -- dead for `anima_train.py`/`fine_tune.py` |
| `masked_loss` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:117 -- `advanced_training.masked_loss` written universal; `fine_tune.py` does not declare this arg |
| `noise_offset_type` | defect/dead | exclude (dead key, not ported) | arch-matrix-finetune.md:138 -- `advanced_training.noise_offset_type` written universal; NOT declared by ANY of the 6 finetune parsers (grep of sd-scripts confirms no `noise_offset_type` argparse dest anywhere) -- genuinely dead key across the whole tab, new finding not in the Move-7 seed list |
| `alpha_mask` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `cache_info` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_extention` | gap candidate | exclude | deprecated alias (typo'd duplicate of `caption_extension`, kept in sd-scripts only for backward compat) |
| `caption_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_suffix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `config_file` | gap candidate | exclude | meta -- the config-file flag itself, GUI never sets its own input mechanism as a value |
| `console_log_file` | gap candidate | exclude | meta -- console logging plumbing, not a training param |
| `console_log_level` | gap candidate | exclude | meta -- console logging plumbing |
| `console_log_simple` | gap candidate | exclude | meta -- console logging plumbing |
| `dataset_class` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `ddp_timeout` | gap candidate | exclude | distributed-internals (DDP tuning) |
| `debug_dataset` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `deepspeed` | gap candidate | exclude | distributed-internals (DeepSpeed toggle) |
| `diffusers_xformers` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_multiline_caption` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `enable_wildcard` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `face_crop_aug_range` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `fp16_master_weights_and_gradients` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `highvram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `keep_tokens_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `log_prefix` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lowram` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_decay_steps` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_num_cycles` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_power` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `max_grad_norm` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_merged_from` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_preprocessor` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_thumbnail` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `metadata_usage_hint` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `multiline_caption_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `no_half_vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_device` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals (DeepSpeed offload) |
| `output_config` | gap candidate | exclude | meta -- dumps current args to TOML, not a trainable setting |
| `resize_interpolation` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `sample_at_first` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `secondary_separator` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `skip_image_resolution` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_min` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `token_warmup_step` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `torch_compile` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=AdamW8bit`; sd-scripts keeps it as a legacy convenience flag only |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias -- superseded by `optimizer_type=Lion` |
| `use_safetensors` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `vae` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO-3) |
| `zero_stage` | gap candidate | exclude | distributed-internals (DeepSpeed ZeRO stage) |
| `zero_terminal_snr` | gap candidate | expose-advanced | mechanical default (Move 4 policy) -- not meta/deprecated/distributed-internals; needs an Advanced-accordion FieldSpec |

## Pre-training pipeline scripts (NOT part of this gap analysis)

Per `wargame/reference/arch-matrix-finetune.md` §3, two scripts run BEFORE the main
`accelerate launch <arch script> --config_file <toml>` call, only when `dataset_config`
is empty:

- `sd-scripts/finetune/merge_captions_to_metadata.py` -- caption metadata builder, invoked
  with `--caption_extension`, positional `image_folder`/output path, optional `--full_path`.
  Gated by the `generate_caption_database`/`create_caption` checkbox (arch-matrix-finetune.md:252-264).
- `sd-scripts/finetune/prepare_buckets_latents.py` -- bucketing + latent caching, invoked with
  positional paths, `--batch_size`, `--max_resolution`, `--min_bucket_reso`, `--max_bucket_reso`,
  `--mixed_precision`, optional `--full_path`. Gated by `generate_image_buckets`/`create_buckets`
  (arch-matrix-finetune.md:266-288).

These scripts have their own independent argparse surfaces (not `config_toml_data`, not
`--config_file`-driven -- they are separate CLI invocations with positional args). Their
existence is noted here for completeness but they are explicitly OUT OF SCOPE for this
`config_toml_data` gap analysis; if/when v2 needs a pre-train caching step (musubi-style),
that is a `BackendSpec` pre-train-command-builder concern (Move 3 §2), not a FieldSpec gap.

## Summary

- Total port (already correctly exposed, across 6 architectures, with overlap): 738
- Total defect/dead (GUI writes it, target parser doesn't declare it): 23
- Total gap candidates (parser declares it, GUI never writes it), summed across 6 architectures with overlap: 452
  - expose-advanced (mechanical default): 326
  - exclude (meta/deprecated/distributed-internals): 126
  - expose / defer: 0 -- no gap candidate in the finetune tab's six parsers met the bar for
    immediate `expose` promotion or maintainer-blocking `defer`; every non-excluded gap is a
    plausible advanced-accordion field (huber-loss variants, DDP/DeepSpeed toggles already
    excluded, per-arch attention/compile knobs, etc.) with no ambiguity requiring a maintainer
    call. Re-classify to `expose`/`defer` per architecture during Move 5 field authoring if an
    equivalence test surfaces a reason to.

