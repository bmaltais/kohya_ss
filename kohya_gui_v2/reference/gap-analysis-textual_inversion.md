# Gap Analysis -- Textual Inversion

Source: `wargame/reference/arch-matrix-textual_inversion.md` (114 GUI-emitted TOML keys) vs.
`wargame/reference/trainer-args-full.md` (`train_textual_inversion.py` 171 args, `sdxl_train_textual_inversion.py` 172 args).
Classification: (i) GUI-emits ∩ parser = port, (ii) GUI-emits ∖ parser = defect/dead, (iii) parser ∖ GUI-emits = gap candidate.

## Finding: `stop_text_encoder_training_pct` (not in either table below)

This widget is **not part of `config_toml_data` at all** -- it never reaches the 114-key emitted
set, so it does not surface via the port/defect/gap-candidate diff mechanism used for the tables
below (that mechanism only compares TOML keys the GUI actually writes against parser args). It is
confirmed as a genuine dead/unreachable field: `textual_inversion_gui.py` explicitly comments it
out of `config_toml_data` (lines 714-717, 879-880) because *"neither `train_textual_inversion.py`
nor `sdxl_train_textual_inversion.py` accept it"* (see `arch-matrix-textual_inversion.md` lines
219-230). It survives only as a JSON-layer alias (`_TRAIN_TO_CONFIG_ALIASES`) for GUI-state
persistence. **v2 disposition**: model as `gui_only=True` with no TOML target (per the arch matrix's
own recommendation) -- do not add a `FieldSpec` that writes a TOML key for it, and register it in
the Move 7 known-defect register as a "dead widget, not ported" entry (old-GUI citation:
`textual_inversion_gui.py:714-717,879-880`).

## Architecture: sd_v1v2 (`train_textual_inversion.py`, 173 args)

Port: 109 · Defect/dead: 5 · Gap candidates: 64

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `init_word` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `keep_tokens` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_with` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logging_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `loss_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_num_cycles` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_power` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_warmup_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mem_eff_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_author` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_description` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_license` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_tags` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_title` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_snr_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mixed_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_half_vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `num_vectors_per_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `persistent_data_loader_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `prior_loss_weight` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `random_crop` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `reg_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resume` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resume_from_huggingface` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_prompts` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_sampler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_epochs_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_model_as` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_on_train_end` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_to_huggingface` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `scale_v_pred_loss_like_noise_pred` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `token_string` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_object_template` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_style_template` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | defect/dead | n/a | GUI emits this (arch-matrix-textual_inversion.md line 46) but NEITHER `train_textual_inversion.py` nor `sdxl_train_textual_inversion.py` declares it -- TI has no caption-dropout concept in its parser. Harmless (extra TOML key tolerated as a namespace attribute per Move 1 recon), but a copy-paste dead widget from LoRA/DreamBooth's field set. |
| `disable_mmap_load_safetensors` | defect/dead | n/a | Only a defect for the **sd_v1v2** (`train_textual_inversion.py`) architecture -- that parser has no such arg. Per arch-matrix-textual_inversion.md line 17/51 ("sdxl-only (soft)" gating), the GUI writes this key regardless of the `sdxl` checkbox state; it is correctly accepted by `sdxl_train_textual_inversion.py` (see that architecture's table below, where it is a `port`). |
| `epoch` | defect/dead | n/a | GUI emits `epoch` (arch-matrix-textual_inversion.md line 54, forced `int()`) but no TI parser declares an `epoch` arg -- only `max_train_epochs` exists. Likely a leftover/renamed-in-place widget; v2 should NOT port `epoch` as a distinct field (it is not the same key as `max_train_epochs`, which IS ported separately). |
| `no_token_padding` | defect/dead | n/a | GUI emits this (present in DreamBooth's `train_db.py` parser) but neither TI parser declares it -- copy-paste dead widget from the DreamBooth field set. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this but neither TI parser declares it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` (as it does in other trainers) but TI's parser never added the arg. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `full_bf16` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `highvram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `masked_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_grad_norm` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_is_negative_embedding` | gap candidate | expose | TI-specific and directly relevant to a core TI use case (training negative/undesirable-concept embeddings) that the current GUI never surfaces at all -- more valuable than a generic metadata_* field, promote out of Advanced. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | expose-advanced | sd-scripts supports inpainting training in train_textual_inversion.py (and sdxl_train_textual_inversion.py inherits it); v1 never offered it. Lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: sdxl (`sdxl_train_textual_inversion.py`, 174 args)

Port: 110 · Defect/dead: 4 · Gap candidates: 64

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `disable_mmap_load_safetensors` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `init_word` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `keep_tokens` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_with` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logging_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `loss_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_num_cycles` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_power` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_warmup_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mem_eff_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_author` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_description` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_license` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_tags` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `metadata_title` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_snr_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mixed_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_half_vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `num_vectors_per_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `persistent_data_loader_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `prior_loss_weight` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `random_crop` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `reg_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resume` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resume_from_huggingface` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_prompts` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sample_sampler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_epochs_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_model_as` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_on_train_end` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_to_huggingface` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `scale_v_pred_loss_like_noise_pred` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `token_string` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_object_template` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_style_template` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | defect/dead | n/a | GUI emits this (arch-matrix-textual_inversion.md line 46) but NEITHER `train_textual_inversion.py` nor `sdxl_train_textual_inversion.py` declares it -- TI has no caption-dropout concept in its parser. Harmless (extra TOML key tolerated as a namespace attribute per Move 1 recon), but a copy-paste dead widget from LoRA/DreamBooth's field set. |
| `epoch` | defect/dead | n/a | GUI emits `epoch` (arch-matrix-textual_inversion.md line 54, forced `int()`) but no TI parser declares an `epoch` arg -- only `max_train_epochs` exists. Likely a leftover/renamed-in-place widget; v2 should NOT port `epoch` as a distinct field (it is not the same key as `max_train_epochs`, which IS ported separately). |
| `no_token_padding` | defect/dead | n/a | GUI emits this (present in DreamBooth's `train_db.py` parser) but neither TI parser declares it -- copy-paste dead widget from the DreamBooth field set. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this but neither TI parser declares it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` (as it does in other trainers) but TI's parser never added the arg. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `full_bf16` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `highvram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `masked_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_grad_norm` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_is_negative_embedding` | gap candidate | expose | TI-specific and directly relevant to a core TI use case (training negative/undesirable-concept embeddings) that the current GUI never surfaces at all -- more valuable than a generic metadata_* field, promote out of Advanced. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | expose-advanced | sd-scripts supports inpainting training in train_textual_inversion.py (and sdxl_train_textual_inversion.py inherits it); v1 never offered it. Lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Disposition breakdown

- sd_v1v2: 1 expose, 44 expose-advanced, 19 exclude, 0 defer (of 64 gap candidates)
- sdxl: 1 expose, 44 expose-advanced, 19 exclude, 0 defer (of 64 gap candidates)
