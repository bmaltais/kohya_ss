# Gap Analysis -- LoRA

Source: `wargame/reference/arch-matrix-lora.md` (195 GUI-emitted TOML keys, 8 architectures) vs.
`wargame/reference/trainer-args-full.md` (the 8 architectures' sd-scripts LoRA-training entry-script parsers:
`train_network.py` for sd15/sd2, plus the six architecture-specific scripts extracted 2026-07-11).
Classification: (i) GUI-emits &cap; parser = port, (ii) GUI-emits &setminus; parser = defect/dead, (iii) parser &setminus; GUI-emits = gap candidate.

## Architecture: sd15 (`train_network.py`, 198 args)

Port: 125 &middot; Defect/dead: 3 &middot; Gap candidates: 73

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_inpainting` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: sd2 (`train_network.py`, 198 args)

Port: 125 &middot; Defect/dead: 3 &middot; Gap candidates: 73

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_inpainting` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: sdxl (`sdxl_train_network.py`, 201 args)

Port: 128 &middot; Defect/dead: 3 &middot; Gap candidates: 73

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_half_vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_inpainting` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `sdxl_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `sdxl_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `sdxl_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: flux1 (`flux_train_network.py`, 228 args)

Port: 140 &middot; Defect/dead: 6 &middot; Gap candidates: 88

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `apply_t5_attn_mask` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `blocks_to_swap` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_l` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cpu_offload_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `discrete_flow_shift` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base_unet` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `guidance_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `model_prediction_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps_resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `split_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5xxl` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5xxl_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `timestep_sampling` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `double_blocks_to_swap` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 221) but `flux_train_network.py` does not declare it. This arg exists only on `flux_train.py` (Finetune); `flux_train_network.py` (LoRA) only accepts the unified `blocks_to_swap` -- copy-paste dead widget from the Finetune field set. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `flux_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `mem_eff_save` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 216) but `flux_train_network.py` does not declare it. This arg exists only on `flux_train.py` (Finetune); `flux_train_network.py` (LoRA) never added it -- copy-paste dead widget from the Finetune field set. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `flux_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `single_blocks_to_swap` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 220) but `flux_train_network.py` does not declare it. This arg exists only on `flux_train.py` (Finetune); `flux_train_network.py` (LoRA) only accepts the unified `blocks_to_swap` -- copy-paste dead widget from the Finetune field set. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `flux_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_ring_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `controlnet_model_name_or_path` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `model_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sigmoid_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: sd3 (`sd3_train_network.py`, 231 args)

Port: 148 &middot; Defect/dead: 3 &middot; Gap candidates: 83

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `blocks_to_swap` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_g` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_g_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_l` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_l_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `disable_mmap_load_safetensors` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_scaled_pos_embed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fused_backward_pass` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `keep_tokens` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_with` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logging_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logit_mean` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logit_std` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `loss_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_num_cycles` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_power` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_warmup_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `mode_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `persistent_data_loader_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pos_emb_random_crop_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `save_clip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `save_t5xxl` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `scale_v_pred_loss_like_noise_pred` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps_resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5xxl` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5xxl_device` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5xxl_dtype` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighting_scheme` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `sd3_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `sd3_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `sd3_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `apply_lg_attn_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `apply_t5_attn_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | exclude | `sd3_train_network.py` rejects --block_swap_h2d_only (not supported for SD3). |
| `block_swap_ring_size` | gap candidate | exclude | `sd3_train_network.py` rejects --block_swap_h2d_only (not supported for SD3). |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `t5xxl_max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `training_shift` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | `sd3_train_network.py` rejects --block_swap_h2d_only (not supported for SD3). |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: hunyuan_image (`hunyuan_image_train_network.py`, 227 args)

Port: 136 &middot; Defect/dead: 3 &middot; Gap candidates: 91

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `attn_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `blocks_to_swap` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `byt5` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `discrete_flow_shift` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_scaled` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_vl` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `model_prediction_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sigmoid_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `split_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_cpu` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `timestep_sampling` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_chunk_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `hunyuan_image_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `hunyuan_image_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `hunyuan_image_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_ring_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `clip_skip` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `v2` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: anima (`anima_train_network.py`, 245 args)

Port: 148 &middot; Defect/dead: 3 &middot; Gap candidates: 97

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `attn_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `blocks_to_swap` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_cache_size_limit` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_dynamic` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_fullgraph` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `discrete_flow_shift` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ip_noise_gamma_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `keep_tokens` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `llm_adapter_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `persistent_data_loader_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `prior_loss_weight` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen3` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen3_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen_image_vae_2d` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps_resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sigmoid_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `split_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5_tokenizer_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `timestep_sampling` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `torch_compile` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unsloth_offload_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_chunk_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_disable_cache` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `anima_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `anima_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `anima_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_ring_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `clip_skip` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cross_attn_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cuda_allow_tf32` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cuda_cudnn_benchmark` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `gradient_checkpointing_skip_blocks` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `llm_adapter_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mlp_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mod_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `replica_devices` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `replica_warmup_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `self_attn_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: lumina (`lumina_train_network.py`, 226 args)

Port: 137 &middot; Defect/dead: 3 &middot; Gap candidates: 89

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `ae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `async_upload` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `blocks_to_swap` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_no_upscale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `bucket_reso_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_dropout_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `color_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `debiased_estimation_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `discrete_flow_shift` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dynamo_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `flip_aug` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `fp8_base` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gemma2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gemma2_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `highvram` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_c` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huber_schedule` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_path_in_repo` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_id` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_repo_visibility` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `huggingface_token` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `masked_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_data_loader_n_workers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_timestep` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `model_prediction_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_discount` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `multires_noise_iterations` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_text_encoder_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_train_unet_only` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset_random_strength` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `scale_weight_norms` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps_resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `shuffle_caption` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sigmoid_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `skip_cache_check` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `system_prompt` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `text_encoder_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `timestep_sampling` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_flash_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `use_sage_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_pred_like_loss` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `weighted_captions` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `epoch` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 82) but `lumina_train_network.py` does not declare it. Only `max_train_epochs` exists in this parser family; likely a leftover/renamed-in-place widget -- do not port `epoch` as a distinct field. |
| `noise_offset_type` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 145) but `lumina_train_network.py` does not declare it. Likely intended to pair with `noise_offset`/`noise_offset_random_strength` but no LoRA-family parser ever added the arg. |
| `stop_text_encoder_training` | defect/dead | n/a | GUI emits this (arch-matrix-lora.md line 179) but `lumina_train_network.py` does not declare it. This arg exists only on `train_db.py` (DreamBooth); none of the seven LoRA-family scripts (train_network.py and its six arch-specific variants) declare it -- copy-paste dead widget from the DreamBooth field set. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_ring_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `clip_skip` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: moss_image (`moss_image_train_network.py`, 239 args)

Port: 140 &middot; Defect/dead: 0 &middot; Gap candidates: 99

MOSS-Image arrived in sd-scripts 0.12 and the classic GUI never had it, so no row here comes from the arch matrix: `port` marks an arg whose FieldSpec the Anima trainer already needs (232 of the 239 args are shared with `anima_train_network.py`), `gap candidate` the rest. Dispositions of shared args follow the Anima table.

| arg name | category | disposition | note |
|---|---|---|---|
| `adaptive_noise_scale` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `async_upload` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `attn_mode` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `base_weights` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `base_weights_multiplier` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `block_swap_ring_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `blocks_to_swap` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `bucket_no_upscale` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `bucket_reso_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_latents` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `cache_latents_to_disk` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `cache_text_encoder_outputs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `cache_text_encoder_outputs_to_disk` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `caption_dropout_every_n_epochs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `caption_dropout_rate` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `caption_extension` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `clip_skip` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `color_aug` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile_backend` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile_cache_size_limit` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile_dynamic` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile_fullgraph` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `compile_mode` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `conditioning_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `convrot_int8` | gap candidate | expose-advanced | MOSS-Image: ConvRot INT8 for the DiT (the fp8 replacement; halves the weight VRAM). A checkbox in Advanced. |
| `convrot_int8_bwd` | gap candidate | exclude | rare: `int8` backward needs triton and CUDA, gives no measurable gain with gradient checkpointing and quantizes the gradients (docs/moss_image_train_network.md 7.1). Stays in Additional parameters. |
| `convrot_int8_text_encoder` | gap candidate | expose-advanced | MOSS-Image: ConvRot INT8 for the Qwen3.5-9B text encoder (about 16 GB to 8 GB). A checkbox in Advanced. |
| `cpu_offload_checkpointing` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cuda_allow_tf32` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cuda_cudnn_benchmark` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dataset_config` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `dim_from_weights` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `discrete_flow_shift` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `dynamo_backend` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `enable_bucket` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `flip_aug` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `fp8_base_unet` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `full_bf16` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `full_fp16` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `gradient_accumulation_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `gradient_checkpointing` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `gradient_checkpointing_skip_blocks` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `highvram` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huber_c` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huber_scale` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huber_schedule` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huggingface_path_in_repo` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huggingface_repo_id` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huggingface_repo_type` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huggingface_repo_visibility` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `huggingface_token` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `initial_epoch` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ip_noise_gamma` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `ip_noise_gamma_random_strength` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `keep_tokens` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `learning_rate` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `log_config` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_tracker_config` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `log_tracker_name` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `log_with` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `logging_dir` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `loss_type` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lr_scheduler_args` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_num_cycles` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lr_scheduler_power` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_type` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `lr_warmup_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `masked_loss` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_bucket_reso` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_data_loader_n_workers` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_grad_norm` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_timestep` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_train_epochs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_train_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `max_validation_steps` | gap candidate | expose | Companion to validation_split; caps validation run length, directly user-relevant. |
| `mem_eff_attn` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_author` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_description` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_is_negative_embedding` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_license` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_tags` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_title` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `min_bucket_reso` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `min_snr_gamma` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `min_timestep` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `mixed_precision` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `moss_max_token_length` | gap candidate | expose-advanced | MOSS-Image: maximum text tokens including the chat template (default and limit 4096). |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multires_noise_discount` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `multires_noise_iterations` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_alpha` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_args` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_dim` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_dropout` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_module` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_train_text_encoder_only` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_train_unet_only` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `network_weights` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `no_half_vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `no_metadata` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `noise_offset` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `noise_offset_random_strength` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `optimizer_args` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `optimizer_type` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `output_dir` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `output_name` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `persistent_data_loader_workers` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `pretrained_model_name_or_path` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `prior_loss_weight` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `random_crop` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `reg_data_dir` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `replica_devices` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `replica_warmup_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `resolution` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `resume` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `resume_from_huggingface` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `run_control` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_every_n_epochs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sample_every_n_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sample_prompts` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sample_sampler` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sample_uncond_skip_layers` | gap candidate | expose-advanced | MOSS-Image: DiT blocks skipped in the negative CFG branch of sample images (official 22). |
| `save_every_n_epochs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_every_n_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_last_n_epochs` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_last_n_epochs_state` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_last_n_steps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_last_n_steps_state` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_model_as` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_precision` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_state` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_state_on_train_end` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `save_state_to_huggingface` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `scale_v_pred_loss_like_noise_pred` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `scale_weight_norms` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sdpa` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `seed` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `show_timesteps` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `show_timesteps_resolution` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `shuffle_caption` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `sigmoid_scale` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `skip_cache_check` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `skip_until_initial_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `split_attn` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `text_encoder` | gap candidate | expose | Required path of the Qwen3.5-9B text encoder (first shard or the ComfyUI file); shown in Essentials. The HunyuanImage trainer has the same argument for Qwen2.5-VL. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `text_encoder_blocks_to_swap` | gap candidate | expose-advanced | MOSS-Image: stream N of the 32 text encoder layers from the CPU so the outputs can be cached on a small GPU. |
| `text_encoder_lr` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `timestep_sampling` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `train_batch_size` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `train_data_dir` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `train_inpainting` | gap candidate | exclude | no effect on this architecture: sd-scripts reads `train_inpainting` only in the SD1/SD2/SDXL trainers (train_network.py's default loop, train_db.py, sdxl_train.py, fine_tune.py, train_textual_inversion.py); this trainer's loss path never uses the masked image, so the flag would only slow training. |
| `training_comment` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `unet_lr` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `unsloth_offload_checkpointing` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `v2` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `v_parameterization` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `v_pred_like_loss` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `vae` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `vae_batch_size` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `validate_every_n_epochs` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validate_every_n_steps` | gap candidate | expose | Companion to validation_split; controls validation cadence, directly user-relevant. |
| `validation_seed` | gap candidate | expose | Companion to validation_split; needed for reproducible validation splits. |
| `validation_split` | gap candidate | expose | Clearly useful, user-facing feature (held-out validation-loss tracking) the current GUI never surfaces at all; promote out of Advanced. |
| `wandb_api_key` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `wandb_run_name` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `weighted_captions` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `xformers` | port | n/a | Shared with Anima: the same FieldSpec. (The classic GUI has no MOSS-Image; it emits this key for Anima.) |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Summary across all 9 architectures

- Total gap candidates: **766**
- `expose`: 46
- `expose-advanced`: 539
- `exclude`: 181
- `defer`: 0

### Confirmed defect/dead keys (GUI-emits but parser does not accept), by architecture

| key | affected architectures | matrix citation |
|---|---|---|
| `double_blocks_to_swap` | flux1 | arch-matrix-lora.md line 221 |
| `epoch` | sd15, sd2, sdxl, flux1, sd3, hunyuan_image, anima, lumina | arch-matrix-lora.md line 82 |
| `mem_eff_save` | flux1 | arch-matrix-lora.md line 216 |
| `noise_offset_type` | sd15, sd2, sdxl, flux1, sd3, hunyuan_image, anima, lumina | arch-matrix-lora.md line 145 |
| `single_blocks_to_swap` | flux1 | arch-matrix-lora.md line 220 |
| `stop_text_encoder_training` | sd15, sd2, sdxl, flux1, sd3, hunyuan_image, anima, lumina | arch-matrix-lora.md line 179 |
