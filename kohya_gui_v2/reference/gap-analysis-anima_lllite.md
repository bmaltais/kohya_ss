# Gap Analysis -- Anima LLLite

Source: `wargame/reference/arch-matrix-anima_lllite.md` (85 GUI-emitted TOML keys) vs.
`wargame/reference/trainer-args-full.md` (`anima_train_control_net_lllite.py`, 219 args --
LLLite's only architecture, so this is the single required parser; no additional extraction was
needed for this training type per the task brief).
Classification: (i) GUI-emits ∩ parser = port, (ii) GUI-emits ∖ parser = defect/dead, (iii) parser ∖ GUI-emits = gap candidate.

## Architecture-specific exclude notes

Anima LLLite's own module docstring documents that its backend **asserts** (crashes) if any of
`blocks_to_swap`, `cpu_offload_checkpointing`, `unsloth_offload_checkpointing`, `deepspeed`, or
`fused_backward_pass` are enabled (`arch-matrix-anima_lllite.md` line 18, confirmed the current
GUI already deliberately hides `unsloth_offload_checkpointing` via
`show_unsloth_offload_checkpointing=False` at `anima_lllite_gui.py:963`, and exposes no widgets at
all for the other four). These five gap-candidate args are therefore dispositioned `exclude` for
THIS architecture specifically -- not because they're globally meta/deprecated (three of the five
are legitimate memory-management options for other training types), but because exposing them here
would let a user configure a guaranteed-crash combination. This is an architecture-specific
exclusion, distinct from the mechanical meta/deprecated/distributed-internals exclude set.

## Architecture: anima_lllite (`anima_train_control_net_lllite.py`, 228 args, single architecture)

Port: 83 · Defect/dead: 2 · Gap candidates: 145

| arg name | category | disposition | note |
|---|---|---|---|
| `attn_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_latents_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cache_text_encoder_outputs_to_disk` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `caption_extension` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_backend` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_cache_size_limit` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_dynamic` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_fullgraph` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `compile_mode` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `cond_emb_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `conditioning_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dataset_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `discrete_flow_shift` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `enable_bucket` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_cond_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_cond_in_channels` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_cond_resblocks` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_inpaint_masked_input` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_mlp_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_multiplier` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_target_layers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lllite_use_aspp` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `llm_adapter_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_config` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_tracker_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `log_with` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `logging_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_num_cycles` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_scheduler_power` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `lr_warmup_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_bucket_reso` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mixed_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen3` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen3_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `qwen_image_vae_2d` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `resume` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_epochs` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_model_as` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_on_train_end` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `show_timesteps_resolution` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sigmoid_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `split_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5_max_token_length` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `t5_tokenizer_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `timestep_sampling` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `torch_compile` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_batch_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `train_data_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_chunk_size` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `vae_disable_cache` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_metadata` | defect/dead | n/a | GUI emits this (arch-matrix-anima_lllite.md line 47) but `anima_train_control_net_lllite.py`'s parser does not declare `no_metadata` at all -- unlike every other trainer in this project (LoRA/DB/FT/TI/LeCo all have it), the Anima LLLite backend has no metadata-suppression arg. Harmless (extra TOML key tolerated as a namespace attribute per Move 1 recon) but a copy-paste dead widget. |
| `training_comment` | defect/dead | n/a | GUI emits this (arch-matrix-anima_lllite.md line 46) but the parser does not declare `training_comment`. Same class of copy-paste dead widget as `no_metadata` -- likely both should be dropped or the backend should gain the args (backend-adjacent defect, out of scope for this GUI-only project per Abort Condition #1). |
| `adaptive_noise_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `alpha_mask` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `async_upload` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `block_swap_h2d_only` | gap candidate | exclude | **Anima LLLite backend asserts on blocks_to_swap** (see the architecture-specific exclude notes), and this option only acts on top of block swap. Do not expose. |
| `block_swap_ring_size` | gap candidate | exclude | **Anima LLLite backend asserts on blocks_to_swap** (see the architecture-specific exclude notes), and this option only acts on top of block swap. Do not expose. |
| `blocks_to_swap` | gap candidate | exclude | **Anima LLLite backend asserts if enabled** (module docstring lines 1-6, confirmed by arch-matrix-anima_lllite.md line 18: "the backend asserts if blocks_to_swap / cpu_offload_checkpointing / unsloth_offload_checkpointing / deepspeed / fused_backward_pass are enabled"). Do not expose -- would let a user configure a guaranteed-crash combination. |
| `bucket_no_upscale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `bucket_reso_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `cache_info` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_dropout_every_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_extention` | gap candidate | exclude | deprecated misspelled alias of caption_extension (already ported). |
| `caption_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_suffix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `caption_tag_dropout_rate` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `clip_skip` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `color_aug` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `cpu_offload_checkpointing` | gap candidate | exclude | **Anima LLLite backend asserts if enabled** (same citation as blocks_to_swap). Do not expose. |
| `cross_attn_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `cuda_allow_tf32` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `cuda_cudnn_benchmark` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `dataset_class` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `dataset_repeats` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `debug_dataset` | gap candidate | exclude | meta/debug: dumps dataset info and exits without training; not a training field. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. Also asserted-against by this backend (see cpu_offload_checkpointing note). |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `dynamo_backend` | gap candidate | exclude | accelerate-launch flag: the GUI writes it to the launcher prefix, never the TOML (see the accelerate-launch-only note above); a TOML FieldSpec would collide with it. |
| `enable_multiline_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `enable_wildcard` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `face_crop_aug_range` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `flip_aug` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `fp16_master_weights_and_gradients` | gap candidate | exclude | distributed-internals: DeepSpeed fp16 master-weights flag. |
| `fp8_base` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | exclude | **Anima LLLite backend asserts if enabled** (same citation as blocks_to_swap). Do not expose for this architecture (note: for TI/LeCo, where the backend does not assert, this same arg is expose-advanced -- exclusion here is architecture-specific, not universal). |
| `gradient_checkpointing_skip_blocks` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `highvram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huber_c` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huber_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huber_schedule` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huggingface_path_in_repo` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huggingface_repo_id` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huggingface_repo_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huggingface_repo_visibility` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `huggingface_token` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `in_json` | gap candidate | exclude | deprecated legacy caption-metadata JSON format, superseded by caption_extension/dataset_config. |
| `ip_noise_gamma` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `ip_noise_gamma_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `keep_tokens` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `keep_tokens_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `llm_adapter_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `logit_mean` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `logit_std` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `loss_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `lr_scheduler_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `masked_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `max_data_loader_n_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `max_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `mem_eff_attn` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_author` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_description` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_is_negative_embedding` | gap candidate | expose | Metadata field with concrete training-relevance for embedding-style outputs; promote out of Advanced. |
| `metadata_license` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_merged_from` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_preprocessor` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_tags` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_thumbnail` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_title` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_trigger_phrase` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `metadata_usage_hint` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `min_snr_gamma` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `min_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `mlp_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `mod_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `mode_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `multiline_caption_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `multires_noise_discount` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `multires_noise_iterations` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `noise_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `noise_offset_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `offload_optimizer_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_optimizer_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `offload_param_device` | gap candidate | exclude | distributed-internals: DeepSpeed offload target. |
| `offload_param_nvme_path` | gap candidate | exclude | distributed-internals: DeepSpeed NVMe offload path. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `persistent_data_loader_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `random_crop` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `reg_data_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `resize_interpolation` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `resume_from_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sample_every_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sample_every_n_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sample_prompts` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sample_sampler` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `save_last_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `save_last_n_epochs_state` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `save_state_to_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `scale_v_pred_loss_like_noise_pred` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `sdpa` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `secondary_separator` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `self_attn_lr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `show_timesteps_offset` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `shuffle_caption` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `skip_cache_check` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `skip_image_resolution` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `skip_latents_validity_check` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `text_encoder_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `timestep_cutoff` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `timestep_uniform_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `token_warmup_min` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `token_warmup_step` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `train_inpainting` | gap candidate | exclude | no effect: anima_train_control_net_lllite.py never reads the inpainting masks; its own inpainting is `lllite_cond_in_channels` 4 with `lllite_inpaint_masked_input`, both already controls. |
| `unsloth_offload_checkpointing` | gap candidate | exclude | **Anima LLLite backend asserts if enabled** (same citation as blocks_to_swap). Also confirmed: `animaTraining(..., show_unsloth_offload_checkpointing=False)` at `anima_lllite_gui.py:963` -- the current GUI already deliberately hides this widget for the same reason. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `use_pinned_memory_for_block_swap` | gap candidate | exclude | **Anima LLLite backend asserts on blocks_to_swap** (see the architecture-specific exclude notes), and this option only acts on top of block swap. Do not expose. |
| `use_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `v2` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `v_parameterization` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `v_pred_like_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `vae_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `weighted_captions` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `weighting_scheme` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `xformers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |
| `zero3_init_flag` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero3_save_16bit_model` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 flag. |
| `zero_stage` | gap candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector. |
| `zero_terminal_snr` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals/backend-asserted; lands in an Advanced accordion group. |

## Disposition breakdown

- 1 expose, 116 expose-advanced, 28 exclude, 0 defer (of 145 gap candidates)
