# Gap Analysis -- DreamBooth Tab, All 4 Architectures

Generated 2026-07-11, checkpoint B0 (Move 4). Cross-references `wargame/reference/arch-matrix-dreambooth.md` (GUI-emits, 116 dict keys / 154 table rows counting split_mode/train_blocks and dual-source clip_l/t5xxl separately) against `wargame/reference/trainer-args-full.md` (parser ground truth via `setup_parser()` introspection).

**Category definitions:** (i) `port` = GUI-emits ∩ parser. (ii) `defect` = GUI-emits ∖ parser (GUI writes a TOML key the architecture's actual entry script does not declare -- tolerated today only because `--config_file` silently accepts unknown namespace keys). (iii) `gap-candidate` = parser ∖ GUI-emits (trainer accepts it, GUI never exposes a widget for it); each gets a disposition: `expose` (promoted, one-line reason), `expose-advanced` (mechanical default), `exclude` (meta-arg / deprecated alias / distributed-internals), `defer` (genuinely ambiguous, none identified for DreamBooth).

## SD1.x/2.x (default) -- `train_db.py`

GUI-emits: 119 (of 154 matrix rows, arch-applicable subset) | Parser: 173 args | Port: 115 | Defect: 4 | Gap-candidates: 58

| arg name | category | disposition | note |
|---|---|---|---|
| `disable_mmap_load_safetensors` | defect | n/a (dead/unaccepted key) | GUI emits universally (dreambooth_gui.py, matrix row ~42) but train_db.py's parser does not declare this arg (only sdxl_train.py/sd3_train.py/flux_train.py do) -- SD1.x/2.x-only defect. |
| `epoch` | defect | n/a (dead/unaccepted key) | GUI emits `epoch` as a TOML key (dreambooth_gui.py:958, matrix row 20) but no current sd-scripts DreamBooth/Finetune parser declares an `epoch` arg -- only `max_train_epochs`. Not cited in the matrix as a known-dead field like split_mode/train_blocks, but is a genuine GUI-emits-not-in-parser defect (tolerated only because --config_file ignores unknown keys). |
| `fused_optimizer_groups` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~51) but train_db.py's parser does not declare this arg (only sdxl_train.py/sd3_train.py/flux_train.py do). SD1.x/2.x-only defect. |
| `noise_offset_type` | defect | n/a (dead/unaccepted key) | GUI emits `noise_offset_type` universally (matrix row ~104) but no current sd-scripts trainer parser (train_db.py/sdxl_train.py/sd3_train.py/flux_train.py) declares this arg; only appears in stale sd-scripts test TOML fixtures. Likely a leftover from an old sd-scripts version. |
| `adaptive_noise_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `async_upload` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_no_upscale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_reso_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_extension` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_skip` | port | n/a (already ported) | GUI-emits ∩ parser |
| `color_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dataset_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `debiased_estimation_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dynamo_backend` | port | n/a (already ported) | GUI-emits ∩ parser |
| `enable_bucket` | port | n/a (already ported) | GUI-emits ∩ parser |
| `flip_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fp8_base` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_bf16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_fp16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_backward_pass` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_accumulation_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_checkpointing` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_c` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_schedule` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_path_in_repo` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_id` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_visibility` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_token` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `keep_tokens` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate_te` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_with` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logging_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `loss_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_num_cycles` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_power` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_warmup_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `masked_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_data_loader_n_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_grad_norm` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_token_length` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mem_eff_attn` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_author` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_description` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_license` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_tags` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_title` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_snr_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mixed_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_discount` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_iterations` | port | n/a (already ported) | GUI-emits ∩ parser |
| `no_token_padding` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `persistent_data_loader_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `pretrained_model_name_or_path` | port | n/a (already ported) | GUI-emits ∩ parser |
| `prior_loss_weight` | port | n/a (already ported) | GUI-emits ∩ parser |
| `random_crop` | port | n/a (already ported) | GUI-emits ∩ parser |
| `reg_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume_from_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_prompts` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_sampler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_model_as` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_on_train_end` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_to_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `scale_v_pred_loss_like_noise_pred` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sdpa` | port | n/a (already ported) | GUI-emits ∩ parser |
| `seed` | port | n/a (already ported) | GUI-emits ∩ parser |
| `shuffle_caption` | port | n/a (already ported) | GUI-emits ∩ parser |
| `skip_cache_check` | port | n/a (already ported) | GUI-emits ∩ parser |
| `stop_text_encoder_training` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_inpainting` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v2` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_parameterization` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_pred_like_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_api_key` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_run_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `weighted_captions` | port | n/a (already ported) | GUI-emits ∩ parser |
| `xformers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `alpha_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `cache_info` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_extention` | gap-candidate | exclude | deprecated misspelled alias of caption_extension (kept in parser for back-compat only) |
| `caption_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_suffix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_tag_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `conditioning_data_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `config_file` | gap-candidate | exclude | meta: identifies the TOML file itself, not a trainer setting |
| `console_log_file` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_level` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_simple` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `dataset_class` | gap-candidate | exclude | developer-only Python dotted-import-path hook for a custom Dataset class, not GUI-appropriate |
| `ddp_gradient_as_bucket_view` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_static_graph` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_timeout` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `debug_dataset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `deepspeed` | gap-candidate | exclude | distributed-internals: DeepSpeed enable toggle |
| `enable_multiline_caption` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_wildcard` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `face_crop_aug_range` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `fp16_master_weights_and_gradients` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `highvram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `keep_tokens_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `log_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lowram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_decay_steps` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_min_lr_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_timescale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_is_negative_embedding` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_merged_from` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_preprocessor` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_thumbnail` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_trigger_phrase` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_usage_hint` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `multiline_caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `no_half_vae` | gap-candidate | expose | SDXL DreamBooth already exposes this; SD1.x/2.x GUI omits it even though train_db.py's parser accepts it -- straightforward parity fix |
| `offload_optimizer_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_optimizer_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `offload_param_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_param_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `output_config` | gap-candidate | exclude | meta: dumps current args back to TOML, a debug/introspection feature not a training param |
| `resize_interpolation` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `sample_at_first` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `save_n_epoch_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `secondary_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_image_resolution` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_min` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_step` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `tokenizer_cache_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `torch_compile` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `use_8bit_adam` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=AdamW8bit |
| `use_lion_optimizer` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=Lion |
| `use_safetensors` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `zero3_init_flag` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 init flag |
| `zero3_save_16bit_model` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 save-format flag |
| `zero_stage` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector |
| `zero_terminal_snr` | gap-candidate | expose | real training-quality flag (v-pred zero-terminal-SNR fix), distinct from the deepspeed 'zero_stage' family despite the name; cheap, high-value, already implicitly relevant to v_parameterization users |

## SDXL -- `sdxl_train.py`

GUI-emits: 123 (of 154 matrix rows, arch-applicable subset) | Parser: 180 args | Port: 118 | Defect: 5 | Gap-candidates: 62

| arg name | category | disposition | note |
|---|---|---|---|
| `epoch` | defect | n/a (dead/unaccepted key) | GUI emits `epoch` as a TOML key (dreambooth_gui.py:958, matrix row 20) but no current sd-scripts DreamBooth/Finetune parser declares an `epoch` arg -- only `max_train_epochs`. Not cited in the matrix as a known-dead field like split_mode/train_blocks, but is a genuine GUI-emits-not-in-parser defect (tolerated only because --config_file ignores unknown keys). |
| `no_token_padding` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~101, DreamBooth-specific no-padding tokenization mode) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight/stop_text_encoder_training. |
| `noise_offset_type` | defect | n/a (dead/unaccepted key) | GUI emits `noise_offset_type` universally (matrix row ~104) but no current sd-scripts trainer parser (train_db.py/sdxl_train.py/sd3_train.py/flux_train.py) declares this arg; only appears in stale sd-scripts test TOML fixtures. Likely a leftover from an old sd-scripts version. |
| `prior_loss_weight` | defect | n/a (dead/unaccepted key) | GUI emits `prior_loss_weight` universally (matrix row ~111, DreamBooth regularization-image loss weight) but sdxl_train.py/sd3_train.py/flux_train.py (reused from Finetune) do not declare this arg -- it's a train_db.py-only DreamBooth concept. SDXL/SD3/FLUX.1-only defect: the current GUI's DreamBooth tab silently emits a key the underlying Finetune-derived script cannot consume for these three architectures. |
| `stop_text_encoder_training` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~137) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only DreamBooth concept). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight. |
| `adaptive_noise_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `async_upload` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_no_upscale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_reso_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_text_encoder_outputs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_extension` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_skip` | port | n/a (already ported) | GUI-emits ∩ parser |
| `color_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dataset_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `debiased_estimation_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `disable_mmap_load_safetensors` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dynamo_backend` | port | n/a (already ported) | GUI-emits ∩ parser |
| `enable_bucket` | port | n/a (already ported) | GUI-emits ∩ parser |
| `flip_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fp8_base` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_bf16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_fp16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_backward_pass` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_optimizer_groups` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_accumulation_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_checkpointing` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_c` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_schedule` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_path_in_repo` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_id` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_visibility` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_token` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `keep_tokens` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate_te1` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate_te2` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_with` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logging_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `loss_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_num_cycles` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_power` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_warmup_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `masked_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_data_loader_n_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_grad_norm` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_token_length` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mem_eff_attn` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_author` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_description` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_license` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_tags` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_title` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_snr_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mixed_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_discount` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_iterations` | port | n/a (already ported) | GUI-emits ∩ parser |
| `no_half_vae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `persistent_data_loader_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `pretrained_model_name_or_path` | port | n/a (already ported) | GUI-emits ∩ parser |
| `random_crop` | port | n/a (already ported) | GUI-emits ∩ parser |
| `reg_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume_from_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_prompts` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_sampler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_model_as` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_on_train_end` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_to_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `scale_v_pred_loss_like_noise_pred` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sdpa` | port | n/a (already ported) | GUI-emits ∩ parser |
| `seed` | port | n/a (already ported) | GUI-emits ∩ parser |
| `shuffle_caption` | port | n/a (already ported) | GUI-emits ∩ parser |
| `skip_cache_check` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_inpainting` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_text_encoder` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v2` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_parameterization` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_pred_like_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_api_key` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_run_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `weighted_captions` | port | n/a (already ported) | GUI-emits ∩ parser |
| `xformers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `alpha_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `block_lr` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `cache_info` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `cache_text_encoder_outputs_to_disk` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_extention` | gap-candidate | exclude | deprecated misspelled alias of caption_extension (kept in parser for back-compat only) |
| `caption_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_suffix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_tag_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `conditioning_data_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `config_file` | gap-candidate | exclude | meta: identifies the TOML file itself, not a trainer setting |
| `console_log_file` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_level` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_simple` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `dataset_class` | gap-candidate | exclude | developer-only Python dotted-import-path hook for a custom Dataset class, not GUI-appropriate |
| `dataset_repeats` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `ddp_gradient_as_bucket_view` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_static_graph` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_timeout` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `debug_dataset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `deepspeed` | gap-candidate | exclude | distributed-internals: DeepSpeed enable toggle |
| `diffusers_xformers` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_multiline_caption` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_wildcard` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `face_crop_aug_range` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `fp16_master_weights_and_gradients` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `highvram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `in_json` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `keep_tokens_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `log_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lowram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_decay_steps` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_min_lr_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_timescale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_is_negative_embedding` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_merged_from` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_preprocessor` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_thumbnail` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_trigger_phrase` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_usage_hint` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `multiline_caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `offload_optimizer_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_optimizer_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `offload_param_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_param_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `output_config` | gap-candidate | exclude | meta: dumps current args back to TOML, a debug/introspection feature not a training param |
| `resize_interpolation` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `sample_at_first` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `save_n_epoch_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `secondary_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_image_resolution` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_min` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_step` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `tokenizer_cache_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `torch_compile` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `use_8bit_adam` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=AdamW8bit |
| `use_lion_optimizer` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=Lion |
| `use_safetensors` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `zero3_init_flag` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 init flag |
| `zero3_save_16bit_model` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 save-format flag |
| `zero_stage` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector |
| `zero_terminal_snr` | gap-candidate | expose | real training-quality flag (v-pred zero-terminal-SNR fix), distinct from the deepspeed 'zero_stage' family despite the name; cheap, high-value, already implicitly relevant to v_parameterization users |

## SD3/3.5 -- `sd3_train.py`

GUI-emits: 134 (of 154 matrix rows, arch-applicable subset) | Parser: 213 args | Port: 129 | Defect: 5 | Gap-candidates: 84

| arg name | category | disposition | note |
|---|---|---|---|
| `epoch` | defect | n/a (dead/unaccepted key) | GUI emits `epoch` as a TOML key (dreambooth_gui.py:958, matrix row 20) but no current sd-scripts DreamBooth/Finetune parser declares an `epoch` arg -- only `max_train_epochs`. Not cited in the matrix as a known-dead field like split_mode/train_blocks, but is a genuine GUI-emits-not-in-parser defect (tolerated only because --config_file ignores unknown keys). |
| `no_token_padding` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~101, DreamBooth-specific no-padding tokenization mode) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight/stop_text_encoder_training. |
| `noise_offset_type` | defect | n/a (dead/unaccepted key) | GUI emits `noise_offset_type` universally (matrix row ~104) but no current sd-scripts trainer parser (train_db.py/sdxl_train.py/sd3_train.py/flux_train.py) declares this arg; only appears in stale sd-scripts test TOML fixtures. Likely a leftover from an old sd-scripts version. |
| `prior_loss_weight` | defect | n/a (dead/unaccepted key) | GUI emits `prior_loss_weight` universally (matrix row ~111, DreamBooth regularization-image loss weight) but sdxl_train.py/sd3_train.py/flux_train.py (reused from Finetune) do not declare this arg -- it's a train_db.py-only DreamBooth concept. SDXL/SD3/FLUX.1-only defect: the current GUI's DreamBooth tab silently emits a key the underlying Finetune-derived script cannot consume for these three architectures. |
| `stop_text_encoder_training` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~137) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only DreamBooth concept). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight. |
| `adaptive_noise_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `async_upload` | port | n/a (already ported) | GUI-emits ∩ parser |
| `blocks_to_swap` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_no_upscale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_reso_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_text_encoder_outputs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_text_encoder_outputs_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_extension` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_g` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_l` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_skip` | port | n/a (already ported) | GUI-emits ∩ parser |
| `color_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dataset_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `debiased_estimation_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `disable_mmap_load_safetensors` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dynamo_backend` | port | n/a (already ported) | GUI-emits ∩ parser |
| `enable_bucket` | port | n/a (already ported) | GUI-emits ∩ parser |
| `flip_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fp8_base` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_bf16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_fp16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_backward_pass` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_optimizer_groups` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_accumulation_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_checkpointing` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_c` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_schedule` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_path_in_repo` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_id` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_visibility` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_token` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `keep_tokens` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_with` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logging_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logit_mean` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logit_std` | port | n/a (already ported) | GUI-emits ∩ parser |
| `loss_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_num_cycles` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_power` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_warmup_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `masked_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_data_loader_n_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_grad_norm` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_token_length` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mem_eff_attn` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_author` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_description` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_license` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_tags` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_title` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_snr_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mixed_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mode_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_discount` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_iterations` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `persistent_data_loader_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `pretrained_model_name_or_path` | port | n/a (already ported) | GUI-emits ∩ parser |
| `random_crop` | port | n/a (already ported) | GUI-emits ∩ parser |
| `reg_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume_from_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_prompts` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_sampler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_clip` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_model_as` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_on_train_end` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_to_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_t5xxl` | port | n/a (already ported) | GUI-emits ∩ parser |
| `scale_v_pred_loss_like_noise_pred` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sdpa` | port | n/a (already ported) | GUI-emits ∩ parser |
| `seed` | port | n/a (already ported) | GUI-emits ∩ parser |
| `show_timesteps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `show_timesteps_resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `shuffle_caption` | port | n/a (already ported) | GUI-emits ∩ parser |
| `skip_cache_check` | port | n/a (already ported) | GUI-emits ∩ parser |
| `t5xxl` | port | n/a (already ported) | GUI-emits ∩ parser |
| `t5xxl_device` | port | n/a (already ported) | GUI-emits ∩ parser |
| `t5xxl_dtype` | port | n/a (already ported) | GUI-emits ∩ parser |
| `text_encoder_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v2` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_parameterization` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_pred_like_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_api_key` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_run_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `weighted_captions` | port | n/a (already ported) | GUI-emits ∩ parser |
| `weighting_scheme` | port | n/a (already ported) | GUI-emits ∩ parser |
| `xformers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `alpha_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `apply_lg_attn_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `apply_t5_attn_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `block_swap_h2d_only` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `blockwise_fused_optimizers` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `cache_info` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_extention` | gap-candidate | exclude | deprecated misspelled alias of caption_extension (kept in parser for back-compat only) |
| `caption_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_suffix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_tag_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `clip_g_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `clip_l_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `conditioning_data_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `config_file` | gap-candidate | exclude | meta: identifies the TOML file itself, not a trainer setting |
| `console_log_file` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_level` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_simple` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `dataset_class` | gap-candidate | exclude | developer-only Python dotted-import-path hook for a custom Dataset class, not GUI-appropriate |
| `dataset_repeats` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `ddp_gradient_as_bucket_view` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_static_graph` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_timeout` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `debug_dataset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `deepspeed` | gap-candidate | exclude | distributed-internals: DeepSpeed enable toggle |
| `enable_multiline_caption` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_scaled_pos_embed` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_wildcard` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `face_crop_aug_range` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `fp16_master_weights_and_gradients` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `highvram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `in_json` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `keep_tokens_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `learning_rate_te1` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `learning_rate_te2` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `learning_rate_te3` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `log_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lowram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_decay_steps` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_min_lr_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_timescale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_is_negative_embedding` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_merged_from` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_preprocessor` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_thumbnail` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_trigger_phrase` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_usage_hint` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `multiline_caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `num_last_block_to_freeze` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `offload_optimizer_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_optimizer_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `offload_param_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_param_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `output_config` | gap-candidate | exclude | meta: dumps current args back to TOML, a debug/introspection feature not a training param |
| `pos_emb_random_crop_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `resize_interpolation` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `sample_at_first` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `save_n_epoch_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `secondary_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `show_timesteps_offset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_image_resolution` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_latents_validity_check` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `t5_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `t5xxl_max_token_length` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `timestep_cutoff` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `timestep_uniform_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_min` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_step` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `tokenizer_cache_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `torch_compile` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `train_inpainting` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `train_t5xxl` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `train_text_encoder` | gap-candidate | expose | SD3 parity gap: SDXL DreamBooth already exposes an equivalent text-encoder-training toggle (derived from learning_rate_te1/te2); SD3 has the same knob natively in its parser but the GUI never surfaces it |
| `training_shift` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `use_8bit_adam` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=AdamW8bit |
| `use_lion_optimizer` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=Lion |
| `use_pinned_memory_for_block_swap` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `use_t5xxl_cache_only` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `zero3_init_flag` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 init flag |
| `zero3_save_16bit_model` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 save-format flag |
| `zero_stage` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector |
| `zero_terminal_snr` | gap-candidate | expose | real training-quality flag (v-pred zero-terminal-SNR fix), distinct from the deepspeed 'zero_stage' family despite the name; cheap, high-value, already implicitly relevant to v_parameterization users |

## FLUX.1 -- `flux_train.py`

GUI-emits: 136 (of 154 matrix rows, arch-applicable subset) | Parser: 206 args | Port: 131 | Defect: 5 | Gap-candidates: 75

| arg name | category | disposition | note |
|---|---|---|---|
| `epoch` | defect | n/a (dead/unaccepted key) | GUI emits `epoch` as a TOML key (dreambooth_gui.py:958, matrix row 20) but no current sd-scripts DreamBooth/Finetune parser declares an `epoch` arg -- only `max_train_epochs`. Not cited in the matrix as a known-dead field like split_mode/train_blocks, but is a genuine GUI-emits-not-in-parser defect (tolerated only because --config_file ignores unknown keys). |
| `no_token_padding` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~101, DreamBooth-specific no-padding tokenization mode) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight/stop_text_encoder_training. |
| `noise_offset_type` | defect | n/a (dead/unaccepted key) | GUI emits `noise_offset_type` universally (matrix row ~104) but no current sd-scripts trainer parser (train_db.py/sdxl_train.py/sd3_train.py/flux_train.py) declares this arg; only appears in stale sd-scripts test TOML fixtures. Likely a leftover from an old sd-scripts version. |
| `prior_loss_weight` | defect | n/a (dead/unaccepted key) | GUI emits `prior_loss_weight` universally (matrix row ~111, DreamBooth regularization-image loss weight) but sdxl_train.py/sd3_train.py/flux_train.py (reused from Finetune) do not declare this arg -- it's a train_db.py-only DreamBooth concept. SDXL/SD3/FLUX.1-only defect: the current GUI's DreamBooth tab silently emits a key the underlying Finetune-derived script cannot consume for these three architectures. |
| `stop_text_encoder_training` | defect | n/a (dead/unaccepted key) | GUI emits universally (matrix row ~137) but sdxl_train.py/sd3_train.py/flux_train.py do not declare this arg (train_db.py-only DreamBooth concept). SDXL/SD3/FLUX.1-only defect, same root cause as prior_loss_weight. |
| `split_mode` | defect (dead widget) | n/a | GUI widget exists (`flux1_training.split_mode`) but value hardcoded to `None` before dict build (dreambooth_gui.py:1117-1119); never reaches TOML. Confirmed matrix-documented dead key -- flux_train.py's own parser doesn't declare split_mode/train_blocks either (LoRA-only, flux_train_network.py concepts), so this is doubly dead: neither the GUI wiring nor the target script's parser support it. |
| `train_blocks` | defect (dead widget) | n/a | Same as split_mode -- GUI widget present, value hardcoded `None`, never emitted; not in flux_train.py's parser either (flux_train_network.py-only concept). |
| `adaptive_noise_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `apply_t5_attn_mask` | port | n/a (already ported) | GUI-emits ∩ parser |
| `async_upload` | port | n/a (already ported) | GUI-emits ∩ parser |
| `blocks_to_swap` | port | n/a (already ported) | GUI-emits ∩ parser |
| `blockwise_fused_optimizers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_no_upscale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `bucket_reso_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_latents_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_text_encoder_outputs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cache_text_encoder_outputs_to_disk` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_dropout_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `caption_extension` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_l` | port | n/a (already ported) | GUI-emits ∩ parser |
| `clip_skip` | port | n/a (already ported) | GUI-emits ∩ parser |
| `color_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `cpu_offload_checkpointing` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dataset_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `debiased_estimation_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `disable_mmap_load_safetensors` | port | n/a (already ported) | GUI-emits ∩ parser |
| `discrete_flow_shift` | port | n/a (already ported) | GUI-emits ∩ parser |
| `double_blocks_to_swap` | port | n/a (already ported) | GUI-emits ∩ parser |
| `dynamo_backend` | port | n/a (already ported) | GUI-emits ∩ parser |
| `enable_bucket` | port | n/a (already ported) | GUI-emits ∩ parser |
| `flip_aug` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fp8_base` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_bf16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `full_fp16` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_backward_pass` | port | n/a (already ported) | GUI-emits ∩ parser |
| `fused_optimizer_groups` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_accumulation_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `gradient_checkpointing` | port | n/a (already ported) | GUI-emits ∩ parser |
| `guidance_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_c` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_scale` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huber_schedule` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_path_in_repo` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_id` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_repo_visibility` | port | n/a (already ported) | GUI-emits ∩ parser |
| `huggingface_token` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `ip_noise_gamma_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `keep_tokens` | port | n/a (already ported) | GUI-emits ∩ parser |
| `learning_rate` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_config` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_tracker_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `log_with` | port | n/a (already ported) | GUI-emits ∩ parser |
| `logging_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `loss_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_num_cycles` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_power` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_scheduler_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `lr_warmup_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `masked_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_data_loader_n_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_grad_norm` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_token_length` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `max_train_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mem_eff_attn` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mem_eff_save` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_author` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_description` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_license` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_tags` | port | n/a (already ported) | GUI-emits ∩ parser |
| `metadata_title` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_bucket_reso` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_snr_gamma` | port | n/a (already ported) | GUI-emits ∩ parser |
| `min_timestep` | port | n/a (already ported) | GUI-emits ∩ parser |
| `mixed_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `model_prediction_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_discount` | port | n/a (already ported) | GUI-emits ∩ parser |
| `multires_noise_iterations` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset` | port | n/a (already ported) | GUI-emits ∩ parser |
| `noise_offset_random_strength` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_args` | port | n/a (already ported) | GUI-emits ∩ parser |
| `optimizer_type` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `output_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `persistent_data_loader_workers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `pretrained_model_name_or_path` | port | n/a (already ported) | GUI-emits ∩ parser |
| `random_crop` | port | n/a (already ported) | GUI-emits ∩ parser |
| `reg_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume` | port | n/a (already ported) | GUI-emits ∩ parser |
| `resume_from_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_prompts` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sample_sampler` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_every_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_epochs_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_last_n_steps_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_model_as` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_precision` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_on_train_end` | port | n/a (already ported) | GUI-emits ∩ parser |
| `save_state_to_huggingface` | port | n/a (already ported) | GUI-emits ∩ parser |
| `scale_v_pred_loss_like_noise_pred` | port | n/a (already ported) | GUI-emits ∩ parser |
| `sdpa` | port | n/a (already ported) | GUI-emits ∩ parser |
| `seed` | port | n/a (already ported) | GUI-emits ∩ parser |
| `show_timesteps` | port | n/a (already ported) | GUI-emits ∩ parser |
| `show_timesteps_resolution` | port | n/a (already ported) | GUI-emits ∩ parser |
| `shuffle_caption` | port | n/a (already ported) | GUI-emits ∩ parser |
| `single_blocks_to_swap` | port | n/a (already ported) | GUI-emits ∩ parser |
| `skip_cache_check` | port | n/a (already ported) | GUI-emits ∩ parser |
| `t5xxl` | port | n/a (already ported) | GUI-emits ∩ parser |
| `t5xxl_max_token_length` | port | n/a (already ported) | GUI-emits ∩ parser |
| `timestep_sampling` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `train_data_dir` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v2` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_parameterization` | port | n/a (already ported) | GUI-emits ∩ parser |
| `v_pred_like_loss` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae` | port | n/a (already ported) | GUI-emits ∩ parser |
| `vae_batch_size` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_api_key` | port | n/a (already ported) | GUI-emits ∩ parser |
| `wandb_run_name` | port | n/a (already ported) | GUI-emits ∩ parser |
| `weighted_captions` | port | n/a (already ported) | GUI-emits ∩ parser |
| `xformers` | port | n/a (already ported) | GUI-emits ∩ parser |
| `alpha_mask` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `block_swap_h2d_only` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `block_swap_ring_size` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `cache_info` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_extention` | gap-candidate | exclude | deprecated misspelled alias of caption_extension (kept in parser for back-compat only) |
| `caption_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_suffix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `caption_tag_dropout_rate` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `conditioning_data_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `config_file` | gap-candidate | exclude | meta: identifies the TOML file itself, not a trainer setting |
| `console_log_file` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_level` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `console_log_simple` | gap-candidate | exclude | meta: CLI logging/console infra, not a training param |
| `controlnet_model_name_or_path` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `dataset_class` | gap-candidate | exclude | developer-only Python dotted-import-path hook for a custom Dataset class, not GUI-appropriate |
| `dataset_repeats` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `ddp_gradient_as_bucket_view` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_static_graph` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `ddp_timeout` | gap-candidate | exclude | distributed-internals: DDP internal tuning flag |
| `debug_dataset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `deepspeed` | gap-candidate | exclude | distributed-internals: DeepSpeed enable toggle |
| `enable_multiline_caption` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `enable_wildcard` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `face_crop_aug_range` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `fp16_master_weights_and_gradients` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `highvram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `in_json` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `keep_tokens_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `log_prefix` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `logit_mean` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `logit_std` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lowram` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_decay_steps` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_min_lr_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `lr_scheduler_timescale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_is_negative_embedding` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_merged_from` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_preprocessor` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_thumbnail` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_trigger_phrase` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `metadata_usage_hint` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `mode_scale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `model_type` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `multiline_caption_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `offload_optimizer_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_optimizer_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `offload_param_device` | gap-candidate | exclude | distributed-internals: DeepSpeed offload target device |
| `offload_param_nvme_path` | gap-candidate | exclude | distributed-internals: DeepSpeed NVMe offload path |
| `output_config` | gap-candidate | exclude | meta: dumps current args back to TOML, a debug/introspection feature not a training param |
| `resize_interpolation` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `sample_at_first` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `save_n_epoch_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `secondary_separator` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `show_timesteps_offset` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `sigmoid_scale` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_image_resolution` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `skip_latents_validity_check` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `text_encoder_batch_size` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `timestep_cutoff` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `timestep_uniform_ratio` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_min` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `token_warmup_step` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `tokenizer_cache_dir` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `torch_compile` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `train_inpainting` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `use_8bit_adam` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=AdamW8bit |
| `use_lion_optimizer` | gap-candidate | exclude | deprecated alias superseded by optimizer_type=Lion |
| `use_pinned_memory_for_block_swap` | gap-candidate | exclude | H2D-only block swap needs frozen base weights: the full fine-tune script rejects it (LoRA-only). |
| `use_safetensors` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `weighting_scheme` | gap-candidate | expose-advanced | default disposition (not meta/deprecated/distributed-internals; no promotion reason) |
| `zero3_init_flag` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 init flag |
| `zero3_save_16bit_model` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO-3 save-format flag |
| `zero_stage` | gap-candidate | exclude | distributed-internals: DeepSpeed ZeRO stage selector |
| `zero_terminal_snr` | gap-candidate | expose | real training-quality flag (v-pred zero-terminal-SNR fix), distinct from the deepspeed 'zero_stage' family despite the name; cheap, high-value, already implicitly relevant to v_parameterization users |

## Summary

- Total gap-candidate rows across all 4 architecture tables: **279** (raw sum; the same conceptual arg like `zero_terminal_snr` or `dataset_class` recurs once per architecture table since each table is independently exhaustive over its own parser).
- Disposition breakdown across all 4 tables: expose = 6, expose-advanced = 187, exclude = 86, defer = 0.
- `split_mode`/`train_blocks` confirmed as matrix-documented dead keys (flux table only, since they're FLUX.1-specific GUI widgets that are hardcoded to `None`/never emitted -- see `arch-matrix-dreambooth.md` line 166-167, 200).
- Additional defects found beyond split_mode/train_blocks, not previously called out in the matrix as dead but confirmed here as GUI-emits-not-in-parser: `epoch` (all 4 archs), `noise_offset_type` (all 4 archs), `disable_mmap_load_safetensors` + `fused_optimizer_groups` (SD1.x/2.x only), `prior_loss_weight` + `stop_text_encoder_training` + `no_token_padding` (SDXL/SD3/FLUX.1 only -- root cause: those three architectures reuse Finetune's entry script, which lacks DreamBooth-specific regularization-loss/text-encoder-stop/no-token-padding concepts).