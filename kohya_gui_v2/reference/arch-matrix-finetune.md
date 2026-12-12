# Arch Matrix — Finetune tab (`kohya_gui/finetune_gui.py`)

Extracted by reading `finetune_gui.py` in full (2204 lines, current HEAD `ee9fc17` on
`feat/gradio-6.17.3-info-tooltip`). Source of truth for the `finetune` training-type
entries in the v2 registry and for the JSON→TOML import mapping. Line numbers refer to
`D:\kohya_ss\kohya_gui\finetune_gui.py` at the commit above.

## 1. Architecture selector → sd-scripts entry script

Selection is a `sdxl_checkbox` / `flux1_checkbox` / `sd3_checkbox` / `anima_checkbox` /
`lumina_checkbox` set of mutually-exclusive checkboxes on `SourceModel` (each clears the
others in `class_source_model.py`, but `train_model` re-checks priority order at
dispatch time, `finetune_gui.py:1067-1078`). There is no separate "base SD1.5" checkbox —
it is the fallback when none of the five are set.

| Architecture selector (priority order in `train_model`) | sd-scripts entry script | Notes |
|---|---|---|
| `sdxl_checkbox = True` | `sd-scripts/sdxl_train.py` | Checked first; wins even if others also true |
| `sd3_checkbox = True` (and not sdxl) | `sd-scripts/sd3_train.py` | |
| `flux1_checkbox = True` (and not sdxl/sd3) | `sd-scripts/flux_train.py` | |
| `anima_checkbox = True` (and not sdxl/sd3/flux1) | `sd-scripts/anima_train.py` | |
| `lumina_checkbox = True` (and not sdxl/sd3/flux1/anima) | `sd-scripts/lumina_train.py` | |
| none of the above (`v2`/`v_parameterization` only, i.e. plain SD1.x/SD2.x) | `sd-scripts/fine_tune.py` | Base/default full-finetune script |

All six scripts exist under `D:\kohya_ss\sd-scripts\` (verified). Dispatch code:
`finetune_gui.py:1067-1078`.

Launch prefix is always `accelerate launch` (`AccelerateLaunch.run_cmd(...)`,
`finetune_gui.py:1049-1065`), then the script above, then `--config_file <toml>`
(`finetune_gui.py:1467-1468`), then any `additional_parameters` appended via
`run_cmd_advanced_training` (`finetune_gui.py:1471-1476`).

Note: `train_inpainting` is force-disabled (set to `False`) whenever
`sd3_checkbox or flux1_checkbox or anima_checkbox or lumina_checkbox` is true
(`finetune_gui.py:1101-1103`), because `--train_inpainting` is only implemented in
`fine_tune.py`/`sdxl_train.py`. When `train_inpainting` is active, `cache_latents` and
`cache_latents_to_disk` are also forced `False` (masks are generated per-step so latent
caching cannot be used, `finetune_gui.py:1104-1108`).

## 2. `config_toml_data` keys (main training call)

172 keys are written into the `config_toml_data` dict literal
(`finetune_gui.py:1131-1442`); one more (`max_data_loader_n_workers`) is added back in
after the empty/`None`/`False` filter (`finetune_gui.py:1444-1452`), for **173 total TOML
keys** that can appear in the run config. `additional_parameters` is NOT a TOML key — it
is appended as a raw string to the accelerate command line via
`run_cmd_advanced_training`, not written into the TOML (`finetune_gui.py:1471-1476`).

Filtering rule applied to the whole dict before dump (`finetune_gui.py:1444-1450`): drop
a key if `value in ("", None) or value is False`. Note the explicit comment that this
uses identity (`is False`), not `==`, specifically so numeric `0`/`0.0` values (e.g.
`sigmoid_scale=0.0`) survive — this is the "falsy-keep" pitfall the wargame plan already
flags for `keep_if_falsy`.

Architecture abbreviations used below: `sdxl`, `sd3`, `flux1`, `anima`, `lumina`,
`base` (fine_tune.py / no arch checkbox set). "universal" = written regardless of
architecture (though downstream `fine_tune.py`/`sdxl_train.py`/etc. may themselves
ignore keys they don't declare — that is a sd-scripts-side question, not a GUI gating
question).

| TOML key | GUI variable (if different) | Gated on | Notes |
|---|---|---|---|
| `adaptive_noise_scale` | `advanced_training.adaptive_noise_scale` | universal | `None` if `== 0` |
| `async_upload` | `huggingface.async_upload` | universal | |
| `block_lr` | `block_lr` (local textbox, label "Block LR (SDXL)") | universal | Labeled SDXL-only in the UI but NOT gated by `sdxl_checkbox` in the dict build |
| `bucket_no_upscale` | `advanced_training.bucket_no_upscale` | universal | |
| `bucket_reso_steps` | `advanced_training.bucket_reso_steps` | universal | |
| `cache_latents` | `basic_training.cache_latents` | universal | Forced `False` if `train_inpainting` resolves true |
| `cache_latents_to_disk` | `basic_training.cache_latents_to_disk` | universal | Same forced-`False` rule |
| `cache_text_encoder_outputs` | derived | sdxl/sd3/flux1/anima/lumina | See Derived section — OR of 5 per-arch cache checkboxes |
| `cache_text_encoder_outputs_to_disk` | derived | sd3/flux1/anima/lumina (NOT sdxl) | SDXL has no "to-disk" cache checkbox wired into this OR |
| `caption_dropout_every_n_epochs` | `advanced_training.caption_dropout_every_n_epochs` | universal | `int()` |
| `caption_dropout_rate` | `advanced_training.caption_dropout_rate` | universal | |
| `caption_extension` | `basic_training.caption_extension` | universal | |
| `clip_l` | derived: `flux1_clip_l` if flux1 else `clip_l` if sd3 else `None` | flux1/sd3 | Two distinct widgets (`flux1_training.clip_l`, `sd3_training.clip_l`) collapse to one TOML key |
| `clip_skip` | `advanced_training.clip_skip` | universal, suppressed for anima/lumina | `None` if `== 0` or anima/lumina checked |
| `color_aug` | `advanced_training.color_aug` | universal | |
| `dataset_config` | `source_model.dataset_config` | universal | When set, skips the whole caption/bucket pre-pipeline (see §3) |
| `dataset_repeats` | `dataset_repeats` (local textbox) | universal | `int()` |
| `debiased_estimation_loss` | `advanced_training.debiased_estimation_loss` | universal | |
| `disable_mmap_load_safetensors` | `sdxl_params.disable_mmap_load_safetensors` | universal | Lives on the `SDXLParameters` component class but not gated by `sdxl_checkbox` |
| `dynamo_backend` | `accelerate_launch.dynamo_backend` | universal | accelerate-launch option, not a trainer arg |
| `enable_bucket` | none — hardcoded `True` | universal | Not backed by any widget |
| `flip_aug` | `advanced_training.flip_aug` | universal | |
| `fp8_base` | `advanced_training.fp8_base` | universal | |
| `full_bf16` | `advanced_training.full_bf16` | universal | |
| `full_fp16` | `advanced_training.full_fp16` | universal | |
| `fused_backward_pass` | derived: `sd3_fused_backward_pass` if sd3 else `flux_fused_backward_pass` if flux1 else `fused_backward_pass` (sdxl_params) | universal (3-way arch dispatch) | 3 separate widgets collapse to one key |
| `fused_optimizer_groups` | `sdxl_params.fused_optimizer_groups` | universal | Not gated by `sdxl_checkbox`; `int()` if `> 0` else `None` |
| `gradient_accumulation_steps` | `gradient_accumulation_steps` (local slider) | universal | `int()` |
| `gradient_checkpointing` | `advanced_training.gradient_checkpointing` | universal | |
| `huber_c` | `advanced_training.huber_c` | universal | |
| `huber_scale` | `advanced_training.huber_scale` | universal | |
| `huber_schedule` | `advanced_training.huber_schedule` | universal | |
| `huggingface_repo_id` | `huggingface.huggingface_repo_id` | universal | |
| `huggingface_token` | `huggingface.huggingface_token` | universal | |
| `huggingface_repo_type` | `huggingface.huggingface_repo_type` | universal | |
| `huggingface_repo_visibility` | `huggingface.huggingface_repo_visibility` | universal | |
| `huggingface_path_in_repo` | `huggingface.huggingface_path_in_repo` | universal | |
| `in_json` | derived | universal | See Derived section — composite of `train_dir` + filename widget, switched by `use_latent_files` |
| `ip_noise_gamma` | `advanced_training.ip_noise_gamma` | universal | `None` if `== 0` |
| `ip_noise_gamma_random_strength` | `advanced_training.ip_noise_gamma_random_strength` | universal | |
| `keep_tokens` | `advanced_training.keep_tokens` | universal | `int()` |
| `learning_rate` | `basic_training.learning_rate` | universal | Comment: "both for sd1.5 and sdxl" |
| `learning_rate_te` | `basic_training.learning_rate_te` | gated: NOT sdxl | sd1.5/base/other-arch text-encoder LR |
| `learning_rate_te1` | `basic_training.learning_rate_te1` | gated: sdxl only | |
| `learning_rate_te2` | `basic_training.learning_rate_te2` | gated: sdxl only | |
| `logging_dir` | `folders.logging_dir` | universal | |
| `log_config` | `advanced_training.log_config` | universal | |
| `log_tracker_name` | `advanced_training.log_tracker_name` | universal | |
| `log_tracker_config` | `advanced_training.log_tracker_config` | universal | |
| `loss_type` | `advanced_training.loss_type` | universal | |
| `lr_scheduler` | `basic_training.lr_scheduler` | universal | |
| `lr_scheduler_args` | `basic_training.lr_scheduler_args` | universal | Derived: `str(...).replace('"','').split()` → list |
| `lr_scheduler_type` | `basic_training.lr_scheduler_type` | universal | `None` if `""` |
| `lr_warmup_steps` | derived from `lr_warmup` + `lr_warmup_steps` widgets | universal | See Derived section |
| `masked_loss` | `advanced_training.masked_loss` | universal | |
| `max_bucket_reso` | `max_bucket_reso` (local textbox) | universal | `int()` |
| `max_timestep` | `advanced_training.max_timestep` | universal | `None` if `== 0` |
| `max_token_length` | `advanced_training.max_token_length` | universal, suppressed for anima/lumina | `int()`; `None` if anima/lumina checked |
| `max_train_epochs` | `basic_training.max_train_epochs` | universal | `None` if `int() == 0` |
| `max_train_steps` | `basic_training.max_train_steps`, recomputed | universal | See Derived section — auto-computed when `0` and no `dataset_config` |
| `mem_eff_attn` | `advanced_training.mem_eff_attn` | universal | |
| `metadata_author` | `metadata.metadata_author` | universal | |
| `metadata_description` | `metadata.metadata_description` | universal | |
| `metadata_license` | `metadata.metadata_license` | universal | |
| `metadata_tags` | `metadata.metadata_tags` | universal | |
| `metadata_title` | `metadata.metadata_title` | universal | |
| `min_bucket_reso` | `min_bucket_reso` (local textbox) | universal | `int()` |
| `min_snr_gamma` | `advanced_training.min_snr_gamma` | universal | `None` if `== 0` |
| `min_timestep` | `advanced_training.min_timestep` | universal | `None` if `== 0` |
| `mixed_precision` | `accelerate_launch.mixed_precision` | universal | |
| `multires_noise_discount` | `advanced_training.multires_noise_discount` | universal | |
| `multires_noise_iterations` | `advanced_training.multires_noise_iterations` | universal | `None` if `== 0` |
| `no_half_vae` | derived: `sdxl_checkbox and sdxl_no_half_vae` | sdxl | See Derived section |
| `noise_offset` | `advanced_training.noise_offset` | universal | `None` if `== 0` |
| `noise_offset_random_strength` | `advanced_training.noise_offset_random_strength` | universal | |
| `noise_offset_type` | `advanced_training.noise_offset_type` | universal | |
| `optimizer_type` | `basic_training.optimizer` | universal | **Renamed**: GUI var is `optimizer` |
| `optimizer_args` | `basic_training.optimizer_args` | universal | Derived list, same transform as `lr_scheduler_args` |
| `output_dir` | `folders.output_dir` | universal | |
| `output_name` | `source_model.output_name` | universal | |
| `persistent_data_loader_workers` | `advanced_training.persistent_data_loader_workers` | universal | `int()` |
| `pretrained_model_name_or_path` | `source_model.pretrained_model_name_or_path` | universal | |
| `random_crop` | `advanced_training.random_crop` | universal | |
| `resolution` | `max_resolution` (local textbox, label "Resolution (width,height)") | universal | **Renamed** |
| `resume` | `advanced_training.resume` | universal | |
| `resume_from_huggingface` | `huggingface.resume_from_huggingface` | universal | |
| `sample_every_n_epochs` | `sample.sample_every_n_epochs` | universal | `None` if `== 0` |
| `sample_every_n_steps` | `sample.sample_every_n_steps` | universal | `None` if `== 0` |
| `sample_prompts` | derived: `create_prompt_file(sample.sample_prompts, output_dir)` | universal | Writes a prompt file to disk and stores its path, not the raw textbox content |
| `sample_sampler` | `sample.sample_sampler` | universal | |
| `save_every_n_epochs` | `basic_training.save_every_n_epochs` | universal | `None` if `== 0` |
| `save_every_n_steps` | `advanced_training.save_every_n_steps` | universal | `None` if `== 0` |
| `save_last_n_steps` | `advanced_training.save_last_n_steps` | universal | `None` if `== 0` |
| `save_last_n_steps_state` | `advanced_training.save_last_n_steps_state` | universal | `None` if `== 0` |
| `save_last_n_epochs` | `advanced_training.save_last_n_epochs` | universal | `None` if `== 0` |
| `save_last_n_epochs_state` | `advanced_training.save_last_n_epochs_state` | universal | `None` if `== 0` |
| `save_model_as` | `source_model.save_model_as` | universal | |
| `save_precision` | `source_model.save_precision` | universal | |
| `save_state` | `advanced_training.save_state` | universal | |
| `save_state_on_train_end` | `advanced_training.save_state_on_train_end` | universal | |
| `save_state_to_huggingface` | `huggingface.save_state_to_huggingface` | universal | |
| `scale_v_pred_loss_like_noise_pred` | `advanced_training.scale_v_pred_loss_like_noise_pred` | universal | |
| `sdpa` | derived from `xformers` dropdown | universal | See Derived section |
| `seed` | `basic_training.seed` | universal | `int()`; `None` if `== 0` |
| `shuffle_caption` | `advanced_training.shuffle_caption` | universal | |
| `skip_cache_check` | `advanced_training.skip_cache_check` | universal | |
| `t5xxl` | derived: `t5xxl` (sd3_training) if sd3 else `flux1_t5xxl` if flux1 else `None` | sd3/flux1 | Two widgets collapse to one key |
| `train_batch_size` | `basic_training.train_batch_size` | universal | |
| `train_data_dir` | `image_folder` (= `source_model.train_data_dir`) | universal | **Renamed** |
| `train_inpainting` | `train_inpainting` (local checkbox) | universal, forced `False` for sd3/flux1/anima/lumina | See §1 note |
| `train_text_encoder` | `train_text_encoder` (local checkbox) | universal | |
| `log_with` | `advanced_training.log_with` | universal | |
| `v2` | `source_model.v2` | universal | |
| `v_parameterization` | `source_model.v_parameterization` | universal | |
| `v_pred_like_loss` | `advanced_training.v_pred_like_loss` | universal | `None` if `== 0` |
| `vae` | `anima_training.vae` (widget name `anima_vae`) | anima only | `None` unless `anima_checkbox` |
| `vae_batch_size` | `advanced_training.vae_batch_size` | universal | `None` if `== 0` |
| `wandb_api_key` | `advanced_training.wandb_api_key` | universal | |
| `wandb_run_name` | `advanced_training.wandb_run_name` | universal | Falls back to `output_name` if `""` |
| `weighted_captions` | `weighted_captions` (local checkbox) | universal | |
| `xformers` | derived: `True` if `xformers == "xformers"` else `None` | universal | See Derived section |
| `clip_g` | `sd3_training.clip_g` | sd3 only | |
| `logit_mean` | `sd3_training.logit_mean` | sd3 only | |
| `logit_std` | `sd3_training.logit_std` | sd3 only | |
| `mode_scale` | `sd3_training.mode_scale` | sd3 only | |
| `save_clip` | `sd3_training.save_clip` | sd3 only | |
| `save_t5xxl` | `sd3_training.save_t5xxl` | sd3 only | |
| `t5xxl_device` | `sd3_training.t5xxl_device` | sd3 only | |
| `t5xxl_dtype` | `sd3_training.t5xxl_dtype` | sd3 only | |
| `text_encoder_batch_size` | `sd3_training.sd3_text_encoder_batch_size` | sd3 only | **Renamed** (drops `sd3_` prefix) |
| `weighting_scheme` | `sd3_training.weighting_scheme` | sd3 only | |
| `ae` | derived: `lumina_ae` if lumina else `ae` (flux1_training) if flux1 else `None` | flux1/lumina | Two widgets (`flux1_training.ae`, `lumina_training.ae`) collapse to one key |
| `discrete_flow_shift` | derived: `lumina_discrete_flow_shift` if lumina else `anima_discrete_flow_shift` if anima else `discrete_flow_shift` (flux1_training) if flux1 else `None` | flux1/anima/lumina | Three widgets collapse to one key; `float()` cast for lumina/anima branches |
| `model_prediction_type` | derived: `lumina_model_prediction_type` if lumina else `model_prediction_type` (flux1_training) if flux1 else `None` | flux1/lumina | |
| `timestep_sampling` | derived: `lumina_timestep_sampling` if lumina else `anima_timestep_sampling` if anima else `timestep_sampling` (flux1_training) if flux1 else `None` | flux1/anima/lumina | |
| `split_mode` | none — hardcoded `None` always | n/a | Comment: LoRA-only (`flux_train_network.py`); this tab only targets `flux_train.py`, which doesn't accept it. Dead key for this tab — always dropped by the falsy filter |
| `train_blocks` | none — hardcoded `None` always | n/a | Same as `split_mode` — LoRA-only, always dropped |
| `t5xxl_max_token_length` | `flux1_training.t5xxl_max_token_length` | flux1 only | |
| `guidance_scale` | `flux1_training.guidance_scale` | flux1 only | |
| `blockwise_fused_optimizers` | `flux1_training.blockwise_fused_optimizers` | flux1 only | |
| `cpu_offload_checkpointing` | `flux1_training.cpu_offload_checkpointing` | flux1 only | |
| `blocks_to_swap` | `advanced_training.blocks_to_swap` | flux1/anima/lumina | Shared widget lives on `AdvancedTraining`, not per-arch component |
| `single_blocks_to_swap` | `flux1_training.single_blocks_to_swap` | flux1 only | |
| `double_blocks_to_swap` | `flux1_training.double_blocks_to_swap` | flux1 only | |
| `show_timesteps` | `advanced_training.show_timesteps` | flux1/sd3/anima/lumina, AND only if `show_timesteps` itself truthy | Self-referential gate — see Derived section |
| `show_timesteps_resolution` | `advanced_training.show_timesteps_resolution` | flux1/sd3/anima/lumina, AND only if `show_timesteps` truthy | Same self-referential gate as above |
| `mem_eff_save` | `flux1_training.mem_eff_save` | flux1 only | |
| `apply_t5_attn_mask` | `flux1_training.apply_t5_attn_mask` | flux1 only | |
| `sigmoid_scale` | derived: `lumina_sigmoid_scale` if lumina else `anima_sigmoid_scale` if anima else `None` | anima/lumina | Shared DiT-family param; `float()` cast |
| `attn_mode` | `anima_training.attn_mode` | anima only, AND only if `!= "torch"` | |
| `split_attn` | `anima_training.split_attn` | anima only | |
| `vae_chunk_size` | `anima_training.vae_chunk_size` | anima only, AND truthy | `int()` |
| `qwen3` | `anima_training.qwen3` | anima only | |
| `llm_adapter_path` | `anima_training.llm_adapter_path` | anima only, AND truthy | |
| `t5_tokenizer_path` | `anima_training.t5_tokenizer_path` | anima only, AND truthy | |
| `qwen3_max_token_length` | `anima_training.qwen3_max_token_length` | anima only | `int()` |
| `t5_max_token_length` | `anima_training.t5_max_token_length` | anima only | `int()` |
| `vae_disable_cache` | `anima_training.vae_disable_cache` | anima only | |
| `unsloth_offload_checkpointing` | `anima_training.unsloth_offload_checkpointing` | anima only | |
| `qwen_image_vae_2d` | `anima_training.qwen_image_vae_2d` | anima only | |
| `compile` | `anima_training.compile` | anima only | Mutually exclusive with `torch_compile` (GUI-enforced + re-validated at train time, `finetune_gui.py:858-862`) |
| `torch_compile` | `anima_training.torch_compile` | anima only | See above |
| `compile_backend` | `anima_training.compile_backend` | anima only, AND `compile` truthy | |
| `compile_mode` | `anima_training.compile_mode` | anima only, AND `compile` truthy | |
| `compile_dynamic` | `anima_training.compile_dynamic` | anima only, AND `compile` truthy, AND `!= "auto"` | |
| `compile_fullgraph` | `anima_training.compile_fullgraph` | anima only, AND `compile` truthy | |
| `compile_cache_size_limit` | `anima_training.compile_cache_size_limit` | anima only, AND `compile` truthy, AND truthy value | `int()` |
| `gemma2` | `lumina_training.gemma2` | lumina only | |
| `gemma2_max_token_length` | `lumina_training.gemma2_max_token_length` | lumina only, AND truthy | `int()` |
| `system_prompt` | `lumina_training.system_prompt` | lumina only, AND truthy | |
| `use_flash_attn` | `lumina_training.use_flash_attn` | lumina only | |
| `use_sage_attn` | `lumina_training.use_sage_attn` | lumina only | |
| `max_data_loader_n_workers` | `advanced_training.max_data_loader_n_workers` | universal | **Added outside the dict literal**, after the falsy-filter pass (`finetune_gui.py:1444-1452`) — always kept even if `0`, never dropped by the filter since it's inserted post-filter |

Total: **172 keys in the dict literal + 1 post-filter key (`max_data_loader_n_workers`) = 173 TOML keys**.

### Not a TOML key (command-line only)
- `additional_parameters` (`advanced_training.additional_parameters`) — appended as a raw
  string onto the `accelerate launch ...` command line via
  `run_cmd_advanced_training(run_cmd=run_cmd, additional_parameters=...)`
  (`finetune_gui.py:1471-1476`), never written into `config_toml_data`/the TOML file.

## 3. Pre-training pipeline (caption + latent-bucket prep)

These run BEFORE the main `train_model` accelerate-launch call, only when
`dataset_config` (a user-supplied dataset-config TOML) is empty. If `dataset_config` is
set, this entire stage is skipped (`finetune_gui.py:905-913`) and `in_json` bookkeeping
still resolves but is unused by the trainer since `dataset_config` takes precedence.

### 3a. `merge_captions_to_metadata.py` — caption metadata
Gated by `generate_caption_database` checkbox (GUI label "Generate caption metadata",
train_model param name differs from save/open's `create_caption` — see §4).
Invocation (`finetune_gui.py:916-946`):

```
python sd-scripts/finetune/merge_captions_to_metadata.py
    --caption_extension <caption_extension|default ".caption">
    <image_folder>
    <train_dir>/<caption_metadata_filename>
    [--full_path]              # if full_path checkbox set
```
Run via `subprocess.run(run_cmd, env=setup_environment())` unless `print_only`.

### 3b. `prepare_buckets_latents.py` — bucketing + latent caching
Gated by `generate_image_buckets` checkbox (GUI label "Generate image buckets metadata",
train_model param differs from save/open's `create_buckets`).
Invocation (`finetune_gui.py:949-988`):

```
python sd-scripts/finetune/prepare_buckets_latents.py
    <image_folder>
    <train_dir>/<caption_metadata_filename>
    <train_dir>/<latent_metadata_filename>
    <pretrained_model_name_or_path>
    --batch_size <batch_size>
    --max_resolution <max_resolution>
    --min_bucket_reso <min_bucket_reso>
    --max_bucket_reso <max_bucket_reso>
    --mixed_precision <mixed_precision>
    [--full_path]                       # if full_path checkbox set
    [--mixed_precision=no]              # OVERRIDES the flag above when
                                         # sdxl_checkbox AND sdxl_no_half_vae are both
                                         # true (appended a second time, so the second
                                         # occurrence wins on the CLI)
```
Run via `subprocess.run(run_cmd, env=setup_environment())` unless `print_only`.

### 3c. Step-count derivation (no subprocess, pure GUI-side math)
Runs after 3a/3b, still only when `dataset_config` is empty
(`finetune_gui.py:990-1026`):
1. `image_num` = count of files in `image_folder` ending in `.jpg/.jpeg/.png/.webp`.
2. `repeats = image_num * dataset_repeats`.
3. If `max_train_steps == 0`: `max_train_steps = ceil(repeats / train_batch_size / gradient_accumulation_steps * epoch)`.
4. If `flip_aug` and `max_train_steps` truthy: `max_train_steps = ceil(max_train_steps / 2)` (flip augmentation doubles the source images).
5. If still `0`, logs that sd-scripts will default to 1600 internally.

This computed `max_train_steps` is what lands in the main TOML's `max_train_steps` key
(§2) — it is NOT simply the raw widget value when `dataset_config` is unset and the
widget was left at `0`.

### 3d. `lr_warmup_steps` derivation (also pure GUI-side, no subprocess)
Runs unconditionally, independent of `dataset_config` (`finetune_gui.py:1030-1042`):
- If `lr_warmup_steps widget > 0`: use it as-is (`int()`); warn if `lr_warmup` (percent
  widget) is also `> 0` since it will be ignored.
- Elif `lr_warmup != 0`: `lr_warmup_steps = lr_warmup / 100` (treated as a fraction, not
  multiplied by total steps — this looks like it may be a pre-existing GUI quirk; flag
  for the equivalence harness rather than assume correctness).
- Else: `lr_warmup_steps = 0`.

## 4. Derived/composite fields

Fields whose value written to `config_toml_data` (or command line) is not a direct
pass-through of a single widget:

| TOML key / output | Composed from | Logic |
|---|---|---|
| `cache_text_encoder_outputs` | `sdxl_cache_text_encoder_outputs`, `sd3_cache_text_encoder_outputs`, `flux1_cache_text_encoder_outputs`, `anima_cache_text_encoder_outputs`, `lumina_cache_text_encoder_outputs` | `(sdxl_checkbox and sdxl_...) or (sd3_checkbox and sd3_...) or (flux1_checkbox and flux1_...) or (anima_checkbox and anima_...) or (lumina_checkbox and lumina_...)` — OR across 5 arch-gated pairs |
| `cache_text_encoder_outputs_to_disk` | `sd3_..._to_disk`, `flux1_..._to_disk`, `anima_..._to_disk`, `lumina_..._to_disk` | Same OR pattern but **no sdxl term** — SDXL has no "to-disk" variant wired in |
| `no_half_vae` | `sdxl_checkbox`, `sdxl_no_half_vae` | `sdxl_checkbox and sdxl_no_half_vae` |
| `train_inpainting` (also mutates `cache_latents`/`cache_latents_to_disk`) | `train_inpainting` checkbox, `sd3_checkbox`, `flux1_checkbox`, `anima_checkbox`, `lumina_checkbox` | `train_inpainting and not (sd3 or flux1 or anima or lumina)`; if result true, forces `cache_latents = cache_latents_to_disk = False` |
| `in_json` | `train_dir`, `latent_metadata_filename`, `caption_metadata_filename`, `use_latent_files` | `f"{train_dir}/{latent_metadata_filename}"` if `use_latent_files == "Yes"` else `f"{train_dir}/{caption_metadata_filename}"` |
| `sample_prompts` | `sample.sample_prompts`, `output_dir` | `create_prompt_file(sample_prompts, output_dir)` — writes a prompt file to disk, TOML stores the resulting path, not raw textbox text |
| `xformers` / `sdpa` | `advanced_training.xformers` (single dropdown, choices include `"xformers"`/`"sdpa"`/other) | One dropdown fans out into TWO independent TOML keys: `xformers = True if value=="xformers" else None`, `sdpa = True if value=="sdpa" else None` |
| `clip_l`, `t5xxl`, `ae`, `fused_backward_pass`, `discrete_flow_shift`, `model_prediction_type`, `timestep_sampling`, `sigmoid_scale` | per-arch duplicate widgets (`sd3_training.X` / `flux1_training.X` / `anima_training.X` / `lumina_training.X`) | Same logical field is duplicated once per architecture's component class (to allow different defaults/labels per arch); `train_model` picks exactly one via `if sd3_checkbox / elif flux1_checkbox / elif anima_checkbox / elif lumina_checkbox` chain and folds to one TOML key |
| `max_train_steps` | `basic_training.max_train_steps`, `image_folder` file count, `dataset_repeats`, `train_batch_size`, `gradient_accumulation_steps`, `epoch`, `flip_aug` | See §3c — GUI-computed when `0` and no `dataset_config`; otherwise passthrough |
| `lr_warmup_steps` | `basic_training.lr_warmup` (percent), `basic_training.lr_warmup_steps` (absolute) | See §3d — absolute wins if `>0`, else percent-as-fraction, else `0` |
| `split_mode`, `train_blocks` | none (no widgets at all) | Hardcoded `None` always; present in the dict purely as documentation/placeholder that this tab's flux path (`flux_train.py`) doesn't accept these LoRA-only (`flux_train_network.py`) args — always dropped by the empty/`None` filter, never reach the TOML |
| `show_timesteps`, `show_timesteps_resolution` | `advanced_training.show_timesteps`, `advanced_training.show_timesteps_resolution` | Gated by arch (flux1/sd3/anima/lumina) AND by `show_timesteps` itself being truthy — i.e. `show_timesteps_resolution` depends on the sibling field's value, not just its own |
| `create_caption` / `create_buckets` (save-config JSON) vs. `generate_caption_database` / `generate_image_buckets` (train_model param) | same two checkboxes | `train_model`'s parameter names differ from `save_configuration`/`open_configuration`'s; the tab code bridges this via `_TRAIN_TO_CONFIG_ALIASES = {"generate_caption_database": "create_caption", "generate_image_buckets": "create_buckets"}` (`finetune_gui.py:2023-2026`) — same widget, two different key names depending on which function is called |
| Post-`train_model`-dispatch `parameters` rewrite | `train_inpainting`, `cache_latents`, `cache_latents_to_disk` | After the arch-based override logic runs, `train_model` re-splices the JSON-save `parameters` list (used for the human-readable training-config JSON written per training run) so the saved JSON reflects the corrected values, not the raw widget inputs (`finetune_gui.py:1109-1119`) |
| `wandb_run_name` | `advanced_training.wandb_run_name`, `output_name` | Falls back to `output_name` if the widget is `""` |
| `sample.sample_prompts` file, run TOML file, per-run training-config JSON | n/a | Three separate files get written per training run: (1) prompt file via `create_prompt_file`, (2) the actual trainer TOML at `<output_dir>/config_finetune-<timestamp>.toml`, (3) a human-readable JSON snapshot at `<output_dir>/<output_name>_<timestamp>.json` via `SaveConfigFile` (this JSON is NOT what's passed to sd-scripts; only the TOML is, via `--config_file`) |

## Other structural notes for the v2 registry

- `save_configuration`/`open_configuration` share one long positional parameter list
  (~230 params) that is IN A DIFFERENT ORDER and has DIFFERENT NAMES for two fields than
  `train_model`'s list (`generate_caption_database`/`generate_image_buckets` vs.
  `create_caption`/`create_buckets` — see Derived table). Any v2 field registry must
  treat these as one canonical name with an explicit alias, not assume the old GUI's
  three functions are already using one shared vocabulary.
- This tab already migrated off raw positional Gradio wiring: `FIELD_REGISTRY` (a
  list of `(name, component)` pairs, `finetune_gui.py:1720-2006`) is the single order
  source for `settings_list`, and `.click()`/`.input()` handlers use **dict-keyed**
  `inputs={...}`/`outputs={...}` sets plus adapter closures
  (`_kwargs_from_registry`, `_config_kwargs_from_registry`) that look up values by
  component identity, not position (`finetune_gui.py:2018-2107`). This is close in
  spirit to the v2 registry design already, and is a good template to compare the new
  `builder.py`'s ordered-dict approach against — but note it is layered ON TOP of the
  old positional `train_model`/`save_configuration`/`open_configuration` signatures,
  it does not replace them.
- `open_configuration` loads legacy `.json` presets, not TOML (`json.load`,
  `finetune_gui.py:587-588`) — confirms the JSON→TOML importer is needed for the
  Finetune tab's own preset corpus (`presets/finetune/*.json`) too.
- `save_configuration` always writes JSON via `SaveConfigFile` (uses `json.dump`
  internally per `common_gui.py`), not TOML — only the ephemeral per-run
  `config_finetune-<timestamp>.toml` (built fresh inside `train_model`) is TOML and is
  the one actually passed to sd-scripts via `--config_file`.
