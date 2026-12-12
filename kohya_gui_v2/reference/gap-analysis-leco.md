# Gap Analysis -- LeCo

Source: `wargame/reference/arch-matrix-leco.md` (56 GUI-emitted TOML keys) vs.
`wargame/reference/trainer-args-full.md` (`train_leco.py` 121 args, `sdxl_train_leco.py` 122 args).
Classification: (i) GUI-emits ∩ parser = port, (ii) GUI-emits ∖ parser = defect/dead, (iii) parser ∖ GUI-emits = gap candidate.

## FLAGGED FINDING: `prompts_file` requires `required_cli=True` treatment

`prompts_file` appears as a **port** row in both tables below (the GUI already writes it to the
TOML and the parser accepts it as a TOML-namespace key) -- but that hides the actual defect. Both
`train_leco.py` and `sdxl_train_leco.py` declare `--prompts_file` with `required=True` in
`setup_parser()`, and argparse enforces `required=True` during the FIRST `parser.parse_args()`
call against real `sys.argv`, which happens BEFORE `--config_file`'s TOML is loaded and merged
(`sd-scripts/library/args.py:1122-1186`, the second parse). The current `leco_gui.py` never puts
`--prompts_file` on the actual command line -- only in the TOML -- so **every LeCo training run
launched from the current GUI crashes immediately** with argparse's required-argument error,
regardless of what the user filled in (see `arch-matrix-leco.md` §3 for the full trace, confirmed
against both scripts' `__main__` blocks).

**Disposition for the v2 registry (Move 5):** the `prompts_file` `FieldSpec` MUST carry a
`required_cli=True` flag so `kohya_gui_v2/registry.py`'s `BackendSpec` command-construction step
always appends `--prompts_file <value>` directly onto the `accelerate launch ... --config_file
<toml>` command line, in addition to writing the key into the TOML (which stays for round-trip
fidelity / for any future backend that reads it from the TOML only). This is v2's fix for the
confirmed production bug and requires no edit to `sd-scripts` or to `kohya_gui/leco_gui.py`
(Abort Conditions #1/#2 stay satisfied -- production `leco_gui.py`'s own fix is a separate,
out-of-scope change, recommended as a follow-up GitHub issue per the arch matrix).

## No defect/dead rows

Both architectures show **zero** GUI-emits-but-parser-rejects keys -- the arch matrix's own
observation (§4: "No widget in this tab is purely gui_only ... except the 11 accelerate-launch
keys") is confirmed by this parser-level diff. The 11 accelerate-launch-only keys
(`num_processes`, `num_machines`, `multi_gpu`, `gpu_ids`, `main_process_port`,
`num_cpu_threads_per_process`, `dynamo_backend`, `dynamo_mode`, `dynamo_use_fullgraph`,
`dynamo_use_dynamic`, `extra_accelerate_launch_args`) are correctly routed to the accelerate-launch
CLI prefix rather than the TOML by the current GUI, so they never appear in the 56-key
`config_toml_data` set being diffed here and are out of scope for this table (they belong to
`BackendSpec`'s launcher-prefix construction, not a per-training-type `FieldSpec`).

## Architecture: sd15/sd2 (`train_leco.py`, 121 args)

Port: 56 · Defect/dead: 0 · Gap candidates: 65

| arg name | category | disposition | note |
|---|---|---|---|
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `leco_denoise_guidance_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `max_denoising_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mem_eff_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_snr_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mixed_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_metadata` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `prompts_file` | port | n/a | **PORTED BUT FLAGGED**: `--prompts_file` is `required=True` in both LeCo scripts' argparse (`sd-scripts/train_leco.py:59`, `sd-scripts/sdxl_train_leco.py:61`) and is checked against raw `sys.argv` during `parser.parse_args()`, BEFORE `--config_file`'s TOML is ever read (`library/args.py:1122-1186` runs second). The current GUI (`leco_gui.py`) writes `prompts_file` only into the TOML, never onto the CLI -- every LeCo run launched from the old GUI crashes with `SystemExit(2): the following arguments are required: --prompts_file` (confirmed bug, see `arch-matrix-leco.md` §3). **v2 must give `prompts_file` a `required_cli=True` `FieldSpec` flag (per Move 5) so `BackendSpec` command construction always emits `--prompts_file <value>` directly on the `accelerate launch` command line IN ADDITION to writing it into the TOML** -- this is v2's fix for the confirmed production crash; the fix does not touch `sd-scripts` or `leco_gui.py` (both out of scope per Abort Conditions #1/#2). |
| `resume` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_model_as` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_on_train_end` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `zero_terminal_snr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `adaptive_noise_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `async_upload` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_latents` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_latents_to_disk` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `dynamo_backend` | gap candidate | exclude | accelerate-launch flag: the GUI writes it to the launcher prefix, never the TOML (see the accelerate-launch-only note above); a TOML FieldSpec would collide with it. |
| `fp8_base` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `highvram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_c` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_schedule` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_path_in_repo` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_id` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_visibility` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_token` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ip_noise_gamma` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ip_noise_gamma_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `loss_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_data_loader_n_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_train_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `min_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multires_noise_discount` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multires_noise_iterations` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `network_train_text_encoder_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `network_train_unet_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `noise_offset_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `persistent_data_loader_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `resume_from_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_every_n_epochs` | gap candidate | expose | Companion to sample_prompts; expose alongside it. |
| `sample_every_n_steps` | gap candidate | expose | Companion to sample_prompts; expose alongside it. |
| `sample_prompts` | gap candidate | expose | Sample-image generation during training is a widely-used QA feature the current LeCo GUI never exposes at all (unlike TI/LoRA which do) -- promote out of Advanced. |
| `sample_sampler` | gap candidate | expose | Companion to sample_prompts; only meaningful together, expose alongside it. |
| `save_every_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_last_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_last_n_epochs_state` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_state_to_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `scale_v_pred_loss_like_noise_pred` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `v_pred_like_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Architecture: sdxl (`sdxl_train_leco.py`, 122 args)

Port: 56 · Defect/dead: 0 · Gap candidates: 66

| arg name | category | disposition | note |
|---|---|---|---|
| `clip_skip` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `dim_from_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_bf16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `full_fp16` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_accumulation_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `gradient_checkpointing` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `learning_rate` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `leco_denoise_guidance_scale` | port | n/a | GUI already emits this key and it is accepted by the parser. |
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
| `max_denoising_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_grad_norm` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `max_train_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mem_eff_attn` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `min_snr_gamma` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `mixed_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_alpha` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dim` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_dropout` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_module` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `network_weights` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `no_metadata` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `noise_offset` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_args` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `optimizer_type` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_dir` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `output_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `pretrained_model_name_or_path` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `prompts_file` | port | n/a | **PORTED BUT FLAGGED**: `--prompts_file` is `required=True` in both LeCo scripts' argparse (`sd-scripts/train_leco.py:59`, `sd-scripts/sdxl_train_leco.py:61`) and is checked against raw `sys.argv` during `parser.parse_args()`, BEFORE `--config_file`'s TOML is ever read (`library/args.py:1122-1186` runs second). The current GUI (`leco_gui.py`) writes `prompts_file` only into the TOML, never onto the CLI -- every LeCo run launched from the old GUI crashes with `SystemExit(2): the following arguments are required: --prompts_file` (confirmed bug, see `arch-matrix-leco.md` §3). **v2 must give `prompts_file` a `required_cli=True` `FieldSpec` flag (per Move 5) so `BackendSpec` command construction always emits `--prompts_file <value>` directly on the `accelerate launch` command line IN ADDITION to writing it into the TOML** -- this is v2's fix for the confirmed production crash; the fix does not touch `sd-scripts` or `leco_gui.py` (both out of scope per Abort Conditions #1/#2). |
| `resume` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_every_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_last_n_steps_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_model_as` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_precision` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `save_state_on_train_end` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `sdpa` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `seed` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `training_comment` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `unet_lr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v2` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `v_parameterization` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_api_key` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `wandb_run_name` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `xformers` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `zero_terminal_snr` | port | n/a | GUI already emits this key and it is accepted by the parser. |
| `adaptive_noise_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `async_upload` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_latents` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `cache_latents_to_disk` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `config_file` | gap candidate | exclude | meta-arg: identifies the TOML file itself; not a field. |
| `console_log_file` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_level` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `console_log_simple` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ddp_gradient_as_bucket_view` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_static_graph` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `ddp_timeout` | gap candidate | exclude | distributed-internals: DDP tuning flag. |
| `debiased_estimation_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `deepspeed` | gap candidate | exclude | distributed-internals: DeepSpeed launcher toggle, out of BackendSpec's subprocess-launch scope for now. |
| `disable_mmap_load_safetensors` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `dynamo_backend` | gap candidate | exclude | accelerate-launch flag: the GUI writes it to the launcher prefix, never the TOML (see the accelerate-launch-only note above); a TOML FieldSpec would collide with it. |
| `fp8_base` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `fused_backward_pass` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `highvram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_c` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_scale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huber_schedule` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_path_in_repo` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_id` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_repo_visibility` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `huggingface_token` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ip_noise_gamma` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `ip_noise_gamma_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `log_prefix` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `loss_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lowram` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_decay_steps` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_min_lr_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_timescale` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `lr_scheduler_type` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_data_loader_n_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_token_length` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `max_train_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `min_timestep` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multires_noise_discount` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `multires_noise_iterations` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `network_train_text_encoder_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `network_train_unet_only` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `noise_offset_random_strength` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `output_config` | gap candidate | exclude | meta-arg: dumps current args to TOML; not a training field. |
| `persistent_data_loader_workers` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `resume_from_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_at_first` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `sample_every_n_epochs` | gap candidate | expose | Companion to sample_prompts; expose alongside it. |
| `sample_every_n_steps` | gap candidate | expose | Companion to sample_prompts; expose alongside it. |
| `sample_prompts` | gap candidate | expose | Sample-image generation during training is a widely-used QA feature the current LeCo GUI never exposes at all (unlike TI/LoRA which do) -- promote out of Advanced. |
| `sample_sampler` | gap candidate | expose | Companion to sample_prompts; only meaningful together, expose alongside it. |
| `save_every_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_last_n_epochs` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_last_n_epochs_state` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_n_epoch_ratio` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `save_state_to_huggingface` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `scale_v_pred_loss_like_noise_pred` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `tokenizer_cache_dir` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `torch_compile` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `train_batch_size` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `use_8bit_adam` | gap candidate | exclude | deprecated alias superseded by optimizer_type=bitsandbytes.optim.AdamW8bit. |
| `use_lion_optimizer` | gap candidate | exclude | deprecated alias superseded by optimizer_type=Lion. |
| `v_pred_like_loss` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |
| `vae` | gap candidate | expose-advanced | Mechanical default: not meta/deprecated/distributed-internals; lands in an Advanced accordion group. |

## Disposition breakdown

- sd15/sd2: 4 expose, 52 expose-advanced, 9 exclude, 0 defer (of 65 gap candidates)
- sdxl: 4 expose, 53 expose-advanced, 9 exclude, 0 defer (of 66 gap candidates)
