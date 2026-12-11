# Architecture Matrix — Anima LLLite Tab (`kohya_gui/anima_lllite_gui.py`)

Source read in full (1655 lines) on 2026-07-11 @ branch `feat/gradio-6.17.3-info-tooltip`.
Verified against `sd-scripts/anima_train_control_net_lllite.py` (exists at
`D:\kohya_ss\sd-scripts\anima_train_control_net_lllite.py`) and
`kohya_gui/class_anima.py` (shared `animaTraining` widget class).

## 1. Architecture selector → sd-scripts entry script

This tab is **single-purpose**: unlike `lora_gui.py` (which branches on
`flux1_checkbox` / `sd3_checkbox` / `anima_checkbox` / `lumina_checkbox` /
`hunyuan_image_checkbox` to pick a script), `anima_lllite_gui.py` has **no
model-type checkbox or radio at all**. The `run_cmd.append(...)` call at
line 592 is unconditional.

| Architecture selector | sd-scripts entry script invoked | Brief notes |
|---|---|---|
| *(none — tab is architecture-fixed)* | `sd-scripts/anima_train_control_net_lllite.py` (line 592: `run_cmd.append(rf"{scriptdir}/sd-scripts/anima_train_control_net_lllite.py")`) | Always Anima DiT + ControlNet-LLLite adapter training. `anima_always_on = gr.Checkbox(value=True, visible=False)` (line 795) is passed to the shared `animaTraining` component purely to force its accordion open/visible — it is **not** a TOML key and does not gate script selection. Backend is documented as experimental; the module docstring (lines 1-6) states the backend **asserts** if `blocks_to_swap` / `cpu_offload_checkpointing` / `unsloth_offload_checkpointing` / `deepspeed` / `fused_backward_pass` are enabled, so this tab deliberately does not expose those options (confirmed: `animaTraining(..., show_unsloth_offload_checkpointing=False)` at line 963, and no blocks-to-swap/deepspeed/fused-backward-pass widgets appear anywhere in the file). |

Guard rail found in `train_model` (lines 483-489): if `anima_compile` AND
`anima_torch_compile` are both truthy, training is refused before the TOML is
written — the backend asserts if both compile paths are set simultaneously.

## 2. `config_toml_data` keys (85 total)

Built at lines 599-726, then filtered (line 730-734: drop any value in
`["", False, None]`) and alphabetically sorted (line 736) before
`toml.dump`. All keys below are **universal** (single architecture, single
training type — "gated on" only means gated on a *sibling widget value*, not
on an architecture choice).

Two distinct key spaces exist in this file:
- **TOML key space** (`config_toml_data`, written to `config_anima_lllite-<ts>.toml`, passed via `--config_file` to the trainer) — trainer-arg names.
- **JSON key space** (`save_configuration`/`open_configuration`/post-run history JSON via `SaveConfigFile`) — raw GUI parameter names (the `train_model` signature), used for the GUI's own persisted preset files.

The "GUI variable name" column below shows the JSON-space name when it
differs from the TOML key.

| TOML key | GUI variable name (if different) | Gated on | Special-handling notes |
|---|---|---|---|
| `pretrained_model_name_or_path` | — | universal | required; validated via `validate_model_path` |
| `output_dir` | — | universal | required |
| `output_name` | — | universal | also used as fallback for `wandb_run_name` |
| `save_model_as` | — | universal | radio: ckpt/safetensors |
| `save_precision` | — | universal | radio: float/fp16/bf16 |
| `training_comment` | — | universal | dropped if empty |
| `no_metadata` | — | universal | dropped if False |
| `dataset_config` | — | universal | when set, disables `train_data_dir`/`conditioning_data_dir` (see Derived section) |
| `train_data_dir` | — | only emitted if `dataset_config` is falsy | required unless `dataset_config` set |
| `conditioning_data_dir` | — | only emitted if `dataset_config` is falsy | required unless `dataset_config` set; ControlNet-format pairing by basename |
| `resolution` | — | universal | coerced to `str(int(x))` if GUI value arrives as int/float (defensive; widget is a Textbox so normally already str) |
| `enable_bucket` | — | universal | — |
| `min_bucket_reso` | — | only emitted if `enable_bucket` True | `int()`, else `None` |
| `max_bucket_reso` | — | only emitted if `enable_bucket` True | `int()`, else `None` |
| `train_batch_size` | — | universal | `int()` |
| `max_train_epochs` | — | universal | `0` → `None` (sentinel: "let steps drive training") |
| `max_train_steps` | — | universal | `0` → `None` (sentinel: "epochs-only") |
| `caption_extension` | — | universal | — |
| `cache_latents` | — | universal | — |
| `cache_latents_to_disk` | — | universal | — |
| `cache_text_encoder_outputs` | — | universal | widget lives on the shared `animaTraining` component, not a local widget |
| `cache_text_encoder_outputs_to_disk` | — | universal | same as above |
| `seed` | — | universal | `0` → `None` (sentinel: "let sd-scripts randomize") |
| `gradient_accumulation_steps` | — | universal | `int()` |
| `qwen3` | `anima_qwen3` | universal | required; validated via `validate_model_path`; sourced from `animaTraining.qwen3` widget |
| `vae` | `anima_vae` | universal | required; validated via `validate_model_path` |
| `llm_adapter_path` | `anima_llm_adapter_path` | universal | empty → `None`; validated via `validate_model_path` only if non-empty |
| `t5_tokenizer_path` | `anima_t5_tokenizer_path` | universal | empty → `None`; validated via `validate_folder_path` only if non-empty |
| `discrete_flow_shift` | `anima_discrete_flow_shift` | universal | `float()` |
| `timestep_sampling` | `anima_timestep_sampling` | universal | — |
| `sigmoid_scale` | `anima_sigmoid_scale` | universal | `float()` |
| `qwen3_max_token_length` | `anima_qwen3_max_token_length` | universal | `int()` |
| `t5_max_token_length` | `anima_t5_max_token_length` | universal | `int()` |
| `attn_mode` | `anima_attn_mode` | universal | value `"torch"` (the default) is deliberately mapped to `None` so the default is omitted from the TOML |
| `split_attn` | `anima_split_attn` | universal | — |
| `vae_chunk_size` | `anima_vae_chunk_size` | universal | falsy → `None`, else `int()` |
| `vae_disable_cache` | `anima_vae_disable_cache` | universal | — |
| `qwen_image_vae_2d` | `anima_qwen_image_vae_2d` | universal | — |
| `compile` | `anima_compile` | universal | per-block Torch Compile toggle; mutually exclusive with `torch_compile` (enforced pre-flight, not just at TOML build) |
| `torch_compile` | `anima_torch_compile` | universal | legacy/whole-graph Torch Compile toggle |
| `compile_backend` | `anima_compile_backend` | only emitted if `anima_compile` True | — |
| `compile_mode` | `anima_compile_mode` | only emitted if `anima_compile` True | — |
| `compile_dynamic` | `anima_compile_dynamic` | only emitted if `anima_compile` True AND value != `"auto"` | double-gated |
| `compile_fullgraph` | `anima_compile_fullgraph` | only emitted if `anima_compile` True | — |
| `compile_cache_size_limit` | `anima_compile_cache_size_limit` | only emitted if `anima_compile` True AND value truthy | `int()`; double-gated |
| `cond_emb_dim` | — | universal | `int()`; LLLite-specific |
| `lllite_mlp_dim` | — | universal | `int()`; LLLite-specific (LoRA-rank-like hidden dim) |
| `lllite_target_layers` | — | universal | LLLite-specific; preset string or comma-separated atomic specifiers (see `LLLITE_TARGET_LAYER_CHOICES`, lines 69-80) |
| `lllite_cond_dim` | — | universal | `int()`; LLLite-specific |
| `lllite_cond_resblocks` | — | universal | `int()`; LLLite-specific |
| `lllite_use_aspp` | — | universal | LLLite-specific; multi-scale ASPP tail toggle |
| `lllite_dropout` | — | universal | `0`/`""`/`None` → `None` (0 = disabled), else `float()` |
| `lllite_multiplier` | — | universal | LLLite-specific; UI warns "do not set to 0" |
| `network_weights` | — | universal | empty → `None`; resumes/loads pretrained LLLite weights; validated via `validate_file_path` |
| `lllite_cond_in_channels` | — | universal | dropdown `[3, 4]`; 3=RGB, 4=RGB+mask (inpainting) |
| `lllite_inpaint_masked_input` | — | universal | only meaningful when `lllite_cond_in_channels == 4` (UI-documented, not code-enforced) |
| `learning_rate` | — | universal | — |
| `optimizer_type` | `optimizer` | universal | **renamed**: GUI/JSON key is `optimizer`, TOML key is `optimizer_type` |
| `optimizer_args` | — | universal | free-text → `str(x).replace('"','').split()` (space-separated arg list); empty/`[]`/`None` → `None` |
| `lr_scheduler` | — | universal | — |
| `lr_scheduler_args` | — | universal | same list-parsing as `optimizer_args` |
| `lr_warmup_steps` | — | universal | passed through as-is (no explicit `int()` cast, unlike most other numeric fields) |
| `lr_scheduler_num_cycles` | — | universal | `""` → `None`, else `int()`; only meaningful with `cosine_with_restarts` |
| `lr_scheduler_power` | — | universal | passed through as-is; only meaningful with `polynomial` |
| `max_grad_norm` | — | universal | passed through as-is; `0` disables clipping (UI-documented) |
| `gradient_checkpointing` | — | universal | — |
| `full_fp16` | — | universal | — |
| `full_bf16` | — | universal | — |
| `mixed_precision` | — | universal | **dual-purpose**: also fed into `AccelerateLaunch.run_cmd()` to build the `accelerate launch` CLI prefix (line 588) *and* written into `config_toml_data` (line 699) — the only accelerate-launch-shared field that lands in the TOML |
| `save_every_n_epochs` | — | universal | `0` → `None`, else `int()` |
| `save_every_n_steps` | — | universal | `0` → `None`, else `int()` |
| `save_last_n_steps` | — | universal | `0` → `None`, else `int()` |
| `save_last_n_steps_state` | — | universal | `0` → `None`, else `int()` |
| `save_state` | — | universal | — |
| `save_state_on_train_end` | — | universal | — |
| `resume` | — | universal | validated via `validate_folder_path` |
| `logging_dir` | — | universal | validated + auto-created (`can_be_written_to=True, create_if_not_exists=True`) |
| `log_with` | — | universal | dropdown `["", "tensorboard", "wandb", "all"]` |
| `log_tracker_name` | — | universal | — |
| `log_tracker_config` | — | universal | validated via `validate_file_path` |
| `log_config` | — | universal | — |
| `wandb_api_key` | — | universal | — |
| `wandb_run_name` | — | universal | `""` → falls back to `output_name` (derived default, see Derived section) |
| `show_timesteps` | — | universal | dropdown `["", "console", "image"]`; truthy value causes sd-scripts to visualize sampling and exit **without training** |
| `show_timesteps_resolution` | — | only emitted if `show_timesteps` truthy | — |

### Fields that exist on the tab / in the GUI signature but are **NOT** in `config_toml_data`

These are accelerate-launch CLI arguments, consumed only by
`AccelerateLaunch.run_cmd()` (lines 576-590) to build the `accelerate launch
...` command prefix that precedes the script path — they never reach the
TOML/`--config_file`:

`num_cpu_threads_per_process`, `num_processes`, `num_machines`, `multi_gpu`,
`gpu_ids`, `main_process_port`, `dynamo_backend`, `dynamo_mode`,
`dynamo_use_fullgraph`, `dynamo_use_dynamic`, `extra_accelerate_launch_args`.

(`mixed_precision` is the one exception — it is used for both purposes; see
its row above.)

These fields **are** present in the `train_model`/`save_configuration`/
`open_configuration` signatures and therefore **are** persisted to the JSON
preset file (`SaveConfigFile`), just never to the run TOML. A JSON→TOML
importer must special-case them as "accelerate-launch-only, do not project
into TOML."

## 3. Derived / composite fields

Widgets whose value is not a direct 1:1 TOML key:

| GUI widget(s) | Resulting TOML key(s) | Derivation logic |
|---|---|---|
| `dataset_config`, `train_data_dir`, `conditioning_data_dir` | `dataset_config`, `train_data_dir`, `conditioning_data_dir` | Mutually exclusive: if `dataset_config` is set, `train_data_dir` and `conditioning_data_dir` are forced to `None` (and vice versa at the validation stage: `train_model` requires the folder pair only when `dataset_config` is empty). This is presented as one dataset-source choice in the UI but is three separate widgets with cross-gating logic in `train_model`, not a single dropdown. |
| `enable_bucket`, `min_bucket_reso`, `max_bucket_reso` | `min_bucket_reso`, `max_bucket_reso` | The two resolution bounds are only meaningful (and only emitted) when `enable_bucket` is True; otherwise both collapse to `None` regardless of their widget values. |
| `max_train_epochs`, `max_train_steps` | same names | Both are numeric widgets with `0` used as a GUI-level "unset" sentinel that must be translated to `None` for the trainer (0 is not a valid literal value to send). |
| `seed` | `seed` | Same `0`→`None` sentinel pattern; 0 means "let sd-scripts pick a random seed" per the widget's `info=` text. |
| `anima_attn_mode` | `attn_mode` | The literal default value `"torch"` is translated to `None` on write so the trainer's own default applies (keeps the TOML minimal) — this is a value-based special case, not just an emptiness check. |
| `anima_compile` (gate) | `compile_backend`, `compile_mode`, `compile_dynamic`, `compile_fullgraph`, `compile_cache_size_limit` | Five sub-fields of the "per-block Torch Compile" widget group are only written when the parent `anima_compile` checkbox is True; `compile_dynamic` has a second gate (`!= "auto"`) and `compile_cache_size_limit` has a second gate (truthy value). |
| `optimizer_args`, `lr_scheduler_args` | same names | Free-text space-separated strings are parsed into a list via `str(x).replace('"', "").split()` before being placed in the TOML (sd-scripts expects a list-of-strings arg, not a raw string). |
| `wandb_run_name`, `output_name` | `wandb_run_name` | If `wandb_run_name` is left blank, the value written is `output_name` instead — a cross-field default, not a per-widget default. |
| `show_timesteps`, `show_timesteps_resolution` | `show_timesteps_resolution` | Only emitted when `show_timesteps` is truthy; otherwise dropped even if the resolution widget has a value. |
| `resolution` | `resolution` | Defensive `str(int(x))` coercion in case the value arrives as a number instead of the expected string (widget is a Textbox, so this branch is effectively dead code today but documents an expected type). |
| *(whole dict)* | *(whole dict)* | Blanket post-filter (line 730-734) drops any key whose resolved value is exactly `""`, `False`, or `None` — this is what actually suppresses unset optional TOML keys; most of the `None`-producing branches above exist specifically to feed this filter. Sorted alphabetically before dump (line 736), which is why key discovery order in code and TOML file order differ. |
| `anima_always_on` (`gr.Checkbox(value=True, visible=False)`) | *(none)* | GUI-only plumbing to force the shared `animaTraining` accordion open on this dedicated tab; never enters `config_toml_data`, `save_configuration`, or `open_configuration` — confirmed absent from `FIELD_REGISTRY` (lines 1432-1544). |

### Save/Open/Print button wiring (framework note, not a TOML concern)

The tab uses a single ordered `FIELD_REGISTRY` list of `(name, component)`
pairs (lines 1432-1544) as the one source of truth for widget order — `
save_configuration`, `open_configuration`, and `train_model` are called via
adapter closures (`_kwargs_from_registry`, lines 1550-1601) that map a
Gradio-6 `dict`-keyed event payload to the positional kwargs those three
functions expect. This is already close to the "one ordered dict, no
hand-synced second list" pattern the wargame plan wants for `builder.py` —
worth reusing as a reference implementation when designing
`kohya_gui_v2/builder.py`.
