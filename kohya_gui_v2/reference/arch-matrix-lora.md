# LoRA tab (`kohya_gui/lora_gui.py`) — architecture × config_toml_data matrix

Source: `D:\kohya_ss\kohya_gui\lora_gui.py` @ branch `feat/gradio-6.17.3-info-tooltip` (`ee9fc17`), read in full
(lines 1–4009). `train_model()` starts at line 952; the single `config_toml_data` dict literal spans
**lines 1933–2339**, is falsy-filtered at **lines 2343–2347**, then one key (`max_data_loader_n_workers`) is
force-added at line 2349 before the dict is sorted and dumped to TOML at line 2352–2360.

All GUI parameter names below are `train_model()`'s own parameter names (these are also the kwarg names
Gradio passes in, per the `FIELD_REGISTRY` kwargs-by-identity wiring added for GH #3543 M2 — see lines
3810–3903). Sd-scripts entry scripts confirmed to exist under `D:\kohya_ss\sd-scripts\`:
`train_network.py`, `sdxl_train_network.py`, `flux_train_network.py`, `sd3_train_network.py`,
`hunyuan_image_train_network.py`, `anima_train_network.py`, `lumina_train_network.py`.

## 1. Architecture selector → sd-scripts entry script

Selection logic at **lines 1586–1599** (first-match `if`/`elif` chain — checked in this exact order,
so if e.g. both `sdxl` and `flux1_checkbox` were somehow true, `sdxl` wins):

| # | Condition (as written) | Entry script invoked | Notes |
|---|---|---|---|
| 1 | `sdxl` is truthy | `sdxl_train_network.py` | `sdxl` is the GUI param name for the SDXL radio/checkbox (`source_model.sdxl_checkbox`, see line 2561/2630). Checked FIRST, before flux/sd3/etc. |
| 2 | `elif flux1_checkbox` | `flux_train_network.py` | |
| 3 | `elif sd3_checkbox` | `sd3_train_network.py` | |
| 4 | `elif hunyuan_image_checkbox` | `hunyuan_image_train_network.py` | |
| 5 | `elif anima_checkbox` | `anima_train_network.py` | |
| 6 | `elif lumina_checkbox` | `lumina_train_network.py` | |
| 7 | `else` (none of the above; implicitly SD1.x/SD2) | `train_network.py` | SD1.5/SD2 have no dedicated checkbox — they are the fallthrough default. `v2` (bool) and `v_parameterization` (bool) are separate flags layered on top of this same script for SD2.x. |

Architecture keys implied for the new registry: `sd15` (default/no checkbox, `v2=False`), `sd2`
(default path with `v2=True`), `sdxl`, `flux1`, `sd3`, `hunyuan_image`, `anima`, `lumina` → **8 architectures**
(counting sd15/sd2 as distinct since `v2` changes trainer behavior even though the script is the same).

Cross-cutting validation guards (not script selection, but constrain which `LoRA_type` dropdown values are
legal per architecture — relevant to the v2 registry's `archs` gating on the `LoRA_type`/`network_module`
derivation, see §3):
- Lines 1280–1288: if `flux1_checkbox`, `LoRA_type` must be one of `Flux1`, `Flux1 OFT`, `LyCORIS/*`.
- Lines 1293–1318: `anima_checkbox` ⇔ `LoRA_type == "Anima"` must match both ways (mutual validation);
  same pattern for `lumina_checkbox` ⇔ `LoRA_type == "Lumina"`.
- Lines 1320–1331 (native LoHa/LoKr `LoRA_type in ["Kohya LoHa","Kohya LoKr"]`): requires `sdxl` or
  `anima_checkbox`; explicitly rejects `flux1_checkbox`/`sd3_checkbox`/`hunyuan_image_checkbox`/`lumina_checkbox`.

## 2. `config_toml_data` — every key (195 total)

Legend for "Arch gating": `universal` = present regardless of architecture (still subject to the global
falsy-drop, see below); otherwise the exact boolean condition from the dict literal is summarized.

**Global post-processing (applies to every key, lines 2343–2347):** after the dict is built, any entry whose
value is exactly `""`, `False`, or `None` is dropped entirely before writing TOML. This is the "0.0 == False"
pitfall referenced in the wargame plan: **`False` and `None` are dropped correctly, but the filter is
`value not in ["", False, None]`, and in Python `0 in [False]` is `True`** — so if any coercion above ever
produces literal integer `0` (not float `0.0`), it would ALSO be silently dropped by this `in` check, because
`0 == False` in Python. Skimming the dict, most zero-guarded numeric fields are pre-guarded with an explicit
`if x != 0 else None` (e.g. `min_snr_gamma`, `noise_offset`, `max_timestep`) so they already resolve to `None`
before reaching the filter — but a few keys reach the filter as a bare possibly-zero int/float without that
guard (e.g. `caption_dropout_every_n_epochs`, `min_bucket_reso`, `epoch`, `gradient_accumulation_steps`,
`keep_tokens`, `persistent_data_loader_workers`, `train_batch_size`) — if any of those legitimately need to be
`0`, they will vanish from the TOML the same way a `False` does. Flag this as a **known pitfall to port
deliberately** (`keep_if_falsy` flag per the wargame's Move 3 design) rather than replicate blindly.

| TOML key | GUI variable (if different) | Arch gating | Notes |
|---|---|---|---|
| adaptive_noise_scale | | universal, but value forced to `None` unless `noise_offset_type == "Original"` | zero-guarded (`!= 0`) |
| async_upload | | universal | |
| bucket_no_upscale | | universal | |
| bucket_reso_steps | | universal | |
| cache_latents | | universal | |
| cache_latents_to_disk | | universal | forced `False` earlier if `train_inpainting` (line 1613) |
| cache_text_encoder_outputs | *(composite, see §3)* | `sdxl`\|`flux1`\|`sd3`\|`hunyuan_image`\|`anima`\|`lumina` (each with its own per-arch checkbox var) | value is `True` or `None`, never `False` |
| cache_text_encoder_outputs_to_disk | *(composite, see §3)* | same 6-arch set | value is `True` or `None` |
| caption_dropout_every_n_epochs | | universal | `int()` coerced; no zero-guard — see pitfall note above |
| caption_dropout_rate | | universal | |
| caption_extension | | universal | |
| clip_l | *(composite `clip_l_value`, see §3)* | `sd3` (uses `sd3_clip_l`) or `flux1` (uses `clip_l`) else `None` | |
| clip_skip | | universal EXCEPT forced `None` for `hunyuan_image`/`anima`/`lumina` | also zero-guarded (`!= 0`) |
| color_aug | | universal | |
| dataset_config | | universal | |
| debiased_estimation_loss | | universal | |
| dynamo_backend | | universal | **also independently consumed** by `AccelerateLaunch.run_cmd(...)` (line 1572) to build the `accelerate launch` CLI flags — same GUI value feeds both the command line AND the TOML |
| dim_from_weights | | universal | |
| disable_mmap_load_safetensors | *(composite `disable_mmap_load_safetensors_value`)* | `sd3` only (`sd3_disable_mmap_load_safetensors`) else `None` | |
| enable_bucket | | universal | |
| epoch | | universal | `int()` coerced; no zero-guard |
| flip_aug | | universal | |
| fp8_base | | universal | |
| fp8_base_unet | | `flux1` only else `None` | |
| full_bf16 | | universal | |
| full_fp16 | | universal | |
| fused_backward_pass | GUI var `sd3_fused_backward_pass` | `sd3` only else `None` | renamed |
| gradient_accumulation_steps | | universal | `int()` coerced; no zero-guard |
| gradient_checkpointing | | universal | |
| highvram | | universal | (`lowvram` GUI param exists but is **never written to TOML at all** — see §3) |
| huber_c | | universal | |
| huber_scale | | universal | |
| huber_schedule | | universal | |
| huggingface_repo_id | | universal | |
| huggingface_token | | universal | |
| huggingface_repo_type | | universal | |
| huggingface_repo_visibility | | universal | |
| huggingface_path_in_repo | | universal | |
| ip_noise_gamma | | universal | zero-guarded |
| ip_noise_gamma_random_strength | | universal | |
| keep_tokens | | universal | `int()` coerced; no zero-guard |
| learning_rate | GUI var `learning_rate` → `learning_rate_float` | universal | `float()` coerced, `None`-safe (`0.0` if input `None`) |
| logging_dir | | universal | |
| log_config | | universal | |
| log_tracker_name | | universal | |
| log_tracker_config | | universal | |
| loss_type | | universal | |
| lr_scheduler | | universal | |
| lr_scheduler_args | | universal | **type coercion**: `str(lr_scheduler_args).replace('"','').split()` — list widget flattened to a whitespace-split list of strings |
| lr_scheduler_num_cycles | | universal | falls back to `int(epoch)` if empty string |
| lr_scheduler_power | | universal | |
| lr_scheduler_type | | universal | empty string → `None` |
| lr_warmup_steps | *(derived, see §3)* | universal | see Derived section — NOT a direct 1:1 widget value |
| masked_loss | | universal | |
| max_bucket_reso | | universal | |
| max_grad_norm | | universal | |
| max_timestep | | universal | zero-guarded |
| max_token_length | | universal EXCEPT forced `None` for `flux1`/`hunyuan_image`/`anima`/`lumina` | `int()` coerced |
| max_train_epochs | | universal | zero-guarded (`0` → `None`) |
| max_train_steps | *(derived, see §3)* | universal | zero-guarded; value is recomputed earlier from dataset size/epochs if user left it 0 |
| mem_eff_attn | | universal | |
| metadata_author | | universal | |
| metadata_description | | universal | |
| metadata_license | | universal | |
| metadata_tags | | universal | |
| metadata_title | | universal | |
| min_bucket_reso | | universal | `int()` coerced; no zero-guard |
| min_snr_gamma | | universal | zero-guarded |
| min_timestep | | universal | zero-guarded |
| mixed_precision | | universal | also feeds `AccelerateLaunch.run_cmd` CLI flags (same dual-use pattern as `dynamo_backend`) |
| multires_noise_discount | | forced `None` unless `noise_offset_type == "Multires"` | |
| multires_noise_iterations | | forced `None` unless `noise_offset_type == "Multires"` | also zero-guarded |
| network_alpha | | universal | |
| network_args | *(composite — huge, see §3)* | universal | **type coercion**: `str(network_args).replace('"','').split()`; content differs per `LoRA_type` dropdown selection (LyCORIS presets, Flux1 block dims, LoRA+ ratios, GGPO, native LoHa/LoKr, etc.) |
| network_dim | | universal | |
| network_dropout | | universal | |
| network_module | *(derived entirely from `LoRA_type` dropdown, see §3)* | universal | NOT a direct widget — chosen by `LoRA_type` value (e.g. `LyCORIS/*` → `lycoris.kohya`; `Standard`/`Kohya LoCon` → `networks.lora` or `networks.lora_sd3` if `sd3_checkbox`; `Flux1` → `networks.lora_flux`; `HunyuanImage-2.1` → `networks.lora_hunyuan_image`; `Anima` → `networks.lora_anima`; `Lumina` → `networks.lora_lumina`) |
| network_train_unet_only | *(derived, see §3)* | universal | boolean derived from `text_encoder_lr`/`unet_lr` comparison + `hunyuan_image_checkbox` override |
| network_train_text_encoder_only | *(derived, see §3)* | universal | same derivation family |
| network_weights | | universal | |
| no_half_vae | *(composite)* | `sdxl` only (`sdxl and sdxl_no_half_vae`) else `None` | |
| noise_offset | | forced `None` unless `noise_offset_type == "Original"` | zero-guarded |
| noise_offset_random_strength | | forced `None` unless `noise_offset_type == "Original"` | |
| noise_offset_type | | universal | |
| optimizer_type | GUI var `optimizer` | universal | **renamed** |
| optimizer_args | | universal | **type coercion**: `str().replace('"','').split()`, or `None` if empty list |
| output_dir | | universal | |
| output_name | | universal | |
| persistent_data_loader_workers | | universal | `int()` coerced; no zero-guard |
| pretrained_model_name_or_path | | universal | |
| prior_loss_weight | | universal | |
| random_crop | | universal | |
| reg_data_dir | | universal | |
| resolution | GUI var `max_resolution` | universal | **renamed** |
| resume | | universal | |
| resume_from_huggingface | | universal | |
| sample_every_n_epochs | | universal | zero-guarded |
| sample_every_n_steps | | universal | zero-guarded |
| sample_prompts | *(derived — see §3)* | universal | value is the return of `create_prompt_file(sample_prompts, output_dir)`, i.e. the widget text is written to a prompt file and the TOML key holds a path/derived content, not the raw textbox value |
| sample_sampler | | universal | |
| save_every_n_epochs | | universal | zero-guarded |
| save_every_n_steps | | universal | zero-guarded |
| save_last_n_steps | | universal | zero-guarded |
| save_last_n_steps_state | | universal | zero-guarded |
| save_last_n_epochs | | universal | zero-guarded |
| save_last_n_epochs_state | | universal | zero-guarded |
| save_model_as | | universal | |
| save_precision | | universal | |
| save_state | | universal | |
| save_state_on_train_end | | universal | |
| save_state_to_huggingface | | universal | |
| scale_v_pred_loss_like_noise_pred | | universal | |
| scale_weight_norms | | universal | |
| sdpa | *(derived from `xformers` radio)* | universal | `True` iff `xformers == "sdpa"` else `None` — GUI var `xformers` is a 3-way radio (`xformers`/`sdpa`/`none`) that fans out into TWO different TOML keys (`sdpa` and `xformers`, next row) |
| seed | | universal | `int()` coerced; zero-guarded |
| shuffle_caption | | universal | |
| skip_cache_check | | universal | |
| stop_text_encoder_training | *(derived, see §3)* | universal | recomputed from `max_train_steps` earlier in the function, not the raw widget value; zero-guarded |
| text_encoder_lr | *(composite list, see §3)* | universal | value is a 2-element list `[text_encoder_lr, t5xxl_lr or text_encoder_lr]` or `None` |
| train_batch_size | | universal | no zero-guard |
| train_data_dir | | universal | |
| train_inpainting | *(possibly overridden, see §3)* | forced `False` for `flux1`/`sd3`/`hunyuan_image`/`anima`/`lumina` (only `sd15`/`sd2`/`sdxl` support it) | |
| training_comment | | universal | |
| unet_lr | GUI var `unet_lr` → `unet_lr_float` | universal | `float()` coerced; zero-guarded |
| log_with | | universal | |
| v2 | | universal EXCEPT forced `None` for `hunyuan_image` | |
| v_parameterization | | universal | |
| v_pred_like_loss | | universal | zero-guarded |
| vae | *(composite `vae_value`, see §3)* | `anima` (`anima_vae`) else `hunyuan_image` (`hunyuan_vae`) else plain `vae` widget | |
| vae_batch_size | | universal | zero-guarded |
| wandb_api_key | | universal | |
| wandb_run_name | | universal | **special handling**: falls back to `output_name` if the widget is empty string |
| weighted_captions | | universal | |
| xformers | *(derived from `xformers` radio)* | universal | `True` iff `xformers == "xformers"` else `None` (paired with `sdpa` above) |
| clip_g | | `sd3` only else `None` | |
| clip_g_dropout_rate | | `sd3` only else `None` | |
| clip_l_dropout_rate | GUI var `sd3_clip_l_dropout_rate` | `sd3` only else `None` | **renamed** |
| enable_scaled_pos_embed | GUI var `sd3_enable_scaled_pos_embed` | `sd3` only else `None` | **renamed** |
| logit_mean | | `sd3` only else `None` | |
| logit_std | | `sd3` only else `None` | |
| mode_scale | | `sd3` only else `None` | |
| pos_emb_random_crop_rate | | `sd3` only else `None` | |
| save_clip | | `sd3` only else `None` | |
| save_t5xxl | | `sd3` only else `None` | |
| t5_dropout_rate | GUI var `sd3_t5_dropout_rate` | `sd3` only else `None` | **renamed** |
| t5xxl_device | | `sd3` only else `None` | |
| t5xxl_dtype | | `sd3` only else `None` | |
| text_encoder_batch_size | GUI var `sd3_text_encoder_batch_size` | `sd3` only else `None` | **renamed** |
| weighting_scheme | | `sd3` only else `None` | |
| ae | *(composite)* | `lumina` (`lumina_ae`) else `flux1` (`ae`) else `None` | |
| t5xxl | *(composite `t5xxl_value`)* | `flux1` (`t5xxl`) else `sd3` (`sd3_t5xxl`) else `None` | |
| split_mode | | `flux1` only else `None` | |
| t5xxl_max_token_length | | `flux1` only else `None` | `int()` coerced |
| guidance_scale | | `flux1` only else `None` | `float()` coerced |
| mem_eff_save | | `flux1` only else `None` | |
| apply_t5_attn_mask | | `flux1` only else `None` | |
| cpu_offload_checkpointing | | `flux1` only else `None` | |
| blocks_to_swap | | `flux1`\|`sd3`\|`hunyuan_image`\|`anima`\|`lumina` else `None` | shared DiT-family field |
| single_blocks_to_swap | | `flux1` only else `None` | |
| double_blocks_to_swap | | `flux1` only else `None` | |
| show_timesteps | | `flux1`\|`sd3`\|`anima`\|`lumina` AND widget truthy, else `None` | |
| show_timesteps_resolution | | same gating as `show_timesteps` (double condition) | |
| text_encoder | GUI var `hunyuan_text_encoder` | `hunyuan_image` only else `None` | **renamed** |
| byt5 | GUI var `hunyuan_byt5` | `hunyuan_image` only else `None` | **renamed** |
| discrete_flow_shift | *(composite, 4-way, see §3)* | `lumina`>`anima`>`hunyuan_image`>`flux1` priority chain, else `None` | `float()` coerced; each arch has its own prefixed widget |
| model_prediction_type | *(composite, 3-way)* | `lumina`>`hunyuan_image`>`flux1` priority chain, else `None` | |
| timestep_sampling | *(composite, 4-way)* | `lumina`>`anima`>`hunyuan_image`>`flux1` priority chain, else `None` | |
| sigmoid_scale | *(composite, 3-way)* | `lumina`>`anima`>`hunyuan_image` priority chain, else `None` | `float()` coerced |
| attn_mode | *(composite)* | `anima` (if `anima_attn_mode != "torch"`) else `hunyuan_image` else `None` | |
| split_attn | *(composite)* | `anima` else `hunyuan_image` else `None` | |
| fp8_scaled | GUI var `hunyuan_fp8_scaled` | `hunyuan_image` only else `None` | **renamed** |
| fp8_vl | GUI var `hunyuan_fp8_vl` | `hunyuan_image` only else `None` | **renamed** |
| text_encoder_cpu | GUI var `hunyuan_text_encoder_cpu` | `hunyuan_image` only else `None` | **renamed** |
| vae_chunk_size | *(composite)* | `anima` (`anima_vae_chunk_size`, truthy) else `hunyuan_image` (`hunyuan_vae_chunk_size`, truthy) else `None` | `int()` coerced |
| gemma2 | GUI var `lumina_gemma2` | `lumina` only else `None` | **renamed** |
| gemma2_max_token_length | GUI var `lumina_gemma2_max_token_length` | `lumina` only (and truthy) else `None` | **renamed**; `int()` coerced |
| system_prompt | GUI var `lumina_system_prompt` | `lumina` only (and truthy) else `None` | **renamed** |
| use_flash_attn | GUI var `lumina_use_flash_attn` | `lumina` only else `None` | **renamed** |
| use_sage_attn | GUI var `lumina_use_sage_attn` | `lumina` only else `None` | **renamed** |
| qwen3 | GUI var `anima_qwen3` | `anima` only else `None` | **renamed** |
| llm_adapter_path | GUI var `anima_llm_adapter_path` | `anima` only (and truthy) else `None` | **renamed** |
| t5_tokenizer_path | GUI var `anima_t5_tokenizer_path` | `anima` only (and truthy) else `None` | **renamed** |
| qwen3_max_token_length | GUI var `anima_qwen3_max_token_length` | `anima` only else `None` | **renamed**; `int()` coerced |
| t5_max_token_length | GUI var `anima_t5_max_token_length` | `anima` only else `None` | **renamed**; `int()` coerced |
| vae_disable_cache | GUI var `anima_vae_disable_cache` | `anima` only else `None` | **renamed** |
| unsloth_offload_checkpointing | GUI var `anima_unsloth_offload_checkpointing` | `anima` only else `None` | **renamed** |
| qwen_image_vae_2d | GUI var `anima_qwen_image_vae_2d` | `anima` only else `None` | **renamed** |
| compile | GUI var `anima_compile` | `anima` only else `None` | **renamed**; mutually exclusive with `torch_compile` (enforced in GUI, not here) |
| torch_compile | GUI var `anima_torch_compile` | `anima` only else `None` | **renamed** |
| compile_backend | GUI var `anima_compile_backend` | `anima` AND `anima_compile` truthy else `None` | **renamed**; double-gated |
| compile_mode | GUI var `anima_compile_mode` | `anima` AND `anima_compile` truthy else `None` | **renamed**; double-gated |
| compile_dynamic | GUI var `anima_compile_dynamic` | `anima` AND `anima_compile` truthy AND value `!= "auto"` else `None` | **renamed**; triple-gated |
| compile_fullgraph | GUI var `anima_compile_fullgraph` | `anima` AND `anima_compile` truthy else `None` | **renamed**; double-gated |
| compile_cache_size_limit | GUI var `anima_compile_cache_size_limit` | `anima` AND `anima_compile` truthy AND value truthy else `None` | **renamed**; triple-gated; `int()` coerced |
| max_data_loader_n_workers | | universal | **added AFTER the falsy-drop filter** (line 2349) — unlike every other key, this one is immune to the `False`/`0`-in-list drop because it's inserted post-filter. `int()` coerced. |

Count check: 194 keys inside the dict literal (lines 1933–2339) + 1 key added after the filter
(`max_data_loader_n_workers`) = **195 total TOML keys** the LoRA tab can emit.

## 3. Derived / composite fields (not a direct 1:1 GUI-widget → TOML-key mapping)

These need explicit derivation functions in the new registry, not a plain `FieldSpec`:

1. **`network_module`** — chosen entirely from the `LoRA_type` dropdown value (12+ branches, lines 1628–1810),
   sometimes further conditioned on `sd3_checkbox` (`networks.lora` vs `networks.lora_sd3`).
2. **`network_args`** — assembled as a hand-built space-joined string from a different subset of ~25 widgets
   depending on `LoRA_type` (LyCORIS preset params, native LoHa/LoKr via `build_native_loha_lokr_network_args`,
   Flux1 block-index dims, LoRA+ ratios via `append_loraplus_network_args`, GGPO beta/sigma), then
   `.replace('"','').split()` into a list. This is the single largest derivation surface in the file — folds in:
   `LyCORIS_preset, conv_dim, conv_alpha, module_dropout, use_tucker, rank_dropout, rank_dropout_scale,
   train_norm, constrain, rescaled, unit, bypass_mode, dora_wd, use_scalar, factor, use_cp, decompose_both,
   train_on_input, down_lr_weight, mid_lr_weight, up_lr_weight, block_lr_zero_threshold, block_dims,
   block_alphas, conv_block_dims, conv_block_alphas, img_attn_dim, img_mlp_dim, img_mod_dim, single_dim,
   txt_attn_dim, txt_mlp_dim, txt_mod_dim, single_mod_dim, in_dims, train_double_block_indices,
   train_single_block_indices, train_blocks, split_qkv, train_t5xxl, enable_all_linear, loraplus_lr_ratio,
   loraplus_unet_lr_ratio, loraplus_text_encoder_lr_ratio, train_lora_ggpo, ggpo_beta, ggpo_sigma`. None of
   these 40+ widgets are individually TOML keys — they only exist inside the assembled `network_args` string.
3. **`cache_text_encoder_outputs` / `cache_text_encoder_outputs_to_disk`** — each is `True` only if the
   currently-active architecture's own per-arch checkbox pair (`sdxl_cache_text_encoder_outputs`,
   `flux1_cache_text_encoder_outputs[_to_disk]`, `sd3_cache_text_encoder_outputs[_to_disk]`,
   `hunyuan_image_cache_text_encoder_outputs[_to_disk]`, `anima_cache_text_encoder_outputs[_to_disk]`,
   `lumina_cache_text_encoder_outputs[_to_disk]`) is set; six near-duplicate widgets fold into one TOML key.
4. **`clip_l_value` → `clip_l`**, **`t5xxl_value` → `t5xxl`**, **`disable_mmap_load_safetensors_value`**,
   **`vae_value` → `vae`**, **`ae`** — each picks one of 2–3 per-architecture widgets based on which
   architecture checkbox is active (computed at lines 1911–1930, ahead of the dict literal).
5. **`discrete_flow_shift` / `model_prediction_type` / `timestep_sampling` / `sigmoid_scale` / `attn_mode` /
   `split_attn` / `vae_chunk_size`** — each is a nested nullish-coalescing chain across up to 4 per-arch
   widgets (e.g. `lumina_discrete_flow_shift` → `anima_discrete_flow_shift` → `hunyuan_discrete_flow_shift` →
   `discrete_flow_shift` (flux)), picked by architecture priority, lines 2212–2279.
6. **`network_train_unet_only` / `network_train_text_encoder_only`** — booleans derived by comparing
   `text_encoder_lr_float`/`unet_lr_float` to zero (plus a `hunyuan_image_checkbox` override that forces
   unet-only training), not user-set checkboxes.
7. **`text_encoder_lr`** — a 2-element list built from `text_encoder_lr` and `t5xxl_lr` widgets together
   (lines 1862–1876): `[]` if both zero, `[text_encoder_lr, t5xxl_lr]` if both set, `[text_encoder_lr,
   text_encoder_lr]` (duplicated) if only `text_encoder_lr` is set.
8. **`lr_warmup_steps`** — NOT the `lr_warmup_steps` widget's raw value. Two independent computations exist
   (lines 1444–1449 inside the `dataset_config` branch, and lines 1544–1554 in the general path) that both
   derive a step count from the `lr_warmup` (percentage) widget and `max_train_steps`. **Bug found**: the
   general-path formula at line 1552 (`lr_warmup_steps = lr_warmup / 100`) does NOT multiply by
   `max_train_steps` the way the `dataset_config`-branch formula at lines 1445–1447 does
   (`round(float(int(lr_warmup) * int(max_train_steps) / 100))`) — for non-dataset-config runs with
   `lr_warmup_steps` widget left at 0 and `lr_warmup` (percent) set, e.g. `lr_warmup=10`, the result is
   `lr_warmup_steps = 0.1` instead of ~10% of total steps. Flag to maintainer; do not silently replicate in v2
   — either fix or explicitly allowlist as an "old-GUI bug" per the wargame plan's Move 6 guidance.
9. **`max_train_steps` / `stop_text_encoder_training`** — recomputed from folder image counts × repeats ×
   epochs (when `dataset_config` is empty) or from `dataset_config` + percentage math (when set), not the raw
   widget values (lines 1431–1542).
10. **`sample_prompts`** — TOML value is `create_prompt_file(sample_prompts, output_dir)`'s return (a
    generated prompt file path/content), not the textbox value verbatim.
11. **`sdpa` / `xformers`** (TOML keys) — both derived from the single 3-way `xformers` radio widget
    (`"xformers"` / `"sdpa"` / `"none"`); exactly one of the two TOML keys is ever `True`.
12. **`train_inpainting`** — GUI value is overridden to `False` when the active architecture is
    `flux1`/`sd3`/`hunyuan_image`/`anima`/`lumina` (only SD1.x/SD2/SDXL support inpainting), and forcing it
    off also cascades to force `cache_latents`/`cache_latents_to_disk` off (lines 1601–1613).
13. **`wandb_run_name`** — falls back to `output_name` if the widget is left empty.
14. **Accelerate-launch-only fields, never written to TOML**: `num_cpu_threads_per_process, num_processes,
    num_machines, multi_gpu, gpu_ids, main_process_port, dynamo_mode, dynamo_use_fullgraph,
    dynamo_use_dynamic, extra_accelerate_launch_args` are consumed exclusively by
    `AccelerateLaunch.run_cmd(...)` (lines 1570–1584) to build the `accelerate launch` command-line flags.
    `dynamo_backend` and `mixed_precision` are the two fields that are dual-use — consumed by BOTH the
    accelerate CLI builder AND written into `config_toml_data`.
15. **GUI-only fields with no TOML key at all**: `model_list` (a convenience dropdown of known base-model
    URLs/paths for the source-model picker — never forwarded), `LoRA_type` (drives `network_module`/
    `network_args` derivation only, §3.1–2), `sdxl`/`flux1_checkbox`/`sd3_checkbox`/`hunyuan_image_checkbox`/
    `anima_checkbox`/`lumina_checkbox` themselves (architecture selectors, consumed for branching only — none
    of the six checkbox values is itself written to the TOML), and **`lowvram`** — present as a `train_model`
    parameter (line 1018) and still exposed as a GUI checkbox, but never referenced anywhere in
    `config_toml_data`; the inline comment at line 2014 states `lowvram was removed from sd-scripts; only
    --highvram remains`. This is a **dead/vestigial widget** — flag for removal or explicit `gui_only` no-op
    marking in the v2 registry rather than silent carry-forward.
16. **LyCORIS preset dropdown (`LyCORIS_preset`)** — feeds directly into the `network_args` string (§3.2) for
    every `LyCORIS/*` `LoRA_type` branch; it is not a trainer arg on its own, only a component of the
    assembled `network_args`.

## 4. Cross-check notes for the equivalence harness (Move 6)

- `parameters` (the JSON-saved config, distinct from `config_toml_data`) is patched post-hoc at lines
  1614–1624 to keep `train_inpainting`/`cache_latents`/`cache_latents_to_disk` in sync with the corrected
  (architecture-forced) values — i.e. the saved JSON config and the run TOML are NOT built from the same
  snapshot of locals(); JSON is `locals()` at function entry with 3 keys patched, TOML is built fresh ~300
  lines later after many more local reassignments (e.g. `lr_warmup_steps`, `stop_text_encoder_training`,
  `max_train_steps` are all recomputed between the two). A byte-for-byte "old GUI's JSON == old GUI's TOML"
  assumption would be wrong for any config that exercises these derivations.
- The final dict is sorted by key (`dict(sorted(...))`, line 2352) before being written — the v2 "sorted TOML"
  design in the wargame plan already matches this.
