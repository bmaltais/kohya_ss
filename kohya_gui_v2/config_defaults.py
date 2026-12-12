"""v1's config.toml defaults for the v2 form.

v1 fills its widgets from `config.toml` with `config.get("section.name", x)`.
v2 reads the same file with the same keys, so a user's file carries over:
`config_defaults` turns the keys a tab's v1 counterpart reads into v1 GUI
parameters, and `legacy_import.import_legacy` (the importer of v1's JSON
presets, which already maps names and converts values) turns those into v2
field values. Nothing else maps v1 names to v2 fields.

Per architecture. v1 keeps one section per architecture (`[flux1]`, `[anima]`,
...) and shows them all at once; v2 has one field for all of them and the
form's architecture picks the section. The default architecture's values are
the form's at start; the others are table rows applied when the architecture
is picked, as for `ready_defaults.ARCH_DEFAULTS` (so a value the person has
changed since is kept, see `tab_builder.input_set_updates`).

A key that is not valid for its field (a wrong type, a choice the dropdown does
not offer, a number out of range) gets one log warning naming the key, and the
field keeps its default. Specs are never changed: Save drops values equal to
the spec default and Open fills absent keys from it, so a saved file means the
same thing whatever config.toml says.

`tests/test_v2_config_defaults.py` builds v1's tabs with a recording config and
fails when v1 reads a key this module neither carries nor lists in `NOT_CARRIED`.
"""

from dataclasses import dataclass, field
from functools import lru_cache

from kohya_gui.custom_logging import setup_logging

from .fields import Widget
from .legacy_import import (
    REGISTRIES,
    derived_sources,
    direct_field,
    import_legacy,
)

log = setup_logging()

_SECTION_KEYS = {
    "accelerate_launch": (
        "dynamo_backend dynamo_mode dynamo_use_dynamic dynamo_use_fullgraph "
        "extra_accelerate_launch_args gpu_ids main_process_port mixed_precision "
        "multi_gpu num_cpu_threads_per_process num_machines num_processes "
    ),
    "advanced": (
        "adaptive_noise_scale additional_parameters blocks_to_swap "
        "bucket_no_upscale bucket_reso_steps caption_dropout_every_n_epochs "
        "caption_dropout_rate clip_skip color_aug debiased_estimation_loss "
        "fp8_base fp8_base_unet full_bf16 full_fp16 gradient_accumulation_steps "
        "gradient_checkpointing highvram huber_c huber_scale huber_schedule "
        "ip_noise_gamma ip_noise_gamma_random_strength keep_tokens log_config "
        "log_tracker_name loss_type lowvram masked_loss max_data_loader_n_workers "
        "max_timestep max_token_length mem_eff_attn min_snr_gamma min_timestep "
        "multires_noise_discount multires_noise_iterations no_token_padding "
        "noise_offset noise_offset_random_strength noise_offset_type "
        "persistent_data_loader_workers prior_loss_weight random_crop "
        "save_every_n_steps save_last_n_epochs save_last_n_epochs_state "
        "save_last_n_steps save_last_n_steps_state save_state "
        "save_state_on_train_end scale_v_pred_loss_like_noise_pred show_timesteps "
        "show_timesteps_resolution shuffle_caption skip_cache_check state_dir "
        "v_pred_like_loss vae_batch_size vae_dir wandb_api_key wandb_run_name "
        "weighted_captions xformers zero_terminal_snr "
    ),
    "anima": (
        "attn_mode cache_text_encoder_outputs cache_text_encoder_outputs_to_disk "
        "compile compile_backend compile_cache_size_limit compile_dynamic "
        "compile_fullgraph compile_mode discrete_flow_shift llm_adapter_path "
        "qwen3 qwen3_max_token_length qwen_image_vae_2d sigmoid_scale split_attn "
        "t5_max_token_length t5_tokenizer_path timestep_sampling torch_compile "
        "unsloth_offload_checkpointing vae vae_chunk_size vae_disable_cache "
    ),
    "anima_lllite": (
        "cache_latents cache_latents_to_disk caption_extension cond_emb_dim "
        "conditioning_data_dir enable_bucket gradient_accumulation_steps "
        "lllite_cond_dim lllite_cond_in_channels lllite_cond_resblocks "
        "lllite_dropout lllite_inpaint_masked_input lllite_mlp_dim "
        "lllite_multiplier lllite_target_layers lllite_use_aspp max_bucket_reso "
        "max_train_epochs max_train_steps min_bucket_reso network_weights "
        "resolution seed show_timesteps show_timesteps_resolution "
        "train_batch_size "
    ),
    "basic": (
        "cache_latents cache_latents_to_disk enable_bucket epoch learning_rate "
        "learning_rate_te learning_rate_te1 learning_rate_te2 lr_scheduler "
        "lr_scheduler_args lr_scheduler_num_cycles lr_scheduler_power "
        "lr_scheduler_type lr_warmup lr_warmup_steps max_bucket_reso "
        "max_resolution max_train_epochs max_train_steps min_bucket_reso "
        "optimizer optimizer_args save_every_n_epochs seed "
        "stop_text_encoder_training train_batch_size train_inpainting "
    ),
    "flux1": (
        "ae apply_t5_attn_mask blockwise_fused_optimizers "
        "cache_text_encoder_outputs cache_text_encoder_outputs_to_disk clip_l "
        "cpu_offload_checkpointing discrete_flow_shift double_blocks_to_swap "
        "enable_all_linear fused_backward_pass guidance_scale img_attn_dim "
        "img_mlp_dim img_mod_dim in_dims mem_eff_save model_type "
        "single_blocks_to_swap single_dim single_mod_dim split_mode split_qkv "
        "t5xxl t5xxl_max_token_length timestep_sampling train_blocks "
        "train_double_block_indices train_single_block_indices train_t5xxl "
        "txt_attn_dim txt_mlp_dim txt_mod_dim "
    ),
    "folders": ("logging_dir output_dir reg_data_dir "),
    "huggingface": (
        "async_upload path_in_repo repo_id repo_type repo_visibility "
        "resume_from_huggingface save_state_to_huggingface token "
    ),
    "hunyuan_image": (
        "attn_mode byt5 cache_text_encoder_outputs "
        "cache_text_encoder_outputs_to_disk discrete_flow_shift fp8_scaled fp8_vl "
        "model_prediction_type sigmoid_scale split_attn text_encoder "
        "text_encoder_cpu timestep_sampling vae vae_chunk_size "
    ),
    "leco": ("leco_denoise_guidance_scale max_denoising_steps prompts_file "),
    "lumina": (
        "ae cache_text_encoder_outputs cache_text_encoder_outputs_to_disk "
        "discrete_flow_shift gemma2 gemma2_max_token_length model_prediction_type "
        "sigmoid_scale system_prompt timestep_sampling use_flash_attn "
        "use_sage_attn "
    ),
    "metadata": ("author description license tags title "),
    "model": (
        "dataset_config models_dir no_metadata output_dir output_name "
        "pretrained_model_name_or_path save_model_as save_precision "
        "train_data_dir training_comment v2 v_parameterization "
    ),
    "network": (
        "dim_from_weights network_alpha network_args network_dim network_dropout "
        "network_module network_weights "
    ),
    "samples": (
        "sample_every_n_epochs sample_every_n_steps sample_prompts sample_sampler "
    ),
    "save": (
        "log_config log_tracker_config log_tracker_name log_with logging_dir "
        "resume save_every_n_epochs save_every_n_steps save_last_n_steps "
        "save_last_n_steps_state save_state save_state_on_train_end wandb_api_key "
        "wandb_run_name "
    ),
    "sd3": (
        "cache_text_encoder_outputs cache_text_encoder_outputs_to_disk clip_g "
        "clip_g_dropout_rate clip_l clip_l_dropout_rate "
        "disable_mmap_load_safetensors enable_scaled_pos_embed "
        "fused_backward_pass logit_mean logit_std mode_scale "
        "pos_emb_random_crop_rate save_clip save_t5xxl t5_dropout_rate t5xxl "
        "t5xxl_device t5xxl_dtype text_encoder_batch_size weighting_scheme "
    ),
    "sdxl": (
        "disable_mmap_load_safetensors fused_backward_pass fused_optimizer_groups "
        "sdxl_cache_text_encoder_outputs sdxl_no_half_vae "
    ),
    "training": (
        "gradient_accumulation_steps learning_rate lr_scheduler lr_scheduler_args "
        "lr_scheduler_num_cycles lr_scheduler_power lr_warmup_steps max_grad_norm "
        "max_train_steps optimizer optimizer_args seed unet_lr "
    ),
}

# The sections each v1 tab reads.
_SHARED = (
    "accelerate_launch advanced basic folders huggingface metadata model samples sdxl"
)
_TAB_SECTIONS = {
    "lora": f"{_SHARED} sd3 flux1 anima lumina hunyuan_image",
    "dreambooth": f"{_SHARED} sd3 flux1",
    "finetune": f"{_SHARED} sd3 flux1 anima lumina",
    "textual_inversion": _SHARED,
    "leco": "accelerate_launch advanced leco model network save training",
    "anima_lllite": "accelerate_launch advanced anima anima_lllite model save training",
}
# Sections a v1 tab reads in part: only these keys, or all but these.
_ONLY = {
    ("leco", "advanced"): (
        "clip_skip full_bf16 full_fp16 gradient_checkpointing mem_eff_attn "
        "min_snr_gamma noise_offset xformers zero_terminal_snr"
    ),
    ("anima_lllite", "advanced"): "full_bf16 full_fp16 gradient_checkpointing",
}
_MODEL_OWN = (
    "no_metadata output_dir pretrained_model_name_or_path v2 v_parameterization"
)
_EXCEPT = {
    ("lora", "advanced"): "no_token_padding zero_terminal_snr",
    ("dreambooth", "advanced"): "zero_terminal_snr",
    ("finetune", "advanced"): "zero_terminal_snr",
    ("textual_inversion", "advanced"): "zero_terminal_snr",
    ("lora", "model"): _MODEL_OWN,
    ("dreambooth", "model"): _MODEL_OWN,
    ("finetune", "model"): _MODEL_OWN,
    ("textual_inversion", "model"): _MODEL_OWN,
    ("textual_inversion", "basic"): "train_inpainting",
    ("leco", "model"): "dataset_config train_data_dir",
    ("leco", "save"): "save_every_n_epochs",
    ("anima_lllite", "model"): "v2 v_parameterization",
    ("anima_lllite", "training"): (
        "gradient_accumulation_steps max_train_steps seed unet_lr"
    ),
}

# The fields a converted key may fill. v2 works out every other derived setting
# (W&B run name from the output name, train_text_encoder from the learning
# rates...) when the run starts, from what the form then shows.
_CONVERTED_FIELDS = frozenset(
    {"xformers", "sdpa", "max_train_epochs", "lr_warmup_steps"}
)

# v1's CrossAttention dropdown: v2's xformers and sdpa boxes.
XFORMERS_CHOICES = ("none", "sdpa", "xformers")

_PARAMS = {
    "advanced.state_dir": "resume",
    "advanced.vae_dir": "vae",
    "huggingface.path_in_repo": "huggingface_path_in_repo",
    "huggingface.repo_id": "huggingface_repo_id",
    "huggingface.repo_type": "huggingface_repo_type",
    "huggingface.repo_visibility": "huggingface_repo_visibility",
    "huggingface.token": "huggingface_token",
    "log_tracker_config_dir": "log_tracker_config",
    "metadata.author": "metadata_author",
    "metadata.description": "metadata_description",
    "metadata.license": "metadata_license",
    "metadata.tags": "metadata_tags",
    "metadata.title": "metadata_title",
    "model.models_dir": "pretrained_model_name_or_path",
}

# v1's flat key (no section) that fills a setting, on the tabs with [advanced]'s
# logging fields.
_FLAT_KEYS = {
    tab: ("log_tracker_config_dir",)
    for tab in ("lora", "dreambooth", "finetune", "textual_inversion")
}

# v1 keeps a section per architecture. The architecture a section belongs to,
# per tab where the tab's own architecture is named otherwise.
SECTION_ARCH = {
    "sdxl": "sdxl",
    "sd3": "sd3",
    "flux1": "flux1",
    "anima": "anima",
    "lumina": "lumina",
    "hunyuan_image": "hunyuan_image",
}
TAB_SECTION_ARCH = {"anima_lllite": {"anima": "anima_lllite"}}

# Where a tab names a parameter differently from `_PARAMS`.
TAB_PARAMS = {
    "finetune": {
        "model.train_data_dir": "image_folder",
    },
}

# What is not carried over, and why: (tabs, keys, reason). "*" is every tab.
# The test requires every key v1 reads to be carried or to be here, and every
# row here to be a key v1 reads. v1 also fills Flux's model_prediction_type
# from `flux1.timestep_sampling` (a copy-paste in v1 with other choices); v2
# reads the key for timestep_sampling only.
_NO_FIELD = "v2 has no field for it"
_LISTING = "v1 only lists folders with it; v2's folder fields are plain text"
_ROWS = [
    ("*", ["output_dir", "logging_dir", "reg_data_dir", "train_data_dir"], _LISTING),
    ("*", ["config_dir", "advanced.log_tracker_config_dir"], _LISTING),
    (
        "*",
        [
            "dataset_preparation.class_prompt",
            "dataset_preparation.images_folder",
            "dataset_preparation.instance_prompt",
            "dataset_preparation.reg_images_folder",
            "dataset_preparation.util_regularization_images_repeat_input",
            "dataset_preparation.util_training_images_repeat_input",
        ],
        "the Dataset Preparation section reads them itself (aids.py)",
    ),
    (
        "*",
        ["advanced.additional_parameters"],
        "v2 has no extra-arguments field: use the form's own fields",
    ),
    (
        "*",
        ["advanced.noise_offset_type"],
        "v2 has no Original/Multires switch: each option is a field, used when set",
    ),
    (
        "*",
        ["huggingface.resume_from_huggingface"],
        "v1's text is v2's `resume` field plus its Resume from Hugging Face box",
    ),
    ("*", ["model.sdxl"], "pick the architecture in v2's Architecture dropdown"),
    (
        ["leco", "anima_lllite"],
        ["model.models_dir"],
        "these v1 tabs only list folders with it; the other tabs show it as the model",
    ),
    (
        ["finetune"],
        ["folders.reg_data_dir"],
        "v1 puts the metadata file in it; v2's Prepare metadata has its own path",
    ),
    (["lora"], ["advanced.lowvram", "basic.stop_text_encoder_training"], _NO_FIELD),
    (
        ["lora"],
        ["flux1.double_blocks_to_swap", "flux1.single_blocks_to_swap"],
        _NO_FIELD,
    ),
    (["lora"], ["flux1.mem_eff_save"], _NO_FIELD),
    (
        ["textual_inversion"],
        ["basic.stop_text_encoder_training"],
        "v1 does not send it to the trainer for this tab",
    ),
    (
        ["textual_inversion"],
        [
            "advanced.caption_dropout_every_n_epochs",
            "advanced.caption_dropout_rate",
            "advanced.no_token_padding",
        ],
        _NO_FIELD,
    ),
    (["leco", "anima_lllite"], ["accelerate_launch.dynamo_backend"], _NO_FIELD),
    (["anima_lllite"], ["model.no_metadata", "model.training_comment"], _NO_FIELD),
]
_TABS = ("lora", "dreambooth", "finetune", "textual_inversion", "leco", "anima_lllite")
NOT_CARRIED = {
    (tab, key): reason
    for tabs, keys, reason in _ROWS
    for tab in (_TABS if tabs == "*" else tabs)
    for key in keys
}


_MISSING = object()


@dataclass
class ConfigDefaults:
    """What config.toml sets in one v2 tab."""

    # field name -> value, for the form's default architecture.
    initial: dict = field(default_factory=dict)
    # The architecture field's `on_input_set` table, config.toml's sections added.
    arch_sets: dict | None = None


@lru_cache(maxsize=None)
def _tab_keys(training_type: str) -> dict:
    """{config key: v1 GUI parameter} the tab reads."""
    keys = {key: key for key in _FLAT_KEYS.get(training_type, ())}
    for section in _TAB_SECTIONS[training_type].split():
        names = _ONLY.get((training_type, section), _SECTION_KEYS[section]).split()
        skipped = _EXCEPT.get((training_type, section), "").split()
        keys.update({f"{section}.{n}": n for n in names if n not in skipped})
    renamed = {**_PARAMS, **TAB_PARAMS.get(training_type, {})}
    return {
        key: renamed.get(key, param)
        for key, param in keys.items()
        if (training_type, key) not in NOT_CARRIED
    }


def key_arch(training_type: str, key: str) -> str | None:
    """The architecture whose section `key` is in, None for a shared key."""
    section = key.partition(".")[0] if "." in key else ""
    tab_map = TAB_SECTION_ARCH.get(training_type, SECTION_ARCH)
    return tab_map.get(section)


def _read(config, training_type: str, arch_key: str, warned: set) -> dict:
    """{field: value} config.toml sets for `arch_key`: the shared keys and the
    architecture's own section, converted by the v1 preset importer."""
    legacy, key_of = {}, {}
    for key, param in _tab_keys(training_type).items():
        if key_arch(training_type, key) not in (None, arch_key):
            continue
        value = config.get(key, _MISSING)
        if value is _MISSING:
            continue
        name = direct_field(training_type, arch_key, param)
        if param == "xformers":
            fits = value in XFORMERS_CHOICES
        else:
            fits = name is None or REGISTRIES[training_type][name].accepts(value)
        if not fits:
            _warn(key, warned)
            continue
        legacy[param] = value
        key_of[param] = key

    registry = REGISTRIES[training_type]
    values = {}
    for param, value in legacy.items():
        name = direct_field(training_type, arch_key, param)
        if name is not None and name not in _CONVERTED_FIELDS:
            values[name] = registry[name].normalize_widget_value(value)

    result = _import(legacy, key_of, training_type, arch_key, warned)
    for name in result.supplied_keys & _CONVERTED_FIELDS:
        value = result.values[name]
        if value is None and registry[name].widget is Widget.CHECKBOX:
            value = False  # v1's "off" (xformers = "none", say)
        if value is None:
            continue  # not applicable to this architecture
        if registry[name].accepts(value):
            values[name] = value
        else:
            for param in derived_sources(name) & set(legacy):
                _warn(key_of[param], warned)
    return values


def _import(legacy, key_of, training_type, arch_key, warned):
    try:
        return import_legacy(legacy, training_type, arch_key)
    except Exception:  # a value the importer cannot convert: find which
        good = {}
        for param, value in legacy.items():
            try:
                import_legacy({**good, param: value}, training_type, arch_key)
                good[param] = value
            except Exception:
                _warn(key_of[param], warned)
        return import_legacy(good, training_type, arch_key)


def _warn(key: str, warned: set) -> None:
    # Never the value: it can be a token typed the wrong way.
    if key not in warned:
        warned.add(key)
        log.warning(
            "config.toml: the value of %s does not fit its field; "
            "using the default.",
            key,
        )


def config_defaults(
    config, training_type: str, arch_choices: list, default_arch: str
) -> ConfigDefaults:
    """The values config.toml gives the `training_type` tab, as v2 fields."""
    registry = REGISTRIES[training_type]
    built_in = registry["architecture"].on_input_set
    if config is None or not hasattr(config, "get"):
        return ConfigDefaults(arch_sets=built_in)
    warned: set = set()
    own = {
        arch
        for key in _tab_keys(training_type)
        if (arch := key_arch(training_type, key)) in arch_choices
        and config.get(key, _MISSING) is not _MISSING
    }
    results = {
        arch: _read(config, training_type, arch, warned)
        for arch in own | {default_arch}
    }
    initial = results[default_arch]
    sets = {arch: dict((built_in or {}).get(arch, {})) for arch in arch_choices}
    for name in {n for r in results.values() for n in r}:
        from_file = {a: results.get(a, initial).get(name) for a in arch_choices}
        if len({repr(v) for v in from_file.values()}) == 1:
            continue  # the same everywhere: a switch has nothing to set
        # config.toml wins over the built-in table, that one over the spec.
        for arch, value in from_file.items():
            if value is not None:
                sets[arch][name] = value
            else:
                sets[arch].setdefault(name, registry[name].default)
    return ConfigDefaults(initial, sets if any(sets.values()) else None)
