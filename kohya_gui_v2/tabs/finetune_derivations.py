"""Pure derivation functions for Finetune fields that are not a direct 1:1
FieldSpec -> TOML key mapping (see kohya_gui_v2/reference/arch-matrix-finetune.md
section 4 for the source documentation of each derivation).

`derive(values, arch_key)` takes the raw widget-value dict (including
gui_only source widgets like `sdxl_no_half_vae`, `flux1_clip_l`) and returns
a dict of TOML-key -> value overrides to merge on top of the plain
FieldSpec values before calling `build_run_config`.

Simple "arch X only" or "AND <field> truthy" gates that don't require
composing multiple widgets are NOT reimplemented here -- FieldSpec.archs
(via for_selection) already hides/excludes fields per architecture. Note
finetune_tab.py calls build_run_config with zero_survives_false=True
(finetune_gui.py's own falsy-drop filter uses `value is False`, keeping
numeric 0 -- see config_io.py's build_run_config docstring), so fields the
old GUI explicitly guards with `!= 0 else None` need the explicit
ZERO_TO_NONE_FIELDS handling below; they are NOT dropped by default the way
they would be under the equality-based filter.

Architecture keys: base (fine_tune.py), sdxl, sd3, flux1, anima, lumina --
see finetune_fields.py's ARCHITECTURE_CHOICES.
"""

from kohya_gui.common_gui import resolve_lr_warmup_steps, resolve_max_train_epochs

NO_HALF_VAE_ARCHS = {"sdxl"}
TRAIN_INPAINTING_SUPPRESSED_ARCHS = {"sd3", "flux1", "anima", "lumina"}
TEXT_ENCODER_OUTPUTS_ARCHS = {"sdxl", "sd3", "flux1", "anima", "lumina"}
TEXT_ENCODER_OUTPUTS_TO_DISK_ARCHS = {"sd3", "flux1", "anima", "lumina"}
NO_CLIP_SKIP_ARCHS = {"anima", "lumina"}
NO_MAX_TOKEN_LENGTH_ARCHS = {"anima", "lumina"}
SHOW_TIMESTEPS_ARCHS = {"flux1", "sd3", "anima", "lumina"}

# Fields the old GUI explicitly guards with `!= 0 else None` (or `> 0 else
# None` for fused_optimizer_groups) INDEPENDENT of the blanket falsy-drop
# filter -- arch-matrix-finetune.md's per-key "None if == 0" notes.
ZERO_TO_NONE_FIELDS = (
    "adaptive_noise_scale",
    "clip_skip",
    "fused_optimizer_groups",
    "ip_noise_gamma",
    "max_timestep",
    "max_train_epochs",
    "min_snr_gamma",
    "min_timestep",
    "multires_noise_iterations",
    "noise_offset",
    "sample_every_n_epochs",
    "sample_every_n_steps",
    "save_every_n_epochs",
    "save_every_n_steps",
    "save_last_n_epochs",
    "save_last_n_epochs_state",
    "save_last_n_steps",
    "save_last_n_steps_state",
    "seed",
    "v_pred_like_loss",
    "vae_batch_size",
)


def _zero_to_none(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value == 0:
        return None
    return value


def derive(values: dict, arch_key: str) -> dict:
    out = {}

    # enable_bucket: hardcoded True in finetune_gui.py's config_toml_data --
    # not backed by any widget at all (arch-matrix-finetune.md #83).
    out["enable_bucket"] = True

    # Without a dataset_config, max_train_steps is never computed here: with
    # steps and epochs both 0, Epoch is sent as max_train_epochs so sd-scripts
    # counts the steps per epoch itself, buckets and flip_aug included (v1
    # #2965/#3636, reusing v1's helper). With a dataset_config the raw values
    # pass through.
    if not values.get("dataset_config"):
        out["max_train_epochs"] = resolve_max_train_epochs(
            values.get("max_train_steps"),
            values.get("max_train_epochs"),
            values.get("epoch"),
        )

    # lr_warmup_steps: absolute step count wins if > 0; else lr_warmup
    # (percent widget) is treated as a bare fraction, NOT multiplied by
    # max_train_steps (finetune_gui.py:1030-1042 -- flagged in the matrix as
    # a possible pre-existing quirk, ported faithfully, not "fixed" here).
    # v1's helper reads blank or unparsable text as 0 (GH #3455).
    out["lr_warmup_steps"] = resolve_lr_warmup_steps(
        values.get("lr_warmup"), values.get("lr_warmup_steps")
    )

    # train_inpainting: forced off for sd3/flux1/anima/lumina regardless of
    # the checkbox; when effectively True, also forces cache_latents and
    # cache_latents_to_disk to False.
    train_inpainting = bool(values.get("train_inpainting"))
    if arch_key in TRAIN_INPAINTING_SUPPRESSED_ARCHS:
        train_inpainting = False
    out["train_inpainting"] = train_inpainting or None
    if train_inpainting:
        out["cache_latents"] = False
        out["cache_latents_to_disk"] = False

    # cache_text_encoder_outputs(_to_disk): OR of the per-arch prefixed
    # widget. SDXL has no "to disk" variant.
    if arch_key in TEXT_ENCODER_OUTPUTS_ARCHS:
        source = values.get(f"{arch_key}_cache_text_encoder_outputs") or values.get(
            "cache_text_encoder_outputs"
        )
        out["cache_text_encoder_outputs"] = True if source else None
    else:
        out["cache_text_encoder_outputs"] = None

    if arch_key in TEXT_ENCODER_OUTPUTS_TO_DISK_ARCHS:
        source = values.get(
            f"{arch_key}_cache_text_encoder_outputs_to_disk"
        ) or values.get("cache_text_encoder_outputs_to_disk")
        out["cache_text_encoder_outputs_to_disk"] = True if source else None
    else:
        out["cache_text_encoder_outputs_to_disk"] = None

    # no_half_vae: sdxl-only composite.
    if arch_key in NO_HALF_VAE_ARCHS:
        out["no_half_vae"] = (
            True
            if values.get("sdxl_no_half_vae") or values.get("no_half_vae")
            else None
        )
    else:
        out["no_half_vae"] = None

    # in_json: v1 composes it from a metadata folder (`train_dir`) and a file
    # name chosen by use_latent_files. v2 has none of those three fields, only
    # the "Metadata JSON file" field, so what was typed there is the value.
    out["in_json"] = values.get("in_json") or None

    # xformers/sdpa: FieldSpecs are now the direct trainer-facing booleans
    # (two independent checkboxes), not a dropdown -- the one-time
    # string->boolean split from a legacy JSON's "xformers" dropdown value
    # happens in legacy_import.import_json, against the raw JSON dict, not
    # here. This function also runs on every do_train/do_save via
    # tab_builder.py's _build_values using the live (already-boolean)
    # checkbox values, so re-deriving from a "xformers"/"sdpa" string match
    # here would always fail and null both fields back out.

    # clip_l / t5xxl: per-arch duplicate widgets collapse to one TOML key.
    if arch_key == "flux1":
        out["clip_l"] = values.get("flux1_clip_l") or values.get("clip_l") or None
        out["t5xxl"] = values.get("flux1_t5xxl") or values.get("t5xxl") or None
    elif arch_key == "sd3":
        out["clip_l"] = values.get("clip_l") or None
        out["t5xxl"] = values.get("t5xxl") or None
    else:
        out["clip_l"] = None
        out["t5xxl"] = None

    # ae: lumina_ae if lumina, else flux1's ae widget if flux1, else None.
    if arch_key == "lumina":
        out["ae"] = values.get("lumina_ae") or values.get("ae") or None
    elif arch_key == "flux1":
        out["ae"] = values.get("ae") or None
    else:
        out["ae"] = None

    # fused_backward_pass: 3-way arch dispatch.
    if arch_key == "sd3":
        out["fused_backward_pass"] = bool(
            values.get("sd3_fused_backward_pass") or values.get("fused_backward_pass")
        )
    elif arch_key == "flux1":
        out["fused_backward_pass"] = bool(
            values.get("flux_fused_backward_pass") or values.get("fused_backward_pass")
        )
    else:
        out["fused_backward_pass"] = bool(values.get("fused_backward_pass"))

    # discrete_flow_shift: lumina/anima/flux1 3-way dispatch, float() cast
    # for the lumina/anima branches.
    if arch_key == "lumina":
        # A legacy 0 is a value (`a or b` would skip it); literal gets keep the
        # legacy-key extractor (_composite_source_keys_for) aware of both names.
        v = values.get("lumina_discrete_flow_shift")
        if v in (None, ""):
            v = values.get("discrete_flow_shift")
        out["discrete_flow_shift"] = float(v) if v not in (None, "") else None
    elif arch_key == "anima":
        # A legacy 0 is a value (`a or b` would skip it); literal gets keep the
        # legacy-key extractor (_composite_source_keys_for) aware of both names.
        v = values.get("anima_discrete_flow_shift")
        if v in (None, ""):
            v = values.get("discrete_flow_shift")
        out["discrete_flow_shift"] = float(v) if v not in (None, "") else None
    elif arch_key == "flux1":
        out["discrete_flow_shift"] = values.get("discrete_flow_shift")
    else:
        out["discrete_flow_shift"] = None

    # model_prediction_type: lumina/flux1 dispatch.
    if arch_key == "lumina":
        out["model_prediction_type"] = (
            values.get("lumina_model_prediction_type")
            or values.get("model_prediction_type")
            or None
        )
    elif arch_key == "flux1":
        out["model_prediction_type"] = values.get("model_prediction_type") or None
    else:
        out["model_prediction_type"] = None

    # timestep_sampling: lumina/anima/flux1 3-way dispatch.
    if arch_key == "lumina":
        out["timestep_sampling"] = (
            values.get("lumina_timestep_sampling")
            or values.get("timestep_sampling")
            or None
        )
    elif arch_key == "anima":
        out["timestep_sampling"] = (
            values.get("anima_timestep_sampling")
            or values.get("timestep_sampling")
            or None
        )
    elif arch_key == "flux1":
        out["timestep_sampling"] = values.get("timestep_sampling") or None
    else:
        out["timestep_sampling"] = None

    # sigmoid_scale: anima/lumina dispatch, float() cast.
    if arch_key == "lumina":
        # A legacy 0 is a value (`a or b` would skip it); literal gets keep the
        # legacy-key extractor (_composite_source_keys_for) aware of both names.
        v = values.get("lumina_sigmoid_scale")
        if v in (None, ""):
            v = values.get("sigmoid_scale")
        out["sigmoid_scale"] = float(v) if v not in (None, "") else None
    elif arch_key == "anima":
        # A legacy 0 is a value (`a or b` would skip it); literal gets keep the
        # legacy-key extractor (_composite_source_keys_for) aware of both names.
        v = values.get("anima_sigmoid_scale")
        if v in (None, ""):
            v = values.get("sigmoid_scale")
        out["sigmoid_scale"] = float(v) if v not in (None, "") else None
    else:
        out["sigmoid_scale"] = None

    # clip_skip / max_token_length: forced off for anima/lumina, which don't
    # use a CLIP text encoder the same way the other architectures do.
    if arch_key in NO_CLIP_SKIP_ARCHS:
        out["clip_skip"] = None
    if arch_key in NO_MAX_TOKEN_LENGTH_ARCHS:
        out["max_token_length"] = None

    # vae: v1 has the anima_vae widget, which keeps its text when another
    # architecture is picked; every other architecture, and v2, use the plain one.
    anima_vae = values.get("anima_vae") if arch_key == "anima" else None
    out["vae"] = anima_vae or values.get("vae") or None

    # show_timesteps_resolution depends on the sibling show_timesteps field,
    # not just its own gate/value (finetune_gui.py section 4).
    if arch_key not in SHOW_TIMESTEPS_ARCHS or not values.get("show_timesteps"):
        out["show_timesteps"] = None
        out["show_timesteps_resolution"] = None

    # attn_mode: always emitted for Anima (a blank widget means "torch").
    # anima_train.py has no None -> "torch" fallback and fails with
    # "Unsupported attention mode: None" (v1 84a63809, GH #3590).
    if arch_key == "anima":
        out["attn_mode"] = values.get("attn_mode") or "torch"

    # compile_backend/compile_mode/compile_dynamic/compile_fullgraph/
    # compile_cache_size_limit: anima-only, all gated on `compile` itself
    # being truthy; compile_dynamic is further suppressed at "auto".
    if arch_key == "anima":
        if not values.get("compile"):
            out["compile_backend"] = None
            out["compile_mode"] = None
            out["compile_dynamic"] = None
            out["compile_fullgraph"] = None
            out["compile_cache_size_limit"] = None
        elif values.get("compile_dynamic") == "auto":
            out["compile_dynamic"] = None

    # wandb_run_name falls back to output_name when empty.
    if not values.get("wandb_run_name"):
        out["wandb_run_name"] = values.get("output_name") or None

    # lr_scheduler_args / optimizer_args: left as the raw widget string here.
    # FieldSpec.to_toml/from_toml (_to_arg_list/_from_arg_list) own the
    # textbox<->list round-trip for both the run-config build and the
    # import_json/normalize_widget_value display path; duplicating the split
    # here double-applied it (a widget already showing "[]" from a prior
    # derive() pass would get re-split into ["[]"], crashing
    # optimizer.py's `key, value = arg.split("=")` -- see dreambooth
    # optimizer_args regression, 2026-07-12).

    # split_mode / train_blocks: no widgets at all for this tab -- always
    # None, never reach the TOML (arch-matrix-finetune.md lines 198-199).
    out["split_mode"] = None
    out["train_blocks"] = None

    # Explicit `!= 0 else None` guards independent of the blanket falsy
    # drop (see ZERO_TO_NONE_FIELDS docstring above).
    for name in ZERO_TO_NONE_FIELDS:
        current = out[name] if name in out else values.get(name)
        out[name] = _zero_to_none(current)

    return out
