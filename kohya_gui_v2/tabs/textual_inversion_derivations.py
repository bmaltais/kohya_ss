"""Pure derivation functions for Textual Inversion fields that are not a
direct 1:1 FieldSpec -> TOML key mapping (per wargame plan Move 5's
counter-move for derived/composite fields; see
kohya_gui_v2/reference/arch-matrix-textual_inversion.md section 3 for the source
documentation of each derivation).

`derive(values, arch_key)` takes the raw widget-value dict and returns a
dict of TOML-key -> value overrides to merge on top of the plain FieldSpec
values before calling `build_run_config`.

Architecture keys: sd_v1v2 (train_textual_inversion.py), sdxl
(sdxl_train_textual_inversion.py) -- see textual_inversion_fields.py's
ARCHITECTURE_CHOICES. Both `no_half_vae`/`disable_mmap_load_safetensors`
are "soft" sdxl-only per the matrix (emitted for both archs but only
meaningful under sdxl; the falsy-drop already hides them for sd_v1v2 since
the source widgets default to off there) -- no extra gating code needed.
"""

from kohya_gui.common_gui import resolve_max_train_epochs


def derive(values: dict, arch_key: str) -> dict:
    out = {}

    # Without a dataset_config, max_train_steps is never computed here: with
    # steps and epochs both 0, Epoch is sent as max_train_epochs so sd-scripts
    # counts the steps per epoch itself, buckets included (v1 #2965/#3636,
    # reusing v1's helper). With a dataset_config the raw values pass through.
    if not values.get("dataset_config"):
        out["max_train_epochs"] = resolve_max_train_epochs(
            values.get("max_train_steps"),
            values.get("max_train_epochs"),
            values.get("epoch"),
        )

    # lr_warmup_steps: absolute step count wins if > 0; else lr_warmup
    # (percent widget) is treated as a bare fraction, not multiplied by
    # max_train_steps (textual_inversion_gui.py:699-708).
    raw_lr_warmup_steps = values.get("lr_warmup_steps") or 0
    lr_warmup_pct = values.get("lr_warmup") or 0
    if raw_lr_warmup_steps and float(raw_lr_warmup_steps) > 0:
        out["lr_warmup_steps"] = int(raw_lr_warmup_steps)
    elif lr_warmup_pct:
        out["lr_warmup_steps"] = float(lr_warmup_pct) / 100
    else:
        out["lr_warmup_steps"] = 0

    # lr_scheduler_num_cycles falls back to epoch when the widget is blank.
    raw_cycles = values.get("lr_scheduler_num_cycles")
    if raw_cycles in (None, ""):
        epoch = values.get("epoch")
        if epoch not in (None, ""):
            out["lr_scheduler_num_cycles"] = int(epoch)

    # no_half_vae: GUI param name is sdxl_no_half_vae (TOML key renamed),
    # passed through unconditionally regardless of the sdxl checkbox
    # (textual_inversion_gui.py:831 -- "no_half_vae": sdxl_no_half_vae,
    # no `if sdxl` guard in the actual code despite being "sdxl-only (soft)"
    # per arch-matrix-textual_inversion.md).
    out["no_half_vae"] = values.get("sdxl_no_half_vae")

    # xformers/sdpa: FieldSpecs are now the direct trainer-facing booleans
    # (two independent checkboxes), not a dropdown -- the one-time
    # string->boolean split from a legacy JSON's "xformers" dropdown value
    # happens in legacy_import.import_json, against the raw JSON dict, not
    # here. This function also runs on every do_train/do_save via
    # tab_builder.py's _build_values using the live (already-boolean)
    # checkbox values, so re-deriving from a "xformers"/"sdpa" string match
    # here would always fail and null both fields back out.

    # template dropdown ("caption" / "object template" / "style template")
    # -> use_object_template/use_style_template mutually exclusive booleans.
    template_choice = values.get("template")
    out["use_object_template"] = True if template_choice == "object template" else None
    out["use_style_template"] = True if template_choice == "style template" else None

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

    # sample_prompts: raw textbox content written to a prompt file under
    # output_dir; the TOML value is the file path, not the raw text.
    sample_prompts = values.get("sample_prompts")
    output_dir = values.get("output_dir")
    if sample_prompts and output_dir:
        from kohya_gui.class_sample_images import create_prompt_file

        out["sample_prompts"] = create_prompt_file(sample_prompts, output_dir)

    # stop_text_encoder_training_pct never reaches the TOML for this tab --
    # neither trainer script accepts it (arch-matrix-textual_inversion.md
    # section 3).
    out["stop_text_encoder_training_pct"] = None

    return out
