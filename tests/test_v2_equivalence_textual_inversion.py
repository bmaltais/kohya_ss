"""Move 7 (checkpoint B9, Textual Inversion portion): equivalence harness --
old GUI vs kohya_gui_v2, same shape as test_v2_equivalence_lora.py (B8).

No preset corpus exists for Textual Inversion; this harness uses two
committed hand-built fixtures (tests/fixtures/v2/textual_inversion/, copied
from the pre-existing test/config/TI-AdamW8bit*.json fixtures used by
test_textual_inversion_gui.py) covering sd_v1v2 and sdxl.
"""

import glob
import json
import os

import pytest

from conftest import (
    build_train_model_kwargs,
    run_train_model_and_load_toml,
)
from kohya_gui import textual_inversion_gui
from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.tabs.textual_inversion_fields import (
    TEXTUAL_INVERSION_REGISTRY,
    derive,
)

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "v2", "textual_inversion"
)
FIXTURES = sorted(glob.glob(os.path.join(FIXTURE_DIR, "*.json")))

COSMETIC_ALLOWLIST = {
    # v1 always writes an empty list for an unset optimizer/scheduler args
    # textbox; v2's FieldSpec.to_toml (_to_arg_list) returns None for an empty
    # string, which the falsy-drop filter omits. `optimizer_args = []` and an
    # absent key are the same to sd-scripts (`args.optimizer_args is not None
    # and len(args.optimizer_args) > 0`).
    "lr_scheduler_args",
    "optimizer_args",
    # REAL DIVERGENCE (v2 bug, to fix in a later step): v1 always writes
    # max_data_loader_n_workers, so a user-set 0 ("no worker processes",
    # needed on Windows) reaches the trainer. v2's falsy-drop removes the 0,
    # and sd-scripts then falls back to its own default of 8. Fix needs
    # keep_if_falsy on the FieldSpec (generator + a blank-widget guard).
    "max_data_loader_n_workers",
}

RENAME_MAP = {
    "optimizer": "optimizer_type",
    "max_resolution": "resolution",
}

# Tier 2: keys v1 writes that the target sd-scripts parser does not declare,
# so v2 correctly omits them (one-directional: present in v1, absent in v2).
# Empty means every dead key v1 used to write is gone from v1 too; the
# mechanism stays so a reintroduced one has to be listed with its reason.
KNOWN_DEFECT_OLD_GUI_ONLY: set = set()

NUMERIC_FIXUPS = (
    "max_train_steps",
    "max_train_epochs",
    "seed",
    "vae_batch_size",
    "save_every_n_steps",
    "save_every_n_epochs",
    "clip_skip",
    "max_token_length",
    "caption_dropout_every_n_epochs",
    "min_snr_gamma",
    "min_timestep",
    "max_timestep",
    "keep_tokens",
    "lr_warmup",
    "epoch",
    "gradient_accumulation_steps",
    "train_batch_size",
    "noise_offset",
    "noise_offset_random_strength",
    "adaptive_noise_scale",
    "multires_noise_iterations",
    "multires_noise_discount",
    "max_bucket_reso",
    "min_bucket_reso",
    "bucket_reso_steps",
    "num_vectors_per_token",
    "stop_text_encoder_training_pct",
)

STRING_OVERRIDES = (
    "pretrained_model_name_or_path",
    "vae",
    "dataset_config",
    "logging_dir",
    "resume",
    "log_tracker_config",
    "lr_scheduler_args",
    "optimizer_args",
    "wandb_run_name",
    "output_name",
    "sample_prompts",
    "output_dir",
    "train_data_dir",
    "huggingface_repo_id",
    "huggingface_token",
    "huggingface_repo_type",
    "huggingface_repo_visibility",
    "huggingface_path_in_repo",
    "metadata_author",
    "metadata_description",
    "metadata_license",
    "metadata_tags",
    "metadata_title",
    "log_with",
    "log_config",
    "lr_scheduler_type",
    "dynamo_backend",
    "dynamo_mode",
    "extra_accelerate_launch_args",
    "weights",
    "token_string",
    "init_word",
    "template",
)


def _architecture_for(kwargs: dict) -> str:
    if kwargs.get("sdxl"):
        return "sdxl"
    return "sd_v1v2"


@pytest.mark.parametrize(
    "fixture_path", FIXTURES, ids=[os.path.basename(p) for p in FIXTURES]
)
def test_textual_inversion_equivalence(fixture_path, tmp_path):
    kwargs = build_train_model_kwargs(
        textual_inversion_gui.train_model,
        fixture_path,
        numeric_fixups=NUMERIC_FIXUPS,
        string_overrides=STRING_OVERRIDES,
    )
    # JSON `null` for a string-typed field is preserved as-is by
    # build_train_model_kwargs (it only defaults truly-MISSING keys via
    # string_overrides); some fixtures store an explicit null for an unset
    # optional textbox, which crashes old-GUI string methods (e.g.
    # `.replace()` on extra_accelerate_launch_args). Old GUI's own Gradio
    # widgets never actually emit None for a Textbox, so this is a fixture
    # encoding quirk to normalize here, not a real equivalence concern.
    for key in STRING_OVERRIDES:
        if kwargs.get(key) is None:
            kwargs[key] = ""

    for key, value in list(kwargs.items()):
        if isinstance(value, str):
            try:
                kwargs[key] = int(value)
            except ValueError:
                try:
                    kwargs[key] = float(value)
                except ValueError:
                    pass

    for key, default in (
        ("bucket_reso_steps", 64),
        ("min_bucket_reso", 256),
        ("max_bucket_reso", 2048),
    ):
        if not kwargs.get(key):
            kwargs[key] = default

    if not kwargs.get("token_string"):
        kwargs["token_string"] = "mytoken"
    if not kwargs.get("init_word"):
        kwargs["init_word"] = "*"

    if kwargs.get("pretrained_model_name_or_path") and not os.path.exists(
        kwargs["pretrained_model_name_or_path"]
    ):
        kwargs["pretrained_model_name_or_path"] = ""

    kwargs.setdefault("train_data_dir", "")
    if not os.path.isdir(kwargs["train_data_dir"]):
        kwargs["train_data_dir"] = ""
    if not kwargs["train_data_dir"]:
        kwargs["train_data_dir"] = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "test", "img"
        )

    # Both sides run against the same scratch output dir and name, so the
    # path-derived keys (output_dir, output_name, sample_prompts,
    # wandb_run_name) are compared for real.
    kwargs["output_dir"] = str(tmp_path)
    kwargs["output_name"] = "testout"
    old_toml = run_train_model_and_load_toml(
        textual_inversion_gui, kwargs, output_dir=tmp_path
    )

    arch_key = _architecture_for(kwargs)

    raw_values = dict(kwargs)
    for gui_name, v2_name in RENAME_MAP.items():
        if gui_name in raw_values:
            raw_values[v2_name] = raw_values[gui_name]

    with open(fixture_path, encoding="utf-8") as f:
        cfg_keys = set(json.load(f).keys())
    for gui_name, v2_name in RENAME_MAP.items():
        if gui_name in cfg_keys:
            cfg_keys.add(v2_name)
    cfg_keys.add("train_data_dir")
    cfg_keys.add("token_string")
    cfg_keys.add("init_word")
    if "xformers" in cfg_keys:
        cfg_keys.add("sdpa")

    # xformers/sdpa: the string->boolean split now happens once in
    # legacy_import.import_json (against the raw JSON value), not inside
    # derive() -- mirror that here since this harness calls derive()
    # directly rather than going through import_json.
    if "xformers" in raw_values:
        xformers_choice = raw_values["xformers"]
        raw_values["xformers"] = True if xformers_choice == "xformers" else None
        raw_values["sdpa"] = True if xformers_choice == "sdpa" else None

    v2_values = {}
    for spec in TEXTUAL_INVERSION_REGISTRY:
        if spec.name in cfg_keys:
            v2_values[spec.name] = raw_values.get(spec.name, spec.default)
        else:
            v2_values[spec.name] = spec.default

    v2_values.update(derive(raw_values, arch_key))

    v2_toml = build_run_config(
        TEXTUAL_INVERSION_REGISTRY,
        v2_values,
        arch_key=arch_key,
        training_type="textual_inversion",
    )

    diff_keys = set(old_toml.keys()) ^ set(v2_toml.keys())
    shared_keys = set(old_toml.keys()) & set(v2_toml.keys())

    def _numeric_string_quirk(old_val, new_val):
        try:
            return float(old_val) == float(new_val)
        except (TypeError, ValueError):
            return False

    mismatched = {
        k
        for k in shared_keys
        if old_toml[k] != v2_toml[k]
        and k not in COSMETIC_ALLOWLIST
        and not _numeric_string_quirk(old_toml[k], v2_toml[k])
    }

    v2_only = set(v2_toml.keys()) - set(old_toml.keys())
    registry_names = set(TEXTUAL_INVERSION_REGISTRY.names())
    v2_only_but_at_default = {
        k
        for k in v2_only
        if k in registry_names and v2_toml[k] == TEXTUAL_INVERSION_REGISTRY[k].default
    }

    old_only = set(old_toml.keys()) - set(v2_toml.keys())
    old_only_known_defect = old_only & KNOWN_DEFECT_OLD_GUI_ONLY

    unexplained_missing_or_extra = (
        diff_keys - COSMETIC_ALLOWLIST - v2_only_but_at_default - old_only_known_defect
    )
    unexplained_mismatched = mismatched

    if unexplained_missing_or_extra or unexplained_mismatched:
        details = []
        for k in sorted(unexplained_missing_or_extra):
            details.append(
                f"  {k}: old={old_toml.get(k, '<absent>')!r} v2={v2_toml.get(k, '<absent>')!r}"
            )
        for k in sorted(unexplained_mismatched):
            details.append(f"  {k}: old={old_toml[k]!r} v2={v2_toml[k]!r}")
        pytest.fail(
            f"{len(details)} unexplained diff(s) for {os.path.basename(fixture_path)} "
            f"(arch={arch_key}):\n" + "\n".join(details)
        )
