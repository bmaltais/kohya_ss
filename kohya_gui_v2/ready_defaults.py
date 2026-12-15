"""Ready-to-train defaults for every v2 tab (step W4 of the GUI v2 plan).

`tabs/*_fields_generated.py` carries sd-scripts' raw argparse defaults (learning
rate 2e-6, no optimizer, no resolution). A fresh form must instead be ready to
train, as v1's is, so the hand-written `tabs/*_fields.py` pass their specs
through `ready_to_train`: it replaces the default of each field named below, so
a regeneration of the generated files cannot undo it.

Two tables, each the one place for its facts:

* `READY_DEFAULTS[tab]`: the tab's values at opening, taken from v1's widgets
  (`kohya_gui/class_basic_training.py` and the other `class_*.py` groups, plus
  each tab's own `learning_rate_value`).
* `ARCH_DEFAULTS[arch]`: what differs for an architecture from those. The form
  starts on the first architecture, whose values are the READY ones, so a
  value that no row below overrides is the same on every architecture.

`ready_to_train` also writes the per-architecture table on the tab's
`architecture` spec as `on_input_set`: `{arch: {field: value}}`. Picking an
architecture in the form (never opening a config) sets those fields, but only
those still at the previous architecture's value (`tab_builder.input_set_updates`).
"""

import os
from collections.abc import Iterable
from dataclasses import replace

from kohya_gui.common_gui import scriptdir

_OUTPUT_DIR = os.path.join(scriptdir, "outputs")

# v1: class_basic_training.py (shared by LoRA, DreamBooth, Finetune and Textual
# Inversion), `config.get("basic.*", <default>)`.
_TRAINER_BASE = {
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "cosine",
    "resolution": "512,512",
    "enable_bucket": True,
    "bucket_no_upscale": True,
    "max_bucket_reso": 2048,
    "cache_latents": True,
    "caption_extension": ".txt",
    "mixed_precision": "fp16",
    "save_precision": "fp16",
    "output_name": "last",
    "save_every_n_epochs": 1,
    "clip_skip": 1,
    "max_timestep": 1000,
    "max_data_loader_n_workers": 0,
    "sample_sampler": "euler_a",
    "vae_batch_size": 0,
    "xformers": True,
}
# SD3 / Flux fields that exist (archs-scoped) on the LoRA, DreamBooth and
# Finetune tabs; v1's defaults for them.
_SD3_FLUX = {
    "t5xxl_dtype": "bf16",
    "t5xxl_max_token_length": 512,
    "weighting_scheme": "logit_normal",
}
# v1 gives DreamBooth and Finetune one learning rate for the U-Net and each
# text encoder.
_FULL_MODEL = {
    **_TRAINER_BASE,
    **_SD3_FLUX,
    "learning_rate": 1e-5,
    "learning_rate_te": 1e-5,
    "learning_rate_te1": 1e-5,
    "learning_rate_te2": 1e-5,
    "save_model_as": "safetensors",
    "text_encoder_batch_size": 1,
}

_FINETUNE_RAW = ("lr_scheduler", "max_bucket_reso")

READY_DEFAULTS = {
    "lora": {
        **_TRAINER_BASE,
        **_SD3_FLUX,
        "learning_rate": 1e-4,
        "unet_lr": 1e-4,
        "text_encoder_lr": "0.0001",
        "network_dim": 8,
    },
    "dreambooth": _FULL_MODEL,
    # v1 finetune_gui.py has its own basic group: scheduler `constant` and
    # bucket reso 256-1024 (the argparse defaults), and always writes
    # enable_bucket.
    "finetune": {
        **{k: v for k, v in _FULL_MODEL.items() if k not in _FINETUNE_RAW},
        "dataset_repeats": 40,
        "train_text_encoder": True,
    },
    "textual_inversion": {
        **_TRAINER_BASE,
        "learning_rate": 1e-5,
        "save_model_as": "safetensors",
        "init_word": "*",
    },
    # v1 leco_gui.py: its own basic group, a smaller network, steps not epochs.
    "leco": {
        "learning_rate": 1e-4,
        "unet_lr": 1e-4,
        "optimizer_type": "AdamW8bit",
        "mixed_precision": "fp16",
        "save_precision": "fp16",
        "output_name": "last",
        "output_dir": _OUTPUT_DIR,
        "clip_skip": 1,
        "network_dim": 8,
        "network_alpha": 4,
        "gradient_checkpointing": True,
        "max_train_steps": 500,
        "save_every_n_steps": 100,
        "sdpa": True,
    },
    # v1 anima_lllite_gui.py. mixed_precision is bf16, not v1's fp16: it is an
    # Anima trainer (see ARCH_DEFAULTS["anima"]).
    "anima_lllite": {
        "learning_rate": 5e-5,
        "optimizer_type": "AdamW8bit",
        "resolution": "1024",
        "enable_bucket": True,
        "max_bucket_reso": 2048,
        "cache_latents": True,
        "caption_extension": ".txt",
        "mixed_precision": "bf16",
        "save_precision": "bf16",
        "save_model_as": "safetensors",
        "output_name": "last",
        "output_dir": _OUTPUT_DIR,
        "gradient_checkpointing": True,
        "max_train_epochs": 10,
        "max_train_steps": 0,
        "save_every_n_epochs": 1,
        "attn_mode": "torch",
        "compile_dynamic": "auto",
    },
}

# What differs for an architecture. v1 sets none of this (its resolution stays
# 512,512 whatever is ticked); the values come from sd-scripts' guides under
# sd-scripts/docs: 1024 px for everything past SD1/SD2, and bf16 for the
# architectures whose guide trains in bf16 (Anima, Lumina, HunyuanImage).
# An architecture not listed (sd15, sd2, base, sd_v1v2) takes the READY values.
_PX_1024 = {"resolution": "1024,1024"}
_BF16 = {"mixed_precision": "bf16", "save_precision": "bf16"}
ARCH_DEFAULTS = {
    "sdxl": _PX_1024,
    "sd3": _PX_1024,
    # v1 sends no weighting_scheme for Flux, so sd-scripts uses its parser
    # default; SD3 keeps v1's logit_normal (its guide's value).
    "flux1": {**_PX_1024, "weighting_scheme": "uniform"},
    # Attention mode torch, xformers cleared: the trainer reads the form's
    # xformers tick as attention mode xformers, and sd-scripts' --attn_mode help
    # says "xformers requires --split_attn". Without split attention the DiT
    # hands xformers a block-diagonal bias for the padded text, which fails
    # ("Expected batch_size=1 when using block-diagonal bias") as soon as the
    # batch size is above 1 and the captions differ in length. Anima builds no
    # such mask, so it trains the same with either and is left alone.
    "hunyuan_image": {**_PX_1024, **_BF16, "attn_mode": "torch", "xformers": False},
    "anima": {**_PX_1024, **_BF16},
    "lumina": {**_PX_1024, **_BF16},
    # The example command of sd-scripts' MOSS-Image guide (section 4): the
    # pre-training timestep distribution (truncated logit-normal, mean -1.09,
    # std 0.95, no shift), the text encoder's outputs cached (the text encoder
    # then leaves the GPU, which needs unet-only training) and gradient
    # checkpointing, "practically required" for a 5B DiT. The trainer reads the
    # form's xformers tick as attention mode xformers, which needs split
    # attention, so torch (its default) is picked and xformers is cleared.
    "moss_image": {
        **_PX_1024,
        **_BF16,
        "attn_mode": "torch",
        "xformers": False,
        "timestep_sampling": "truncated_logit_normal",
        "logit_mean": -1.09,
        "logit_std": 0.95,
        "discrete_flow_shift": 1.0,
        "gradient_checkpointing": True,
        "cache_text_encoder_outputs": True,
        "network_train_unet_only": True,
    },
}


def _with_defaults(specs: list, defaults: dict, tab: str) -> list:
    unknown = set(defaults) - {s.name for s in specs}
    if unknown:
        raise ValueError(f"ready defaults for unknown {tab} fields: {sorted(unknown)}")
    return [
        replace(s, default=defaults[s.name]) if s.name in defaults else s for s in specs
    ]


def _arch_table(specs: list, choices: list) -> dict:
    """{architecture: {field: value}} over every field some architecture sets."""
    fields = sorted({n for row in ARCH_DEFAULTS.values() for n in row})
    base = {s.name: s.default for s in specs if s.name in fields}
    return {
        arch: {n: ARCH_DEFAULTS.get(arch, {}).get(n, base[n]) for n in base}
        for arch in choices
    }


def ready_to_train(specs: Iterable, tab: str) -> list:
    """`specs` of tab `tab` with v1's ready-to-train defaults, and the
    architecture spec carrying the per-architecture defaults (a tab with one
    architecture needs none).

    Raises when a name in `READY_DEFAULTS[tab]` is not among `specs`, so a
    renamed or dropped field fails loudly instead of silently keeping its
    argparse default.
    """
    specs = _with_defaults(list(specs), READY_DEFAULTS[tab], tab)
    architecture = next(s for s in specs if s.name == "architecture")
    if len(architecture.choices) < 2:
        return specs
    table = _arch_table(specs, architecture.choices)
    return [
        replace(s, on_input_set=table) if s.name == "architecture" else s for s in specs
    ]
