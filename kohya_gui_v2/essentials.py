"""The Essentials section: what a person sees first on each tab.

`ESSENTIALS[tab]` is the one table: the fields a person must set or usually
sets, in page order. `apply_essentials` moves them into the "essentials"
section (above every other, open), so the generated layout map and the
generated specs stay as they are and a regeneration cannot undo it.

A field that applies to some architectures only (the CLIP, T5 and AE paths,
the Qwen3 path) is listed too: it shows when the architecture uses it, and
the section hides when nothing in it does. The scheduler knobs follow the
scheduler and show only for the schedulers that read them.
"""

from dataclasses import replace
from typing import Iterable

from .arch_scope import label_vae
from .scheduler_scope import SCHEDULER_KNOBS, scope_scheduler_knobs

ESSENTIALS_SECTION = "essentials"

_SCHEDULER = ["lr_scheduler", *SCHEDULER_KNOBS]
# The model first, then the paths the architecture's trainer needs besides it.
_MODEL_PATHS = ["pretrained_model_name_or_path", "clip_l", "clip_g", "t5xxl", "ae"]
_MODEL_PATHS_MORE = ["vae", "qwen3", "llm_adapter_path", "t5_tokenizer_path"]
_MODEL_PATHS_LAST = ["gemma2", "text_encoder", "byt5"]
_DATASET_AND_OUTPUT = ["train_data_dir", "output_dir", "output_name"]
_TRAINING = ["learning_rate", "optimizer_type", *_SCHEDULER]

ESSENTIALS = {
    "lora": [
        *_MODEL_PATHS,
        *_MODEL_PATHS_MORE,
        *_MODEL_PATHS_LAST,
        *_DATASET_AND_OUTPUT,
        "resolution",
        "LoRA_type",
        "network_dim",
        "network_alpha",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
    "dreambooth": [
        *_MODEL_PATHS,
        "vae",
        *_DATASET_AND_OUTPUT,
        "resolution",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
    "finetune": [
        *_MODEL_PATHS,
        *_MODEL_PATHS_MORE,
        *_MODEL_PATHS_LAST[:1],
        "train_data_dir",
        "in_json",
        "output_dir",
        "output_name",
        "resolution",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
    "textual_inversion": [
        "pretrained_model_name_or_path",
        "vae",
        *_DATASET_AND_OUTPUT,
        "token_string",
        "init_word",
        "num_vectors_per_token",
        "resolution",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
    # No image dataset: prompts, a network, steps (not epochs), no resolution.
    "leco": [
        "pretrained_model_name_or_path",
        "vae",
        "prompts_file",
        "output_dir",
        "output_name",
        "network_dim",
        "network_alpha",
        *_TRAINING,
        "max_train_steps",
        "train_batch_size",
    ],
    "anima_lllite": [
        "pretrained_model_name_or_path",
        "qwen3",
        "vae",
        "train_data_dir",
        "conditioning_data_dir",
        "output_dir",
        "output_name",
        "resolution",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
}

# One line of help on a required task field, set on the field in the tab that
# lists it (so a field of the same name elsewhere keeps its own help).
ESSENTIALS_HELP = {
    "leco": {
        "prompts_file": (
            "Required. LECO trains from text prompts, so no image dataset is "
            "required: the target, positive, negative and neutral prompts are "
            "all defined in this TOML file (format: sd-scripts/docs/train_leco.md)."
        ),
    },
    "anima_lllite": {
        "conditioning_data_dir": (
            "Required. Folder of conditioning images (canny, lineart, depth, ...) "
            "with the same file names as the training images."
        ),
    },
}


def apply_essentials(specs: Iterable, tab: str) -> list:
    """`specs` of tab `tab` with the fields of `ESSENTIALS[tab]` moved to the
    essentials section and the help of `ESSENTIALS_HELP[tab]` set.

    Raises when a listed field is not among `specs`, so a renamed or dropped
    field fails loudly instead of silently leaving the section.
    """
    specs = list(specs)
    names = set(ESSENTIALS[tab])
    unknown = names - {s.name for s in specs}
    if unknown:
        raise ValueError(f"essentials for unknown {tab} fields: {sorted(unknown)}")
    help_for = ESSENTIALS_HELP.get(tab, {})
    return [
        (
            replace(s, group=ESSENTIALS_SECTION, info=help_for.get(s.name, s.info))
            if s.name in names
            else s
        )
        for s in specs
    ]


def arrange_first_view(specs: Iterable, tab: str) -> list:
    """What a tab shows first: the VAE fields named as the trainers name them,
    scheduler knobs only for the schedulers that read them, and the Essentials
    section. (One VAE field per architecture is `vae_scope`, in each tab's
    `_ARCH_SCOPES`.)"""
    return apply_essentials(scope_scheduler_knobs(label_vae(specs)), tab)
