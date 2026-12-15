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

from collections.abc import Iterable
from dataclasses import replace

from .arch_scope import label_vae
from .controls import apply_controls
from .scheduler_scope import SCHEDULER_KNOBS, scope_scheduler_knobs
from .wording import apply_wording

ESSENTIALS_SECTION = "essentials"

_SCHEDULER = ["lr_scheduler", *SCHEDULER_KNOBS]
# The model first, then the paths the architecture's trainer needs besides it.
# Paths pack two to a row: the VAE sits beside the model (the Stable Diffusion
# trainers), the text encoders and the AE follow in pairs.
_MODEL_PATHS = [
    "pretrained_model_name_or_path",
    "vae",
    "clip_l",
    "clip_g",
    "t5xxl",
    "ae",
]
_MODEL_PATHS_MORE = ["qwen3", "llm_adapter_path", "t5_tokenizer_path"]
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
        "oft_block_size",
        *_TRAINING,
        "max_train_epochs",
        "train_batch_size",
    ],
    "dreambooth": [
        *_MODEL_PATHS,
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

# One line of plain help under each essential field, shown on the page (not
# only on hover). `ESSENTIALS_HELP[tab]` words a field for one tab where it
# differs (a required task field says so), then `FIELD_HELP`.
FIELD_HELP = {
    "pretrained_model_name_or_path": (
        "The base model to train on: a checkpoint file, a Diffusers folder or "
        "a Hugging Face model name."
    ),
    "vae": "Optional unless Anima or MOSS-Image: a VAE file to use.",
    "clip_l": "Path to the CLIP-L text encoder file.",
    "clip_g": "Path to the CLIP-G text encoder file.",
    "t5xxl": "Path to the T5-XXL text encoder file.",
    "ae": "Path to the autoencoder (AE) file.",
    "qwen3": "Path to the Qwen3 text encoder (a file or a folder).",
    "llm_adapter_path": "Optional. Path to a separate LLM adapter file.",
    "t5_tokenizer_path": "Optional. Folder with the T5 tokenizer.",
    "gemma2": "Path to the Gemma2 text encoder file.",
    "text_encoder": "Path to the Qwen text encoder (Qwen2.5-VL or Qwen3.5).",
    "byt5": "Path to the byT5 text encoder file.",
    "train_data_dir": "The folder of image subfolders, each named like 10_my_subject.",
    "output_dir": "The folder where the trained model and its checkpoints are saved.",
    "output_name": "The file name of the trained model, without the extension.",
    "resolution": "As width,height. More sizes: Extra resolutions (Basic).",
    "LoRA_type": "The kind of LoRA to train. Standard is the usual choice.",
    "network_dim": "The LoRA's rank. Higher learns more but makes a bigger file.",
    "network_alpha": "Scales the LoRA. Equal to the rank is full strength.",
    "oft_block_size": "Size of each rotation block. 0 is the default.",
    "learning_rate": (
        "The base learning rate. The U-Net and the text encoder use it unless "
        "they have their own (for example 0.0001)."
    ),
    "optimizer_type": (
        "How the weights are updated. AdamW8bit is a good default; Prodigy "
        "adapts the rate by itself."
    ),
    "lr_scheduler": (
        "How the learning rate changes over the run. Cosine lowers it smoothly "
        "to zero."
    ),
    "lr_scheduler_num_cycles": "How many times the schedule restarts.",
    "lr_scheduler_power": "The exponent of the decay (1 is a straight line).",
    "lr_scheduler_min_lr_ratio": (
        "The lowest learning rate, as a fraction of the starting one."
    ),
    "lr_scheduler_timescale": "The time scale of the decay, in steps.",
    "lr_decay_steps": "How many steps the decay phase of the schedule lasts.",
    "max_train_epochs": (
        "How many times to go through all the images. 0 uses the step limit " "instead."
    ),
    "train_batch_size": (
        "How many images are processed at once. More is faster but needs more VRAM."
    ),
    "in_json": "The JSON file with the captions and sizes of the images.",
    "token_string": (
        "The token that stands for your concept in the captions. Pick a word "
        "the model does not know."
    ),
    "init_word": "Optional. An existing word whose meaning the new token starts from.",
    "num_vectors_per_token": (
        "How many embedding vectors the new token has. More can hold more detail."
    ),
    "max_train_steps": "The total number of training steps to run.",
}

ESSENTIALS_HELP = {
    "finetune": {
        "train_data_dir": (
            "The folder with the images the metadata JSON file lists, and their "
            "caption files if you use them. No numbered subfolders."
        ),
    },
    "leco": {
        "prompts_file": (
            "Required. LECO trains from text prompts, so no image dataset is "
            "required. This TOML file defines them (sd-scripts/docs/train_leco.md)."
        ),
    },
    "anima_lllite": {
        "vae": "Required. Path to the Qwen-Image VAE file.",
        "conditioning_data_dir": (
            "Required. Folder of conditioning images (canny, lineart, depth, ...) "
            "with the same file names as the training images."
        ),
    },
}


def apply_essentials(specs: Iterable, tab: str) -> list:
    """`specs` of tab `tab` with the fields of `ESSENTIALS[tab]` moved to the
    essentials section and their help set (`ESSENTIALS_HELP`, `FIELD_HELP`).

    Raises when a listed field is not among `specs`, so a renamed or dropped
    field fails loudly instead of silently leaving the section.
    """
    specs = list(specs)
    names = set(ESSENTIALS[tab])
    unknown = names - {s.name for s in specs}
    if unknown:
        raise ValueError(f"essentials for unknown {tab} fields: {sorted(unknown)}")
    help_for = {**FIELD_HELP, **ESSENTIALS_HELP.get(tab, {})}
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
    scheduler knobs only for the schedulers that read them, readable labels and
    example placeholders, sliders and radios, and the Essentials section. (One
    VAE field per architecture is `vae_scope`, in each tab's `_ARCH_SCOPES`.)"""
    specs = apply_wording(scope_scheduler_knobs(label_vae(specs)))
    return apply_essentials(apply_controls(specs), tab)
