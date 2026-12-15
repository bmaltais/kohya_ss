"""What the page says: labels and example placeholders.

The generated specs carry the labels of v1's widgets and, for fields v1 never
had, the raw argument name. `apply_wording` (run from `essentials.arrange_first_view`)
puts every visible label in sentence case with the acronyms in capitals, and
rewords the raw names, so a regeneration of `tabs/*_fields_generated.py` cannot
undo it. The one-line help of the essentials is in `essentials.py`.

Four tables, each the one place for its facts:

* `ACRONYMS`: how a word is written wherever it appears in a label.
* `LABELS`: the whole label of a field, for the raw names and the v1 labels that
  hold a hint in parentheses (the hint moves to `LABEL_INFO`).
* `INFO`: help that replaces the argument's own (the LR warmup).
* `PLACEHOLDERS`: v1's example text for the free-text argument fields.
"""

from dataclasses import replace
from typing import Iterable

# Lower-case word -> its spelling. A value with a space becomes two words.
ACRONYMS = {
    "ae": "AE",
    "aspp": "ASPP",
    "api": "API",
    "bf16": "BF16",
    "boft": "BOFT",
    "byt5": "byT5",
    "clip": "CLIP",
    "clip-g": "CLIP-G",
    "clip-l": "CLIP-L",
    "cp": "CP",
    "convrot": "ConvRot",
    "cpu": "CPU",
    "cuda": "CUDA",
    "cudnn": "cuDNN",
    "dora": "DoRA",
    "diffusion": "Diffusion",
    "dit": "DiT",
    "dylora": "DyLoRA",
    "ema": "EMA",
    "fp16": "FP16",
    "fp8": "FP8",
    "gemma2": "Gemma2",
    "ggpo": "GGPO",
    "gpu": "GPU",
    "huggingface": "Hugging Face",
    "id": "ID",
    "ids": "IDs",
    "int8": "INT8",
    "ip": "IP",
    "json": "JSON",
    "leco": "LECO",
    "llm": "LLM",
    "lllite": "LLLite",
    "lokr": "LoKr",
    "loha": "LoHa",
    "lora": "LoRA",
    "lora+": "LoRA+",
    "lr": "LR",
    "lycoris": "LyCORIS",
    "mlp": "MLP",
    "moss-image": "MOSS-Image",
    "oft": "OFT",
    "qkv": "QKV",
    "ram": "RAM",
    "qwen": "Qwen",
    "qwen-image": "Qwen-image",
    "qwen2.5-vl": "Qwen2.5-VL",
    "qwen3": "Qwen3",
    "sdpa": "SDPA",
    "snr": "SNR",
    "t5": "T5",
    "t5-xxl": "T5-XXL",
    "t5xxl": "T5-XXL",
    "te": "TE",
    "te1": "TE1",
    "te2": "TE2",
    "te3": "TE3",
    "tf32": "TF32",
    "toml": "TOML",
    "torch": "Torch",
    "tucker": "Tucker",
    "u-net": "U-Net",
    "unet": "U-Net",
    "unsloth": "Unsloth",
    "vae": "VAE",
    "vlm": "VLM",
    "vram": "VRAM",
    "wandb": "W&B",
    "xformers": "xformers",
    "2d": "2D",
}
# Words a sentence-case label may still have a capital in (the test reads this).
KEEP_CASE = frozenset(w for value in ACRONYMS.values() for w in value.split())

# The label of a field the generic rule cannot fix: a raw argument name, or a
# name whose words need rewording.
LABELS = {
    "v2": "Stable Diffusion 2 model",
    "v_parameterization": "V-parameterization",
    "highvram": "High VRAM mode",
    "lowram": "Low RAM mode",
    "sdpa": "Use SDPA",
    "xformers": "Use xformers",
    "img_attn_dim": "Image attention dim",
    "img_mlp_dim": "Image MLP dim",
    "img_mod_dim": "Image modulation dim",
    "single_dim": "Single block dim",
    "txt_attn_dim": "Text attention dim",
    "txt_mlp_dim": "Text MLP dim",
    "txt_mod_dim": "Text modulation dim",
    "single_mod_dim": "Single block modulation dim",
    "in_dims": "Input layer dims",
    "train_double_block_indices": "Train double blocks",
    "train_single_block_indices": "Train single blocks",
    "train_on_input": "Train on input",
    "stop_text_encoder_training_pct": "Stop text encoder training (%)",
    "stop_text_encoder_training": "Stop text encoder training (% of total steps)",
    "in_json": "Metadata JSON file",
    "huber_c": "Huber threshold (c)",
    "max_data_loader_n_workers": "Max data loader workers",
    "dataset_config": "Dataset config file",
    "logging_dir": "Logging directory",
    "resume": "Resume from saved training state",
}
# The hint v1 put in a label's parentheses, as help (kept when the field has help).
LABEL_INFO = {
    "dataset_config": "Optional. A TOML file that describes the dataset.",
    "logging_dir": "Optional. Set it to write TensorBoard logs there.",
    "resume": 'The "last-state" folder of an earlier run.',
}

# Help that replaces the argument's own. sd-scripts' --lr_warmup_steps is an int
# or a float (a float is a fraction of the training steps), so v1's separate
# warmup percent needs no field of its own: 0.1 here is v1's 10 %.
INFO = {
    "lr_warmup_steps": (
        "A whole number of steps (100), or a fraction of all the training steps "
        "(0.1 is the first 10 %)."
    ),
}

# v1's example text for the free-text argument fields.
PLACEHOLDERS = {
    "optimizer_args": "(Optional) eg: weight_decay=0.01 betas=0.9,0.999",
    "lr_scheduler_args": "(Optional) eg: milestones=[1,10,30,50] gamma=0.1",
    "network_args": "(Optional) eg: conv_dim=4 conv_alpha=4",
    "extra_network_args": "(Optional) eg: conv_dim=4 conv_alpha=4",
    "block_dims": "(Optional) eg: 2,2,2,2,4,4,4,4,6,6,6,6,8,6,6,6,6,4,4,4,4,2,2,2,2",
    "block_alphas": "(Optional) eg: 2,2,2,2,4,4,4,4,6,6,6,6,8,6,6,6,6,4,4,4,4,2,2,2,2",
    "conv_block_dims": "(Optional) eg: 2,2,2,2,4,4,4,4,6,6,6,6,8,6,6,6,6,4,4,4,4,2,2,2,2",
    "conv_block_alphas": "(Optional) eg: 2,2,2,2,4,4,4,4,6,6,6,6,8,6,6,6,6,4,4,4,4,2,2,2,2",
    "down_lr_weight": "(Optional) eg: 0,0,0,0,0,0,1,1,1,1,1,1",
    "up_lr_weight": "(Optional) eg: 0,0,0,0,0,0,1,1,1,1,1,1",
    "mid_lr_weight": "(Optional) eg: 0.5",
    "block_lr_zero_threshold": "(Optional) eg: 0.1",
    "in_dims": "(Optional) eg: [4,0,0,0,4]",
    "additional_parameters": (
        "(Optional) Use to provide additional parameters not handled by the GUI. "
        'Eg: --some_parameters "value"'
    ),
    "extra_accelerate_launch_args": "eg: --same_network --machine_rank 4",
    "extra_resolutions": "eg: 768, 512",
    "gpu_ids": "eg: 0,1",
    "t5xxl_device": "eg: cuda:0",
}


def _spell(word: str) -> str:
    """`word` with its acronym spelling, or lower case when it has none."""
    core = word.strip("(),.:")
    spelled = ACRONYMS.get(core.lower())
    if spelled is None:
        return word if word == word.lower() else word.lower()
    return word.replace(core, spelled)


def sentence_case(label: str) -> str:
    """`label` as a sentence: the first word capitalised, every other word lower
    case unless it is an acronym or a proper name (`ACRONYMS`)."""
    words = [_spell(w) for w in label.replace("_", " ").split()]
    if words and words[0][0].islower() and words[0] not in KEEP_CASE:
        words[0] = words[0][0].upper() + words[0][1:]
    return " ".join(words)


def apply_wording(specs: Iterable) -> list:
    """`specs` with sentence-case labels (`LABELS` first), the hints that left
    a label as `info`, and the example placeholders."""
    out = []
    for s in specs:
        label = LABELS.get(s.name) or sentence_case(s.label or s.name)
        changes = {"label": label}
        if s.name in LABEL_INFO and not s.info:
            changes["info"] = LABEL_INFO[s.name]
        if s.name in INFO:
            changes["info"] = INFO[s.name]
        if s.name in PLACEHOLDERS:
            changes["placeholder"] = PLACEHOLDERS[s.name]
        out.append(replace(s, **changes))
    return out
