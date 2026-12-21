"""The smoke matrix: one row per run, in the GUI's own field names.

A case names a training tab, the GUI fields to set on top of the tab defaults
(``SMOKE_BASE`` and the family's fields come first) and what the output should
look like. Add a family by adding a ``FAMILY_*`` dict, a case by adding a row.
A field value ``Env("KOHYA_SMOKE_X")`` is read from that environment variable at
run time and the case is skipped when it is unset; ``Fixture("name")`` is the value
of a pytest fixture (the CPU case's random checkpoint).

sd-scripts builds SD1/SDXL/Flux from fixed architectures, so the tiny
hf-internal-testing pipes cannot be trained: every family needs a real
checkpoint (see tests/AGENTS.md for the variables), except the CPU case, which
trains a random-init SD1.5 written by random_sd15.py.
"""

from dataclasses import dataclass, field
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@dataclass(frozen=True)
class Env:
    name: str


@dataclass(frozen=True)
class Fixture:
    name: str


@dataclass
class Case:
    id: str
    tab: str  # key of test_preset_commands.TABS
    family: str  # sd15 | sdxl | flux | moss
    fields: dict = field(default_factory=dict)
    kind: str = "lora"  # lora | model | embedding
    # lora: key suffix whose shape[rank_axis] is the rank, and the expected rank.
    rank_key: str = ".lora_down.weight"
    rank_axis: int = 0
    rank: int = 8
    other_ranks: tuple = ()  # ranks of the conv modules, when they differ
    # Why loading the output back is known to fail (strict xfail), or "".
    load_xfail: str = ""
    steps: int = 4
    # Runs on the CPU (no GPU is visible to it): `pytest -m "smoke and cpu"`.
    cpu: bool = False
    # A type only v2 has: no v1 run. `samples` also makes sample images with the
    # saved LoRA (the CPU case always does).
    v2_only: bool = False
    samples: bool = False


STEPS = 4

# Applied to every run: tiny, fast, no sampling, one save at the end.
SMOKE_BASE = {
    "max_train_steps": STEPS,
    "max_resolution": "128,128",
    "enable_bucket": False,
    "train_batch_size": 1,
    "epoch": 1,
    "max_train_epochs": 0,
    "save_every_n_epochs": 0,
    "sample_every_n_steps": 0,
    "sample_every_n_epochs": 0,
    "save_model_as": "safetensors",
}

LORA_BASE = {"network_dim": 8, "network_alpha": 4}

FAMILY_SD15 = {
    "pretrained_model_name_or_path": Env("KOHYA_SMOKE_SD15"),
    "mixed_precision": "fp16",
    "save_precision": "fp16",
}
FAMILY_SDXL = {
    "sdxl": True,
    "pretrained_model_name_or_path": Env("KOHYA_SMOKE_SDXL"),
    "mixed_precision": "bf16",
    "save_precision": "bf16",
    "gradient_checkpointing": True,
}
FAMILY_FLUX_LORA = {
    "flux1_checkbox": True,
    "LoRA_type": "Flux1",
    "pretrained_model_name_or_path": Env("KOHYA_SMOKE_FLUX"),
    "ae": Env("KOHYA_SMOKE_FLUX_AE"),
    "clip_l": Env("KOHYA_SMOKE_FLUX_CLIP_L"),
    "t5xxl": Env("KOHYA_SMOKE_FLUX_T5XXL"),
    "mixed_precision": "bf16",
    "save_precision": "bf16",
    "fp8_base": True,
    "gradient_checkpointing": True,
    "flux1_cache_text_encoder_outputs": True,
    "flux1_cache_text_encoder_outputs_to_disk": False,
}
# MOSS-Image has no v1 tab: a v2-only family, on the model files of the user's own
# machine (no download; a pre-quantized ConvRot INT8 DiT and text encoder fit a 24 GB
# card with the text encoder outputs cached).
FAMILY_MOSS_LORA = {
    "moss_image_checkbox": True,
    "pretrained_model_name_or_path": Env("KOHYA_SMOKE_MOSS"),
    "text_encoder": Env("KOHYA_SMOKE_MOSS_TEXT_ENCODER"),
    "vae": Env("KOHYA_SMOKE_MOSS_VAE"),
    "tokenizer_cache_dir": Env("KOHYA_SMOKE_MOSS_TOKENIZER"),
    "mixed_precision": "bf16",
    "save_precision": "bf16",
}
# Over FAMILY_SD15: fp32 on the CPU, a random checkpoint, no mixed precision or xformers.
CPU_SD15 = {
    "pretrained_model_name_or_path": Fixture("random_sd15"),
    "mixed_precision": "no",
    "save_precision": "float",
    "xformers": "sdpa",
    "max_resolution": "64,64",
}
FAMILIES = {
    "sd15": FAMILY_SD15,
    "sdxl": FAMILY_SDXL,
    "flux": FAMILY_FLUX_LORA,
    "moss": FAMILY_MOSS_LORA,
}


def lora(
    id,
    family,
    lora_type="Standard",
    rank_key=None,
    rank_axis=0,
    rank=8,
    other_ranks=(),
    load_xfail="",
    cpu=False,
    v2_only=False,
    samples=False,
    **fields,
):
    case_fields = {**LORA_BASE, "LoRA_type": lora_type, **fields}
    kwargs = {"rank_key": rank_key} if rank_key else {}
    return Case(
        id,
        "lora",
        family,
        case_fields,
        rank_axis=rank_axis,
        rank=rank,
        other_ranks=other_ranks,
        load_xfail=load_xfail,
        cpu=cpu,
        v2_only=v2_only,
        samples=samples,
        **kwargs,
    )


PRODIGY = {
    "optimizer": "Prodigy",
    "learning_rate": 1.0,
    "unet_lr": 1.0,
    "text_encoder_lr": 1.0,
    "optimizer_args": "decouple=True weight_decay=0.01 d_coef=2 use_bias_correction=True safeguard_warmup=True",
}
ADAFACTOR = {
    "optimizer": "Adafactor",
    "optimizer_args": "scale_parameter=False relative_step=False warmup_init=False",
}
DADAPT = {
    "optimizer": "DAdaptAdam",
    "learning_rate": 1.0,
    "unet_lr": 1.0,
    "text_encoder_lr": 1.0,
    "optimizer_args": "decouple=True weight_decay=0.01 use_bias_correction=True",
}

LYCORIS_LOKR_CONV = (
    "lycoris 3.2.0.post2 LoKr make_module_from_state_dict cannot rebuild Conv2d(1920, 640, 3) "
    "(it counts the 3x3 kernel as input channels when re-deriving the factor; "
    "KohakuBlueleaf/LyCORIS#293), so "
    "create_network_from_weights fails: --network_weights breaks for a LyCORIS LoKr "
    "trained with the GUI's default full preset (resuming from a saved state works)"
)

# The cases that also run with the command v2's Print button builds (about 3
# minutes on a 24 GB card): the CPU case and one LoRA per family.
V2_CASES = ("cpu-sd15-lora", "sd15-lora-standard", "sdxl-lora-standard", "flux-lora")

CASES = [
    # The one case that needs no download and no GPU (CI runs it on Linux and Windows).
    # Max train steps 0 takes the Epoch path (#2965): the GUI sends max_train_epochs and
    # sd-scripts counts the steps, 4 images x 1 repeat x 1 epoch = STEPS.
    lora(
        "cpu-sd15-lora",
        "sd15",
        cpu=True,
        optimizer="AdamW",
        lr_scheduler="constant",
        max_train_steps=0,
        **CPU_SD15,
    ),
    # sd-scripts' own OFTv2 / BOFT: v2 only, on the random checkpoint (no download),
    # on the GPU. The block size stands in for the rank.
    lora(
        "sd15-oftv2-native",
        "sd15",
        "OFTv2 (native)",
        rank_key=".oft_R.weight",
        rank_axis=1,
        rank=8 * 7 // 2,  # a block of 8 keeps its skew-symmetric half: 28
        v2_only=True,
        samples=True,
        optimizer="AdamW",
        lr_scheduler="constant",
        max_train_steps=0,
        oft_block_size=8,
        **CPU_SD15,
    ),
    lora(
        "sd15-boft-native",
        "sd15",
        "BOFT (native)",
        rank_key=".boft_R",
        rank_axis=2,
        v2_only=True,
        samples=True,
        optimizer="AdamW",
        lr_scheduler="constant",
        max_train_steps=0,
        oft_block_size=8,
        boft_n_butterfly_factor=2,
        **CPU_SD15,
    ),
    # family x network type, one optimizer each, so that the rows also spread
    # optimizer / scheduler / precision.
    lora("sd15-lora-standard", "sd15", optimizer="AdamW8bit", lr_scheduler="cosine"),
    lora(
        "sd15-lora-locon",
        "sd15",
        "Kohya LoCon",
        other_ranks=(4,),
        conv_dim=4,
        conv_alpha=1,
        lr_scheduler="constant",
        **PRODIGY,
    ),
    lora(
        "sd15-lycoris-loha",
        "sd15",
        "LyCORIS/LoHa",
        rank_key=".hada_w1_b",
        other_ranks=(4,),
        conv_dim=4,
        conv_alpha=1,
        optimizer="Lion",
        lr_scheduler="linear",
        learning_rate=1e-5,
        unet_lr=1e-5,
        text_encoder_lr=1e-5,
    ),
    lora(
        "sd15-lycoris-lokr",
        "sd15",
        "LyCORIS/LoKr",
        rank_key=".lokr_w2_a",
        rank_axis=1,
        other_ranks=(1,),
        lr_scheduler="constant",
        load_xfail=LYCORIS_LOKR_CONV,
        **ADAFACTOR,
    ),
    lora(
        "sdxl-lora-standard",
        "sdxl",
        optimizer="PagedAdamW8bit",
        lr_scheduler="cosine_with_restarts",
    ),
    lora(
        "sdxl-kohya-loha",
        "sdxl",
        "Kohya LoHa",
        rank_key=".hada_w1_b",
        other_ranks=(1,),
        lr_scheduler="polynomial",
        **DADAPT,
    ),
    lora(
        "sdxl-lycoris-locon",
        "sdxl",
        "LyCORIS/LoCon",
        other_ranks=(4,),
        conv_dim=4,
        conv_alpha=1,
        optimizer="AdamWScheduleFree",
        lr_scheduler="constant",
    ),
    lora("flux-lora", "flux", "Flux1", lr_scheduler="constant", **ADAFACTOR),
    # MOSS-Image: v2 only. The form's own defaults for the architecture (cached text
    # encoder outputs, unet only, gradient checkpointing, truncated logit-normal).
    lora(
        "moss-lora",
        "moss",
        "MOSS-Image",
        v2_only=True,
        samples=True,
        optimizer="AdamW",
        lr_scheduler="constant",
    ),
    # Optimizer spread on the cheapest family: the optimizers the rows above skip.
    lora(
        "sd15-opt-sgdnesterov",
        "sd15",
        optimizer="SGDNesterov",
        learning_rate=1e-3,
        unet_lr=1e-3,
        text_encoder_lr=1e-3,
        lr_scheduler="constant_with_warmup",
        optimizer_args="momentum=0.9",
    ),
    lora(
        "sd15-opt-lion8bit",
        "sd15",
        optimizer="Lion8bit",
        learning_rate=1e-5,
        unet_lr=1e-5,
        text_encoder_lr=1e-5,
        lr_scheduler="polynomial",
    ),
    lora(
        "sd15-opt-came",
        "sd15",
        optimizer="pytorch_optimizer.CAME",
        lr_scheduler="cosine_with_restarts",
    ),
    lora(
        "sd15-opt-prodigyplus",
        "sd15",
        optimizer="prodigyplus.ProdigyPlusScheduleFree",
        learning_rate=1.0,
        unet_lr=1.0,
        text_encoder_lr=1.0,
        lr_scheduler="constant",
    ),
    # Other training modes.
    Case(
        "sd15-dreambooth",
        "dreambooth",
        "sd15",
        {
            "optimizer": "AdamW8bit",
            "learning_rate": 1e-6,
            "learning_rate_te": 1e-6,
            "gradient_checkpointing": True,
        },
        kind="model",
    ),
    Case(
        "sd15-textual-inversion",
        "textual_inversion",
        "sd15",
        {
            "token_string": "smoketoken",
            "init_word": "painting",
            "num_vectors_per_token": 2,
            "template": "object template",
            "optimizer": "AdamW8bit",
            "learning_rate": 1e-4,
        },
        kind="embedding",
        rank=2,
    ),
    Case(
        "sd15-leco",
        "leco",
        "sd15",
        {
            **LORA_BASE,
            "prompts_file": str(FIXTURES / "leco_prompts.toml"),
            "max_denoising_steps": 2,
            "optimizer": "AdamW8bit",
            "gradient_checkpointing": True,
        },
    ),
    Case(
        "sd15-finetune",
        "finetune",
        "sd15",
        {
            "dataset_config": str(FIXTURES / "dataset_config.toml"),
            "optimizer": "AdamW8bit",
            "learning_rate": 1e-6,
            "gradient_checkpointing": True,
        },
        kind="model",
    ),
]
