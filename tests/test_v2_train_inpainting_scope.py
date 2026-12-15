"""`train_inpainting` is shown only where sd-scripts reads it.

sd-scripts uses the flag in train_network.py (SD1/2/SDXL LoRA), train_db.py,
sdxl_train.py, fine_tune.py and train_textual_inversion.py (SDXL inherits it).
The Flux, SD3, HunyuanImage, Anima and Lumina trainers accept it and ignore it.
"""

import pytest

from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.legacy_import import import_legacy
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.textual_inversion_fields import (
    TEXTUAL_INVERSION_REGISTRY,
    derive as derive_textual_inversion,
)

SHOWN = {
    ("lora", "sd15"),
    ("lora", "sd2"),
    ("lora", "sdxl"),
    ("dreambooth", "sd15"),
    ("dreambooth", "sd2"),
    ("dreambooth", "sdxl"),
    ("finetune", "base"),
    ("finetune", "sdxl"),
    ("textual_inversion", "sd_v1v2"),
    ("textual_inversion", "sdxl"),
}
REGISTRIES = {
    "lora": (
        LORA_REGISTRY,
        [
            "sd15",
            "sd2",
            "sdxl",
            "sd3",
            "flux1",
            "hunyuan_image",
            "anima",
            "lumina",
            "moss_image",
        ],
    ),
    "dreambooth": (DREAMBOOTH_REGISTRY, ["sd15", "sd2", "sdxl", "sd3", "flux1"]),
    "finetune": (
        FINETUNE_REGISTRY,
        ["base", "sdxl", "sd3", "flux1", "anima", "lumina"],
    ),
    "textual_inversion": (TEXTUAL_INVERSION_REGISTRY, ["sd_v1v2", "sdxl"]),
}
CASES = [(tt, arch) for tt, (_, archs) in REGISTRIES.items() for arch in archs]


@pytest.mark.parametrize("training_type,arch", CASES)
def test_checkbox_is_offered_only_where_it_works(training_type, arch):
    registry = REGISTRIES[training_type][0]
    names = {
        s.name
        for s in registry.for_selection(arch_key=arch, training_type=training_type)
    }
    assert ("train_inpainting" in names) == ((training_type, arch) in SHOWN)


def test_textual_inversion_turns_the_latent_caches_off():
    values = {s.name: s.default for s in TEXTUAL_INVERSION_REGISTRY}
    values.update(train_inpainting=True, cache_latents=True, cache_latents_to_disk=True)
    values.update(derive_textual_inversion(values, "sdxl"))
    config = build_run_config(
        TEXTUAL_INVERSION_REGISTRY,
        values,
        arch_key="sdxl",
        training_type="textual_inversion",
    )
    assert config["train_inpainting"] is True
    assert "cache_latents" not in config
    assert "cache_latents_to_disk" not in config


@pytest.mark.parametrize(
    "training_type,cfg",
    [
        ("dreambooth", {"flux1_checkbox": True}),
        ("finetune", {"sd3_checkbox": True, "dataset_repeats": 1}),
        ("lora", {"flux1_checkbox": True, "network_dim": 8}),
    ],
)
def test_a_v1_config_with_the_flag_on_a_hidden_architecture_opens(training_type, cfg):
    result = import_legacy({**cfg, "train_inpainting": True}, training_type)
    assert not result.unrecognized_keys
    assert not result.values.get("train_inpainting")
