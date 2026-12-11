"""A random-init SD1.5 single-file checkpoint, for the CPU smoke case.

sd-scripts builds SD1 from its fixed architecture, so a "tiny" pipeline does not
load. The cheapest checkpoint it accepts is the real architecture with random
weights, written through sd-scripts' own saver so the key layout is the one its
loader expects. It trains nothing useful; it proves launch, train, save, load-back.
"""

import sys
from pathlib import Path

import torch
from transformers import CLIPTextConfig, CLIPTextModel

from test_preset_commands import SD_SCRIPTS

if str(SD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SD_SCRIPTS))

# The text encoder config sd-scripts' own SD1 loader builds.
CLIP_L_SD15 = dict(
    vocab_size=49408,
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    num_attention_heads=12,
    max_position_embeddings=77,
    hidden_act="quick_gelu",
    pad_token_id=1,
    bos_token_id=0,
    eos_token_id=2,
)


def write_random_sd15(path: Path) -> Path:
    from diffusers import AutoencoderKL

    from library import model_util
    from library.clip_text_model import wrap_clip_text_model
    from library.original_unet import UNet2DConditionModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(**model_util.create_unet_diffusers_config(False))
    vae = AutoencoderKL(**model_util.create_vae_diffusers_config())
    text_encoder = wrap_clip_text_model(CLIPTextModel(CLIPTextConfig(**CLIP_L_SD15)))
    model_util.save_stable_diffusion_checkpoint(
        False, str(path), text_encoder, unet, None, 0, 0, None, torch.float16, vae
    )
    return path
