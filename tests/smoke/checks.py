"""Checks on the file a smoke run wrote."""

import importlib
import math
import sys
from collections import Counter

from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    T5Config,
    T5EncoderModel,
)

from test_preset_commands import SD_SCRIPTS

if str(SD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SD_SCRIPTS))

CLIP_L = dict(
    vocab_size=49408,
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    num_attention_heads=12,
)
CLIP_G = dict(
    vocab_size=49408,
    hidden_size=1280,
    intermediate_size=5120,
    num_hidden_layers=32,
    num_attention_heads=20,
    projection_dim=1280,
)
T5_XXL = dict(
    vocab_size=32128,
    d_model=4096,
    d_ff=10240,
    num_layers=24,
    num_heads=64,
    d_kv=64,
    feed_forward_proj="gated-gelu",
)


def is_finite(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def check_output(case, toml_config: dict, path) -> str:
    assert path.is_file(), f"no output file {path}"
    with safe_open(str(path), framework="pt") as f:
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
    assert shapes, "output file has no tensors"
    if case.kind == "lora":
        rank = check_rank(case, shapes)
        if case.load_xfail:
            try:
                load_back(case, toml_config, path)
            except Exception:
                return f"{rank}; load-back xfail"
            raise AssertionError("loads back now: remove load_xfail from the case")
        return f"{rank}; {load_back(case, toml_config, path)}"
    if case.kind == "model":
        return check_model(toml_config["pretrained_model_name_or_path"], shapes)
    return check_embedding(case, shapes)


def check_rank(case, shapes: dict) -> str:
    """Every module has the GUI's network_dim, or one of the case's other ranks."""
    ranks = Counter(
        s[case.rank_axis] for k, s in shapes.items() if k.endswith(case.rank_key)
    )
    assert ranks, f"no key ends with {case.rank_key}: {list(shapes)[:5]}"
    assert case.rank in ranks, f"no module of rank {case.rank}: {dict(ranks)}"
    alien = set(ranks) - {case.rank, *case.other_ranks}
    assert not alien, f"unexpected ranks {sorted(alien)}: {dict(ranks)}"
    return f"rank {case.rank} x{ranks[case.rank]}" + (
        f" +{sum(v for r, v in ranks.items() if r != case.rank)} conv"
        if len(ranks) > 1
        else ""
    )


def clip(**config):
    """A CLIP text encoder laid out as sd-scripts holds it (transformers 5 flattens it)."""
    from library.clip_text_model import wrap_clip_text_model

    cls = CLIPTextModelWithProjection if "projection_dim" in config else CLIPTextModel
    return wrap_clip_text_model(cls(CLIPTextConfig(**config)))


def meta_models(family: str):
    """The family's real sd-scripts architecture with no weights, as
    (text_encoder argument, unet): enough to place every LoRA module."""
    with init_empty_weights():
        if family == "sd15":
            from library.original_unet import UNet2DConditionModel

            unet = UNet2DConditionModel(64, 8, 768, False, False)
            return clip(**CLIP_L), unet
        if family == "sdxl":
            from library.sdxl_original_unet import SdxlUNet2DConditionModel

            te = [clip(**CLIP_L), clip(**CLIP_G)]
            return te, SdxlUNet2DConditionModel()
        if family == "flux":
            from library import flux_models

            te = [clip(**CLIP_L), T5EncoderModel(T5Config(**T5_XXL))]
            return te, flux_models.Flux(flux_models.configs["dev"].params)
        if family == "moss":
            from library import moss_image_models

            # A unet-only LoRA: the text encoder is not part of the file.
            return [], moss_image_models.MossImage(
                **moss_image_models.MOSS_IMAGE_CONFIG
            )
    raise AssertionError(f"no architecture for family {family}")


def load_back(case, toml_config: dict, path) -> str:
    """Rebuild the network from the file with sd-scripts' own loader, on the
    family's architecture, and load every tensor with no missing or extra key."""
    module = importlib.import_module(toml_config["network_module"])
    with safe_open(str(path), framework="pt") as f:
        recorded = (f.metadata() or {}).get("ss_network_module")
    assert recorded == toml_config["network_module"], f"metadata names {recorded}"
    weights = load_file(str(path))
    text_encoder, unet = meta_models(case.family)
    network, weights = module.create_network_from_weights(
        1.0, str(path), None, text_encoder, unet, weights_sd=weights
    )
    network.apply_to(text_encoder, unet, True, True)  # registers the modules
    network.load_state_dict(weights, strict=True)
    return f"{toml_config['network_module']} loads {len(weights)} tensors"


def check_model(base_path: str, shapes: dict) -> str:
    """A full-model save keeps the base checkpoint's layout: same keys and shapes."""
    with safe_open(base_path, framework="pt") as f:
        base = {k: f.get_slice(k).get_shape() for k in f.keys()}
    extra = set(shapes) - set(base)
    assert not extra, f"keys not in the base checkpoint: {sorted(extra)[:3]}"
    assert len(shapes) > 0.9 * len(base), f"{len(shapes)} of {len(base)} base tensors"
    moved = {k for k in shapes if shapes[k] != base[k]}
    assert not moved, f"shape differs from the base: {sorted(moved)[:3]}"
    return f"{len(shapes)}/{len(base)} base tensors, same shapes"


def check_embedding(case, shapes: dict) -> str:
    """A textual-inversion file holds one tensor, (num_vectors, hidden size)."""
    assert list(shapes) == ["emb_params"], f"keys {list(shapes)}"
    assert shapes["emb_params"][0] == case.rank, f"shape {shapes['emb_params']}"
    return f"emb_params {shapes['emb_params']}"
