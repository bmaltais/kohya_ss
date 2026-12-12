"""A value typed into a v2 field must reach the run TOML.

v2's `derive` functions were ported from v1, whose widgets are named per
architecture (`flux1_clip_l`, `sdxl_cache_text_encoder_outputs`, `lumina_ae`,
the `template` pick). v2 has one field per name, so a derive that reads only the
v1 name overwrites what was typed with nothing: the run silently ignored it.
Found by the per-tab browser e2e (W8). Every row names a field a person fills
or ticks, on the architecture that uses it.
"""

import pytest
from test_v2_v1_parity import run_toml

TYPED = [
    # (tab, architecture, field, value)
    ("dreambooth", "flux1", "clip_l", "/m/clip_l.safetensors"),
    ("dreambooth", "flux1", "t5xxl", "/m/t5xxl.safetensors"),
    ("dreambooth", "flux1", "cache_text_encoder_outputs", True),
    ("dreambooth", "flux1", "cache_text_encoder_outputs_to_disk", True),
    ("dreambooth", "flux1", "fused_backward_pass", True),
    ("dreambooth", "sd3", "fused_backward_pass", True),
    ("dreambooth", "sdxl", "no_half_vae", True),
    ("dreambooth", "sdxl", "cache_text_encoder_outputs", True),
    ("finetune", "base", "vae", "/m/vae.safetensors"),
    ("finetune", "sdxl", "vae", "/m/vae.safetensors"),
    ("finetune", "anima", "vae", "/m/vae.safetensors"),
    ("finetune", "flux1", "clip_l", "/m/clip_l.safetensors"),
    ("finetune", "flux1", "t5xxl", "/m/t5xxl.safetensors"),
    ("finetune", "flux1", "ae", "/m/ae.safetensors"),
    ("finetune", "lumina", "ae", "/m/ae.safetensors"),
    ("finetune", "sdxl", "no_half_vae", True),
    ("finetune", "sdxl", "cache_text_encoder_outputs", True),
    ("finetune", "flux1", "cache_text_encoder_outputs_to_disk", True),
    ("finetune", "anima", "discrete_flow_shift", 2.5),
    ("finetune", "lumina", "discrete_flow_shift", 2.5),
    ("finetune", "anima", "sigmoid_scale", 2.0),
    ("finetune", "lumina", "sigmoid_scale", 2.0),
    ("finetune", "anima", "timestep_sampling", "shift"),
    ("finetune", "lumina", "timestep_sampling", "shift"),
    ("finetune", "lumina", "model_prediction_type", "raw"),
    ("lora", "sdxl", "no_half_vae", True),
    ("lora", "sdxl", "noise_offset", 0.1),
    ("lora", "sdxl", "noise_offset_random_strength", True),
    ("lora", "sdxl", "adaptive_noise_scale", 0.01),
    ("lora", "sdxl", "multires_noise_iterations", 6),
    ("lora", "sdxl", "multires_noise_discount", 0.4),
    ("textual_inversion", "sd_v1v2", "use_object_template", True),
    ("textual_inversion", "sdxl", "use_style_template", True),
    ("textual_inversion", "sdxl", "no_half_vae", True),
]


@pytest.mark.parametrize(
    "tab, arch, name, value", TYPED, ids=lambda v: v if isinstance(v, str) else None
)
def test_typed_value_is_in_the_run_config(tab, arch, name, value):
    assert run_toml(tab, arch, **{name: value}).get(name) == value
