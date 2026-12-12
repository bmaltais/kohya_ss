"""Which control a field gets: a slider for a bounded number, radios for a
short choice.

The generated specs make every number a number box and every choice a
dropdown. `apply_controls` (run from `essentials.arrange_first_view`) turns
the bounded numbers of `SLIDERS` into sliders with a visible range (v1's
ranges, `kohya_gui/class_*.py`) and a dropdown of at most `MAX_RADIO_CHOICES`
options into radios, so a regeneration of the generated specs cannot undo it.
A value still round-trips as before: only the widget changes.
"""

from collections.abc import Iterable
from dataclasses import replace

from .fields import FieldSpec, Widget
from .layout_map import CURATED_ALLOW_CUSTOM

MAX_RADIO_CHOICES = 4

# name -> (minimum, maximum, step), from v1's sliders.
SLIDERS = {
    "adaptive_noise_scale": (-1, 1, 0.001),
    "blocks_to_swap": (0, 57, 1),
    "bucket_reso_steps": (1, 128, 1),
    "caption_dropout_rate": (0, 1, 0.01),
    "caption_tag_dropout_rate": (0, 1, 0.01),
    "clip_g_dropout_rate": (0, 1, 0.01),
    "clip_l_dropout_rate": (0, 1, 0.01),
    "clip_skip": (0, 12, 1),
    "conv_alpha": (0, 512, 1),
    "conv_dim": (0, 512, 1),
    "factor": (-1, 64, 1),
    "gradient_accumulation_steps": (1, 120, 1),
    "ip_noise_gamma": (0, 1, 0.01),
    "keep_tokens": (0, 32, 1),
    "max_bucket_reso": (64, 4096, 64),
    "max_timestep": (0, 1000, 1),
    "min_bucket_reso": (64, 4096, 64),
    "min_snr_gamma": (0, 20, 1),
    "min_timestep": (0, 1000, 1),
    "module_dropout": (0, 1, 0.01),
    "multires_noise_discount": (0, 1, 0.01),
    "multires_noise_iterations": (0, 64, 1),
    "network_alpha": (0, 1024, 0.1),
    "network_dim": (1, 512, 1),
    "network_dropout": (0, 1, 0.01),
    "noise_offset": (0, 1, 0.01),
    "rank_dropout": (0, 1, 0.01),
    "scale_weight_norms": (0, 10, 0.01),
    "t5_dropout_rate": (0, 1, 0.01),
    "train_batch_size": (1, 64, 1),
    "unit": (1, 64, 1),
    "v_pred_like_loss": (0, 1, 0.01),
    "vae_batch_size": (0, 32, 1),
}


# v1 raises the rank sliders' maximum for these LoRA types (full-matrix
# LyCORIS modes take a "rank" up to 100000; shipped presets use it).
BIG_RANK_FIELDS = frozenset({"network_dim", "conv_dim"})
BIG_RANK_TYPES = frozenset(
    {"LyCORIS/LoHa", "LyCORIS/LoKr", "LyCORIS/BOFT", "LyCORIS/Diag-OFT"}
)
BIG_RANK_MAXIMUM = 100000


def slider_maximum(spec: FieldSpec, values: dict):
    """The maximum a slider has for the form's current `values`: v1's raised
    rank cap on the LyCORIS types that take one, else the spec's own."""
    if spec.name in BIG_RANK_FIELDS and values.get("LoRA_type") in BIG_RANK_TYPES:
        return BIG_RANK_MAXIMUM
    return spec.maximum


def _is_radio(spec: FieldSpec) -> bool:
    """A short list of options with a real default: a blank default means
    "not set" and stays a dropdown (a radio would show a blank option)."""
    return (
        spec.widget is Widget.DROPDOWN
        and spec.name != "architecture"
        and spec.choices is not None
        and len(spec.choices) <= MAX_RADIO_CHOICES
        and spec.choices_for_arch is None
        and spec.name not in CURATED_ALLOW_CUSTOM
        and spec.default not in ("", None)
        and spec.default in spec.choices
    )


def apply_controls(specs: Iterable[FieldSpec]) -> list:
    """`specs` with sliders and radios. Raises when a slider's range does not
    hold its field's default, so a bad table row fails loudly."""
    out = []
    for s in specs:
        if s.widget is Widget.NUMBER and s.name in SLIDERS:
            low, high, step = SLIDERS[s.name]
            if not isinstance(s.default, (int, float)) or not low <= s.default <= high:
                raise ValueError(
                    f"slider {s.name}: default {s.default!r} outside {low}..{high}"
                )
            s = replace(s, widget=Widget.SLIDER, minimum=low, maximum=high, step=step)
        elif _is_radio(s):
            s = replace(s, widget=Widget.RADIO)
        out.append(s)
    return out
