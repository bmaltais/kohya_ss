"""GH #2983: a FLUX LoRA whose key format does not match sd-scripts' --diffusers flag
is skipped key by key while the merge reports success. The tab reads the format from
the file. Each test runs the real merge script on a one-layer FLUX model."""

from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from kohya_gui import flux_merge_lora_gui as tab_module

LAYER = "double_blocks.0.img_mlp.0.weight"
NAMES = {
    "kohya": ("lora_unet_double_blocks_0_img_mlp_0", "lora_down", "lora_up"),
    "ai-toolkit": (
        "transformer.transformer_blocks.0.ff.net.0.proj",
        "lora_A",
        "lora_B",
    ),
    "bfl": ("diffusion_model.double_blocks.0.img_mlp.0", "lora_A", "lora_B"),
    "unknown": ("lora_transformer_transformer_blocks_0_ff", "lora_down", "lora_up"),
}


@pytest.fixture
def merge(tmp_path):
    """Merge LoRAs of the named formats, each adding 1 to the layer; return what the
    merge added to it, or None when nothing was saved."""
    flux = tmp_path / "flux.safetensors"
    save_file({LAYER: torch.zeros(4, 4)}, flux)

    def run(*formats, into_model=True):
        loras = []
        for name in formats:
            layer, down, up = NAMES[name]
            path = tmp_path / f"{name}.safetensors"
            save_file(
                {
                    f"{layer}.{down}.weight": torch.ones(1, 4),
                    f"{layer}.{up}.weight": torch.ones(4, 1),
                },
                path,
            )
            loras.append(str(path))
        empty = 4 - len(loras)
        out = tmp_path / "out.safetensors"
        tab = object.__new__(tab_module.GradioFluxMergeLoRaTab)
        with patch.object(tab_module, "log") as log:
            tab.merge_flux_lora(
                str(flux) if into_model else "",
                *loras,
                *[""] * empty,
                *[1.0] * len(loras),
                *[0.0] * empty,
                str(out),
                "float",
                "float",
                "cpu",
                "cpu",
                False,
                False,
                True,
            )
        run.errors = [c.args[0] for c in log.error.call_args_list]
        return load_file(out)[LAYER].unique().tolist() if out.exists() else None

    return run


@pytest.mark.parametrize("name", ["kohya", "ai-toolkit", "bfl"])
def test_each_format_lands_in_the_model(merge, name):
    assert merge(name) == [1.0]
    assert merge.errors == []


@pytest.mark.parametrize(
    "formats, into_model, reason",
    [
        (("kohya", "bfl"), True, "mix the kohya and Diffusers formats"),
        (("unknown",), True, "not a FLUX LoRA this tool can merge"),
        (("ai-toolkit", "bfl"), False, "select one"),
    ],
)
def test_a_merge_that_would_leave_a_lora_out_is_refused(
    merge, formats, into_model, reason
):
    assert merge(*formats, into_model=into_model) is None
    assert len(merge.errors) == 1
    assert reason in merge.errors[0]


def test_an_unreadable_lora_is_refused(tmp_path):
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"")
    with pytest.raises(ValueError, match="cannot read"):
        tab_module.needs_diffusers_flag("flux", [str(broken)])


def test_a_single_file_with_both_formats_is_refused(tmp_path):
    path = tmp_path / "both.safetensors"
    layers = [f"{NAMES[n][0]}.{NAMES[n][1]}.weight" for n in ("kohya", "bfl")]
    save_file({name: torch.ones(1, 4) for name in layers}, path)
    with pytest.raises(ValueError, match="mix the kohya and Diffusers formats"):
        tab_module.needs_diffusers_flag("flux", [str(path)])
