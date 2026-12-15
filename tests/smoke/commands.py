"""A smoke case's command, built through either GUI's own print-command path.

``v1_argv`` is layer 1's path (``test_preset_commands.print_command``): v1's
tab entry on the matrix's field names. ``v2_argv`` calls the function the v2
Print button calls (``do_train(architecture, True, *fields)`` of the tab's
Blocks, no browser, no server) on the same fields renamed for v2.
"""

import functools
import importlib
from dataclasses import replace
from unittest.mock import patch

import gradio as gr
import test_preset_commands as layer1
import toml

from kohya_gui_v2 import run_preparation, sample_images, tab_builder
from kohya_gui_v2.ready_defaults import ARCH_DEFAULTS

# smoke tab -> (kohya_gui_v2.tabs module, its tab function, the architecture the
# matrix's sd15 family is called there)
V2_TABS = {
    "lora": ("lora_tab", "lora_tab", "sd15"),
    "dreambooth": ("dreambooth_tab", "dreambooth_tab", "sd15"),
    "finetune": ("finetune_tab", "finetune_tab", "base"),
    "textual_inversion": ("textual_inversion_tab", "textual_inversion_tab", "sd_v1v2"),
    "leco": ("leco_tab", "leco_tab", "sd15"),
    "anima_lllite": ("anima_lllite_tab", "anima_lllite_tab", "anima_lllite"),
}

# The matrix names fields as v1's tabs do. Where v2 names one differently:
V2_NAMES = {
    "optimizer": "optimizer_type",
    "max_resolution": "resolution",
    "flux1_cache_text_encoder_outputs": "cache_text_encoder_outputs",
    "flux1_cache_text_encoder_outputs_to_disk": "cache_text_encoder_outputs_to_disk",
}
# v1 fields that are not a v2 field of their own: the architecture dropdown, v1's
# "epoch" (the epoch count v1 turns into max_train_epochs) and the TI template pick.
V2_DROPPED = ("sdxl", "flux1_checkbox", "moss_image_checkbox", "epoch", "template")


def v2_architecture(tab: str, merged: dict) -> str:
    if merged.get("sdxl"):
        return "sdxl"
    if merged.get("flux1_checkbox"):
        return "flux1"
    if merged.get("moss_image_checkbox"):
        return "moss_image"
    return V2_TABS[tab][2]


def v2_values(tab: str, merged: dict) -> dict:
    """`merged` (the matrix's v1 field names) in v2's field names."""
    values = {
        V2_NAMES.get(name, name): value
        for name, value in merged.items()
        if name not in V2_DROPPED
    }
    # v1 sends its "epoch" as max_train_epochs when there is no step limit (the
    # Epoch path, #2965); v2 has the one field.
    if not merged.get("max_train_steps") and not merged.get("max_train_epochs"):
        values["max_train_epochs"] = merged.get("epoch", 0)
    if merged.get("template") == "object template":
        values["use_object_template"] = True
    elif merged.get("template") == "style template":
        values["use_style_template"] = True
    return values


@functools.cache
def _v2_blocks(tab: str):
    module, function, _ = V2_TABS[tab]
    build = getattr(importlib.import_module(f"kohya_gui_v2.tabs.{module}"), function)
    with gr.Blocks() as demo:
        architecture, names, components = build(headless=True)
    return demo, architecture, names, components


def v2_entry(tab: str, name: str):
    """The function called `name` among the tab's event handlers."""
    demo = _v2_blocks(tab)[0]
    return next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name
    )


def v2_tab(tab: str):
    """(do_train, field names, field defaults, architecture dropdown) of a v2 tab."""
    _, architecture, names, components = _v2_blocks(tab)
    return v2_entry(tab, "do_train"), names, [c.value for c in components], architecture


def v1_argv(tab: str, merged: dict, accelerate: str) -> tuple[list[str], dict]:
    harness = layer1.harness(tab)
    case = layer1.Case(tab, "smoke", overrides=tuple(merged.items()))
    return layer1.print_command(
        tab, layer1._gui_values(harness, case), accelerate=accelerate
    )


def v2_form(tab: str, merged: dict) -> dict:
    """The v2 form's values for `merged`. Picking the architecture in the form
    sets its defaults (ARCH_DEFAULTS); the case's own fields then override them."""
    _, names, defaults, _ = v2_tab(tab)
    return {
        **dict(zip(names, defaults)),
        **ARCH_DEFAULTS.get(v2_architecture(tab, merged), {}),
        **v2_values(tab, merged),
    }


def v2_argv(tab: str, merged: dict, accelerate: str) -> tuple[list[str], dict]:
    """(argv, run TOML) that v2's Print button builds for `merged`, launched
    with `accelerate` (v2 itself starts `uv run accelerate launch`)."""
    do_train, names, *_ = v2_tab(tab)
    architecture = v2_architecture(tab, merged)
    values = v2_form(tab, merged)
    captured = []
    backend = replace(
        run_preparation.SD_SCRIPTS_BACKEND, launcher=[accelerate, "launch"]
    )
    with (
        patch.object(run_preparation, "SD_SCRIPTS_BACKEND", backend),
        patch.object(
            tab_builder,
            "print_command_and_toml",
            lambda cmd, path: captured.append((cmd, path)),
        ),
    ):
        do_train(architecture, True, *[values[n] for n in names])
    assert captured, f"v2 built no command for {tab}: see the log"
    run_cmd, toml_path = captured[0]
    with open(toml_path, encoding="utf-8") as f:
        return [str(a) for a in run_cmd], toml.load(f)


def v2_make_samples(tab: str, merged: dict, accelerate: str, env: dict) -> list:
    """What the tab's Make sample images button shows for `merged`, with the
    LoRA field blank (the LoRA the form saves), launched with `accelerate` and
    in the environment `env`: a list of (image, file name)."""
    _, names, _, _ = v2_tab(tab)
    values = v2_form(tab, merged)
    backend = replace(sample_images.SD_SCRIPTS_BACKEND, launcher=[accelerate, "launch"])
    with (
        patch.object(sample_images, "SD_SCRIPTS_BACKEND", backend),
        patch.object(sample_images, "setup_environment", lambda: env),
    ):
        return v2_entry(tab, "do_make")(
            "", v2_architecture(tab, merged), *[values[n] for n in names]
        )
