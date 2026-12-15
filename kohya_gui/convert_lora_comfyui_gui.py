"""LoRA tools tab: convert a LoRA between the sd-scripts key layout and another one.

Runs sd-scripts' own converters in ``networks/``: ``convert_anima_lora_to_comfy.py``,
``convert_hunyuan_image_lora_to_comfy.py`` (both with ``--reverse`` for the way
back) and ``convert_flux_lora.py`` (ai-toolkit/Diffusers <-> sd-scripts; ComfyUI
already loads an sd-scripts FLUX LoRA, so FLUX has no ComfyUI direction).
"""

import os
import sys
from dataclasses import dataclass
from typing import Callable

import gradio as gr
from safetensors import safe_open

from .class_tool_runner import ToolRunner
from .common_gui import (
    get_file_path,
    get_saveasfilename_path,
    scriptdir,
    setup_environment,
)
from .custom_logging import setup_logging

log = setup_logging()

folder_symbol = "\U0001f4c2"  # 📂

PYTHON = sys.executable

runner = ToolRunner()

ANIMA_COMFY_PREFIXES = (
    "diffusion_model.",
    "text_encoders.qwen3_06b.transformer.model.",
)


@dataclass(frozen=True)
class Conversion:
    """One converter run: which script, how it takes its paths, what the output is called."""

    script: str
    suffix: str  # appended to the source name for the default output name
    extra_args: tuple = ()  # flags after the paths (or ``--src`` / ``--dst`` for FLUX)
    flag_paths: bool = False  # FLUX takes --src_path/--dst_path, the others positionals
    # Does the source hold the keys this converter reads? (checked before launch)
    reads_keys: Callable[[list], bool] = lambda keys: True


def _any_key(*parts, start=False):
    def check(keys):
        match = (lambda k, p: k.startswith(p)) if start else (lambda k, p: p in k)
        return any(match(k, p) for k in keys for p in parts)

    return check


CONVERSIONS = {
    "Anima: sd-scripts to ComfyUI": Conversion(
        "convert_anima_lora_to_comfy.py",
        "_comfy",
        reads_keys=_any_key("lora_unet_", "lora_te_", start=True),
    ),
    "Anima: ComfyUI back to sd-scripts": Conversion(
        "convert_anima_lora_to_comfy.py",
        "_sd-scripts",
        ("--reverse",),
        reads_keys=_any_key(*ANIMA_COMFY_PREFIXES, start=True),
    ),
    "HunyuanImage: sd-scripts to ComfyUI": Conversion(
        "convert_hunyuan_image_lora_to_comfy.py",
        "_comfy",
        reads_keys=_any_key("double_blocks", "single_blocks"),
    ),
    "HunyuanImage: ComfyUI back to sd-scripts": Conversion(
        "convert_hunyuan_image_lora_to_comfy.py",
        "_sd-scripts",
        ("--reverse",),
        reads_keys=_any_key("double_blocks", "single_blocks"),
    ),
    "FLUX: ai-toolkit (Diffusers) to sd-scripts": Conversion(
        "convert_flux_lora.py",
        "_sd-scripts",
        ("--src", "ai-toolkit", "--dst", "sd-scripts"),
        flag_paths=True,
        reads_keys=_any_key("transformer.", start=True),
    ),
    "FLUX: sd-scripts to ai-toolkit (Diffusers)": Conversion(
        "convert_flux_lora.py",
        "_ai-toolkit",
        ("--src", "sd-scripts", "--dst", "ai-toolkit"),
        flag_paths=True,
        reads_keys=_any_key(
            "lora_unet_double_blocks_", "lora_unet_single_blocks_", start=True
        ),
    ),
}

DEFAULT_CONVERSION = next(iter(CONVERSIONS))


def default_destination(src: str, conversion: str) -> str:
    """The sibling file ``<name><suffix>.safetensors`` next to the source."""
    stem, _ = os.path.splitext(src)
    return f"{stem}{CONVERSIONS[conversion].suffix}.safetensors"


def build_command(conversion: str, src: str, dst: str) -> list:
    """The argv list for one conversion (no shell, paths are single items)."""
    spec = CONVERSIONS[conversion]
    script = f"{scriptdir}/sd-scripts/networks/{spec.script}"
    if spec.flag_paths:
        return [PYTHON, script, *spec.extra_args, "--src_path", src, "--dst_path", dst]
    return [PYTHON, script, src, dst, *spec.extra_args]


def _same_file(a: str, b: str) -> bool:
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
        os.path.realpath(b)
    )


def check_inputs(conversion: str, src: str, dst: str) -> str | None:
    """Return why the conversion cannot start, or ``None`` when it can."""
    if conversion not in CONVERSIONS:
        return "Please choose a conversion"
    if not src:
        return "Please provide the source LoRA"
    if not os.path.isfile(src):
        return f"The source LoRA is not a file: {src}"
    if not src.lower().endswith(".safetensors"):
        return "The source LoRA must be a .safetensors file"
    if _same_file(src, dst):
        return "The output would overwrite the source LoRA: choose another file name"
    try:
        with safe_open(src, framework="pt") as f:
            keys = list(f.keys())
    except Exception as e:
        return f"The source LoRA cannot be read as safetensors: {e}"
    if not CONVERSIONS[conversion].reads_keys(keys):
        return (
            f"The source LoRA has no keys that '{conversion}' converts: "
            "check the conversion and the direction"
        )
    return None


def convert_lora(conversion, src, dst):
    src = (src or "").strip()
    dst = (dst or "").strip()
    if conversion in CONVERSIONS and src and not dst:
        dst = default_destination(src, conversion)
    elif dst and not dst.lower().endswith(".safetensors"):
        dst += ".safetensors"

    problem = check_inputs(conversion, src, dst)
    if problem:
        log.error(problem)
        return

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    run_cmd = build_command(conversion, src, dst)
    log.info(f"Executing command: {' '.join(run_cmd)}")

    returncode = runner.run(run_cmd, env=setup_environment())
    runner.report(log, returncode, "converting")
    if returncode == 0 and not runner.stopped:
        if os.path.isfile(dst):
            log.info(f"Converted LoRA saved to {dst}")
        else:
            log.error(f"The converter ended without writing {dst}, see the console")


###
# Gradio UI
###


def gradio_convert_lora_comfyui_tab(headless=False):
    with gr.Tab("Convert LoRA to ComfyUI"):
        lora_ext = gr.Textbox(value="*.safetensors", visible=False)
        lora_ext_name = gr.Textbox(value="LoRA model types", visible=False)
        gr.Markdown(
            "Convert a LoRA trained with sd-scripts to the key layout ComfyUI "
            "loads (Anima, HunyuanImage), or between the sd-scripts and "
            "ai-toolkit layouts (FLUX; ComfyUI loads an sd-scripts FLUX LoRA as it is). "
            "The way back from ComfyUI only works for a LoRA this converter made."
        )
        conversion = gr.Dropdown(
            label="Conversion",
            choices=list(CONVERSIONS),
            value=DEFAULT_CONVERSION,
            interactive=True,
        )
        with gr.Group(), gr.Row():
            src = gr.Textbox(
                label="Source LoRA (a .safetensors file)",
                placeholder="Path to the LoRA to convert",
                interactive=True,
            )
            button_src = gr.Button(
                folder_symbol,
                elem_id="open_folder_small",
                elem_classes=["tool"],
                visible=(not headless),
            )
            button_src.click(
                get_file_path,
                inputs=[src, lora_ext, lora_ext_name],
                outputs=src,
                show_progress=False,
            )
            dst = gr.Textbox(
                label="Save to (optional)",
                placeholder="Empty: next to the source, e.g. <name>_comfy.safetensors",
                interactive=True,
            )
            button_dst = gr.Button(
                folder_symbol,
                elem_id="open_folder_small",
                elem_classes=["tool"],
                visible=(not headless),
            )
            button_dst.click(
                get_saveasfilename_path,
                inputs=[dst, lora_ext, lora_ext_name],
                outputs=dst,
                show_progress=False,
            )

        with gr.Row():
            convert_button = gr.Button("Convert LoRA")
            runner.stop_button()

        convert_button.click(
            convert_lora,
            inputs=[conversion, src, dst],
            show_progress=False,
        )
