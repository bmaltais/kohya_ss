"""LoRA tools tab: convert a LoRA between the sd-scripts key layout and another one.

Runs sd-scripts' own converters in ``networks/``: ``convert_anima_lora_to_comfy.py``,
``convert_hunyuan_image_lora_to_comfy.py`` (both with ``--reverse`` for the way
back) and ``convert_flux_lora.py`` (ai-toolkit/Diffusers <-> sd-scripts; ComfyUI
already loads an sd-scripts FLUX LoRA, so FLUX has no ComfyUI direction).
"""

import os
import re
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

# Module names HunyuanImage's script renames. Its --reverse swaps the pairs with a
# plain str.replace, so the short ComfyUI name inside a long sd-scripts name
# (img_mod_lin in img_mod_linear) is damaged: each direction must only see its own form.
HUNYUAN_SD_SCRIPTS_NAMES = (
    "img_mlp_fc1",
    "img_mlp_fc2",
    "img_mod_linear",
    "txt_mlp_fc1",
    "txt_mlp_fc2",
    "txt_mod_linear",
    "modulation_linear",
)
HUNYUAN_COMFY_NAMES = (
    "img_mlp_0",
    "img_mlp_2",
    "img_mod_lin",
    "txt_mlp_0",
    "txt_mlp_2",
    "txt_mod_lin",
    "modulation_lin",
)
HUNYUAN_BLOCK = re.compile(
    r"lora_unet_(double|single)_blocks_\d+_(?P<module>[^.]+)\..+"
)

# The modules convert_flux_lora.py reads (19 double and 38 single blocks), as the
# script lists them. Anything else would be dropped with a warning and exit code 0.
_DOUBLE = r"(\d|1[0-8])"
_SINGLE = r"(\d|[12]\d|3[0-7])"
FLUX_AI_TOOLKIT_KEY = re.compile(
    rf"transformer\.(transformer_blocks\.{_DOUBLE}\."
    r"(attn\.(to_[qkv]|add_[qkv]_proj|to_out\.0|to_add_out)"
    r"|ff\.net\.0\.proj|ff\.net\.2|ff_context\.net\.0\.proj|ff_context\.net\.2"
    r"|norm1\.linear|norm1_context\.linear)"
    rf"|single_transformer_blocks\.{_SINGLE}\."
    r"(attn\.to_[qkv]|proj_mlp|proj_out|norm\.linear))"
    r"\.lora_[AB]\.weight"
)
FLUX_SD_SCRIPTS_KEY = re.compile(
    rf"lora_unet_(double_blocks_{_DOUBLE}_(img|txt)_(attn_proj|attn_qkv|mlp_0|mlp_2|mod_lin)"
    rf"|single_blocks_{_SINGLE}_(linear1|linear2|modulation_lin))"
    r"\.(lora_down\.weight|lora_up\.weight|alpha)"
)


@dataclass(frozen=True)
class Conversion:
    """One converter run: which script, how it takes its paths, what the output is called."""

    script: str
    suffix: str  # appended to the source name for the default output name
    # Is this source key one the converter handles, in the layout it reads?
    # Checked for every key before launch: the scripts keep, drop or damage
    # the others and still exit 0.
    handles: Callable[[str], bool]
    extra_args: tuple = ()  # flags after the paths (or ``--src`` / ``--dst`` for FLUX)
    flag_paths: bool = False  # FLUX takes --src_path/--dst_path, the others positionals


def _starts_with(*prefixes):
    return lambda key: key.startswith(prefixes)


def _hunyuan_block_without(other_layout_names):
    """A HunyuanImage block key that is not in the layout the script does not read."""

    def handles(key):
        match = HUNYUAN_BLOCK.fullmatch(key)
        return bool(match) and not match["module"].endswith(other_layout_names)

    return handles


CONVERSIONS = {
    "Anima: sd-scripts to ComfyUI": Conversion(
        "convert_anima_lora_to_comfy.py",
        "_comfy",
        _starts_with("lora_unet_", "lora_te_"),
    ),
    "Anima: ComfyUI back to sd-scripts": Conversion(
        "convert_anima_lora_to_comfy.py",
        "_sd-scripts",
        _starts_with(*ANIMA_COMFY_PREFIXES),
        ("--reverse",),
    ),
    "HunyuanImage: sd-scripts to ComfyUI": Conversion(
        "convert_hunyuan_image_lora_to_comfy.py",
        "_comfy",
        _hunyuan_block_without(HUNYUAN_COMFY_NAMES),
    ),
    "HunyuanImage: ComfyUI back to sd-scripts": Conversion(
        "convert_hunyuan_image_lora_to_comfy.py",
        "_sd-scripts",
        _hunyuan_block_without(HUNYUAN_SD_SCRIPTS_NAMES),
        ("--reverse",),
    ),
    "FLUX: ai-toolkit (Diffusers) to sd-scripts": Conversion(
        "convert_flux_lora.py",
        "_sd-scripts",
        FLUX_AI_TOOLKIT_KEY.fullmatch,
        ("--src", "ai-toolkit", "--dst", "sd-scripts"),
        flag_paths=True,
    ),
    "FLUX: sd-scripts to ai-toolkit (Diffusers)": Conversion(
        "convert_flux_lora.py",
        "_ai-toolkit",
        FLUX_SD_SCRIPTS_KEY.fullmatch,
        ("--src", "sd-scripts", "--dst", "ai-toolkit"),
        flag_paths=True,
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
    handles = CONVERSIONS[conversion].handles
    unhandled = sorted(k for k in keys if not handles(k))
    if unhandled or not keys:
        shown = ", ".join(unhandled[:3]) + (", ..." if len(unhandled) > 3 else "")
        return (
            f"'{conversion}' cannot convert {len(unhandled)} of the {len(keys)} "
            f"keys of the source LoRA ({shown}): they would be dropped or "
            "renamed wrongly. Check the conversion and the direction"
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
    with gr.Tab("Convert LoRA format"):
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
