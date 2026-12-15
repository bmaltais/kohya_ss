"""LoRA tools tab: merge checkpoints of one training run into an EMA-smoothed LoRA.

Runs sd-scripts' ``networks/lora_post_hoc_ema.py``. The script takes a list of
checkpoint files (``path...``) and merges them oldest to newest; it sorts them by
modification time unless ``--no_sort`` is given. The tab mirrors that: one path
per line in a text box, in the order they should be merged when "Merge in the
order listed" is on. Lines may hold a ``*`` pattern (Windows has no shell to
expand it), expanded here in name order.
"""

import glob
import os
import sys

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

DEFAULT_BETA = 0.95


def expand_paths(text: str) -> list:
    """One checkpoint path per line.

    A line naming an existing file is taken literally (``epoch[1].safetensors``
    is a file, not a pattern). Otherwise a line with glob characters expands in
    name order; one that matches nothing stays as written, so ``check_inputs``
    refuses the run naming it instead of the checkpoint silently vanishing.
    """
    paths = []
    for line in (text or "").splitlines():
        line = line.strip().strip('"')
        if not line:
            continue
        matches = []
        if not os.path.isfile(line) and glob.has_magic(line):
            matches = sorted(glob.glob(line))
        paths.extend(matches or [line])
    unique = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def merge_order(paths: list, no_sort: bool) -> list:
    """The order the script merges in: modification time, or as listed."""
    if no_sort:
        return list(paths)
    return sorted(paths, key=os.path.getmtime)


def default_destination(paths: list, no_sort: bool) -> str:
    """``<newest checkpoint>_ema.safetensors`` next to the last file merged."""
    last = merge_order(paths, no_sort)[-1]
    stem, _ = os.path.splitext(last)
    return f"{stem}_ema.safetensors"


def _same_file(a: str, b: str) -> bool:
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
        os.path.realpath(b)
    )


def build_command(paths, dst, no_sort, beta, beta2, sigma_rel) -> list:
    """The argv list (no shell, every path is one item). Unset numbers are not sent."""
    run_cmd = [PYTHON, f"{scriptdir}/sd-scripts/networks/lora_post_hoc_ema.py"]
    run_cmd += list(paths)
    run_cmd += ["--output_file", dst]
    if no_sort:
        run_cmd.append("--no_sort")
    if sigma_rel is not None:
        # the script ignores beta and beta2 when sigma_rel is given
        run_cmd += ["--sigma_rel", str(sigma_rel)]
    else:
        run_cmd += ["--beta", str(beta)]
        if beta2 is not None:
            run_cmd += ["--beta2", str(beta2)]
    return run_cmd


def check_inputs(paths, dst, beta, beta2, sigma_rel) -> str | None:
    """Return why the merge cannot start, or ``None`` when it can."""
    if not paths:
        return "Please list the LoRA checkpoints to merge, one path per line"
    if len(paths) < 2:
        return (
            "Please list at least two LoRA checkpoints: an EMA of one file is that file"
        )
    for path in paths:
        if not os.path.isfile(path):
            return f"Not a file: {path}"
        if not path.lower().endswith(".safetensors"):
            return f"LoRA checkpoints must be .safetensors files: {path}"
        try:
            with safe_open(path, framework="pt"):
                pass
        except Exception as e:
            return f"Cannot read {path} as safetensors: {e}"
    for path in paths:
        if _same_file(path, dst):
            return "The output would overwrite a checkpoint: choose another file name"
    if sigma_rel is not None:
        if sigma_rel <= 0:
            return "sigma_rel must be greater than 0"
    else:
        for name, value in (("beta", beta), ("beta2", beta2)):
            if value is not None and not 0 <= value <= 1:
                return f"{name} must be between 0 and 1"
        if beta is None:
            return "Please set beta, or sigma_rel"
    return None


def merge_lora_post_hoc_ema(files, dst, no_sort, beta, beta2, sigma_rel):
    paths = expand_paths(files)
    dst = (dst or "").strip()
    if paths and all(os.path.isfile(p) for p in paths):
        if not dst:
            dst = default_destination(paths, no_sort)
        elif not dst.lower().endswith(".safetensors"):
            dst += ".safetensors"

    problem = check_inputs(paths, dst, beta, beta2, sigma_rel)
    if problem:
        log.error(problem)
        return

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    run_cmd = build_command(paths, dst, no_sort, beta, beta2, sigma_rel)
    log.info(f"Executing command: {' '.join(run_cmd)}")

    returncode = runner.run(run_cmd, env=setup_environment())
    runner.report(log, returncode, "merging")
    if returncode == 0 and not runner.stopped:
        if os.path.isfile(dst):
            log.info(f"EMA LoRA saved to {dst}")
        else:
            log.error(f"The merge ended without writing {dst}, see the console")


###
# Gradio UI
###


def add_file(files, picked):
    """Append the picked checkpoint to the list (a cancelled dialog adds nothing)."""
    if not picked or picked in expand_paths(files):
        return files
    return f"{files.rstrip()}\n{picked}".lstrip("\n")


def pick_checkpoint(files, lora_ext, lora_ext_name):
    return add_file(files, get_file_path("", lora_ext, lora_ext_name))


def gradio_lora_post_hoc_ema_tab(headless=False):
    with gr.Tab("LoRA post-hoc EMA"):
        lora_ext = gr.Textbox(value="*.safetensors", visible=False)
        lora_ext_name = gr.Textbox(value="LoRA model types", visible=False)
        gr.Markdown(
            "Merge several checkpoints of **one** training run into one LoRA with an "
            "exponential moving average (Post-Hoc EMA). Checkpoints near the end of "
            "a run fluctuate; their average is often steadier than the last one. "
            "CPU only, no base model needed. List the checkpoints saved during "
            "training (`--save_every_n_epochs` / `--save_every_n_steps`)."
        )
        with gr.Row():
            files = gr.Textbox(
                label="LoRA checkpoints (one path per line, * allowed)",
                placeholder="/path/my_lora-000016.safetensors\n/path/my_lora-000018.safetensors",
                lines=5,
                interactive=True,
                scale=9,
            )
            button_files = gr.Button(
                folder_symbol,
                elem_id="open_folder_small",
                elem_classes=["tool"],
                visible=(not headless),
            )
            button_files.click(
                pick_checkpoint,
                inputs=[files, lora_ext, lora_ext_name],
                outputs=files,
                show_progress=False,
            )
        no_sort = gr.Checkbox(
            label="Merge in the order listed",
            value=False,
            info="Off: oldest to newest by file modification time. Turn on when the "
            "times are not in training order (for example after copying the files).",
        )
        with gr.Row():
            beta = gr.Number(
                label="beta",
                value=DEFAULT_BETA,
                minimum=0,
                maximum=1,
                info="Decay rate. Higher keeps more of the older checkpoints.",
            )
            beta2 = gr.Number(
                label="beta2 (optional)",
                value=None,
                minimum=0,
                maximum=1,
                info="Decay rate at the last file; beta moves linearly to it.",
            )
            sigma_rel = gr.Number(
                label="sigma_rel (optional)",
                value=None,
                minimum=0,
                info="Power Function EMA (try 0.05 to 0.25). When set, beta and "
                "beta2 are ignored.",
            )
        with gr.Group(), gr.Row():
            dst = gr.Textbox(
                label="Save to (optional)",
                placeholder="Empty: next to the newest checkpoint, as <name>_ema.safetensors",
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
            merge_button = gr.Button("Merge checkpoints (EMA)")
            runner.stop_button()

        merge_button.click(
            merge_lora_post_hoc_ema,
            inputs=[files, dst, no_sort, beta, beta2, sigma_rel],
            show_progress=False,
        )
