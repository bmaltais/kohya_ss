"""LoRA tab, Make sample images: the images "Sample image generation during
training" makes, from a LoRA that is already trained.

`tools/sample_images.py` runs sd-scripts' own trainer for the form's
architecture with the LoRA loaded, makes the samples at step 0 and stops. This
module checks the form, builds that command, runs it and shows the new images.
It reuses the form as it is (model, precision, Sample prompts, Sample sampler);
nothing here is saved in the config.

The logic has no page in it: `prepare_sample_run` and `make_sample_images` are
tested with a fake runner, `build_make_sample_images` only wires them.
"""

from __future__ import annotations

import html
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import NamedTuple

import gradio as gr
from PIL import Image

from kohya_gui.command_runner import CommandRunner
from kohya_gui.common_gui import (
    get_any_file_path,
    require_writable_directory,
    scriptdir,
    setup_environment,
)
from kohya_gui.custom_logging import setup_logging
from kohya_gui.extra_args import extra_args_problem, split_extra_args
from kohya_gui.image_formats import is_image_file
from kohya_gui.redaction import is_secret_key
from kohya_gui.toml_dump import dump_toml

from .config_io import build_run_config
from .fields import FieldRegistry
from .registry import SD_SCRIPTS_BACKEND
from .run_preparation import (
    RunNotReady,
    _accelerate_launch_flags,
    _saved_as,
    with_prompt_file,
)
from .training_queue import TrainingQueue

log = setup_logging()

TOOL = os.path.join(scriptdir, "tools", "sample_images.py")
# One process, no dynamo, no extra accelerate arguments: sampling is one image
# batch on one device, whatever the training is set up to use.
_ACCELERATE_ONE_PROCESS = {
    "multi_gpu": False,
    "num_processes": 1,
    "num_machines": 1,
    "dynamo_backend": None,
    "dynamo_mode": None,
    "dynamo_use_fullgraph": False,
    "dynamo_use_dynamic": False,
    "extra_accelerate_launch_args": "",
}
HELP = (
    "Makes the sample images of this form with a LoRA you already trained, "
    "without training: the model, precision, Sample prompts and Sample sampler "
    "are the ones of this form."
)

# The one command that runs, so a second click, Stop and a page reload all see it.
runner = CommandRunner()


@dataclass(frozen=True)
class SampleRun:
    """What a launch needs, fixed when the form was checked. The settings can
    hold arguments typed by the person, so they stay out of the repr."""

    lora: str
    sample_dir: str  # where the trainer puts the images
    script: str  # the architecture's sd-scripts script, by name
    run_config: dict = field(repr=False)
    launcher_args: tuple[str, ...] = field(repr=False)  # up to the script's name
    extra_args: tuple[str, ...] = field(repr=False)

    def command(self, private_dir: str) -> list[str]:
        """Write the run TOML and the prompt file into `private_dir` and return
        the command. Nothing of the person's output folder is touched."""
        run_config = with_prompt_file(self.run_config, private_dir, "prompts.txt")
        toml_path = os.path.join(private_dir, "run.toml")
        with open(toml_path, "w", encoding="utf-8") as f:
            dump_toml(run_config, f)
        return [
            *self.launcher_args,
            TOOL,
            self.script,
            "--lora",
            self.lora,
            "--work_dir",
            os.path.join(private_dir, "stub"),
            SD_SCRIPTS_BACKEND.config_file_flag,
            toml_path,
            *self.extra_args,  # last, so they win over the TOML, as in training
        ]


class SampleResult(NamedTuple):
    images: list | None  # (image, file name) of the new samples; None: nothing ran
    level: str  # "info" or "warning"
    message: str  # for a toast; user text is escaped


def prepare_sample_run(
    registry: FieldRegistry,
    values: dict,
    *,
    arch_key: str,
    arch_scripts: dict,
    headless: bool,
    lora_file: str,
) -> SampleRun:
    """Check `values` and `lora_file` ("" for the LoRA this form saves) and fix
    what the run needs. Raises `RunNotReady` with a message for the person.

    The image folder and the resolution are not required: the trainer is given a
    one-image dataset of its own.
    """
    if not str(values.get("pretrained_model_name_or_path") or "").strip():
        raise RunNotReady("Set Pretrained model name or path first.")
    output_dir = str(values.get("output_dir") or "").strip()
    if not output_dir:
        raise RunNotReady("Set the Output directory first.")
    if not require_writable_directory(output_dir, headless=headless):
        raise RunNotReady(
            f"The Output directory cannot be used: {html.escape(output_dir)}. "
            "The console has the details."
        )
    if not str(values.get("sample_prompts") or "").strip():
        raise RunNotReady(
            "Write the Sample prompts first (Samples section): they say what to draw."
        )
    problem = extra_args_problem(
        {"Additional parameters": values.get("additional_parameters")}
    )
    if problem:
        raise RunNotReady(problem)
    extra_args = split_extra_args(values.get("additional_parameters"))

    name, saved_to = _saved_as(values, extra_args)
    lora_file = (lora_file or "").strip()
    if lora_file:
        lora = os.path.abspath(lora_file)
        missing = (
            f"The LoRA file does not exist: {html.escape(lora)}. Pick another file."
        )
    else:
        extension = values.get("save_model_as") or "safetensors"
        lora = os.path.abspath(os.path.join(saved_to, f"{name}.{extension}"))
        missing = (
            f"The LoRA this form saves does not exist yet: {html.escape(lora)}. "
            "Train it first, or pick a file."
        )
    if not os.path.isfile(lora):
        raise RunNotReady(missing)

    run_config = {
        key: value
        for key, value in build_run_config(
            registry, values, arch_key=arch_key, training_type="lora"
        ).items()
        if not is_secret_key(key)  # sampling needs no token
    }
    launcher_args = list(SD_SCRIPTS_BACKEND.launcher) + _accelerate_launch_flags(
        {**values, **_ACCELERATE_ONE_PROCESS}
    )
    return SampleRun(
        lora=lora,
        sample_dir=os.path.join(saved_to, "sample"),
        script=arch_scripts.get(arch_key, next(iter(arch_scripts.values()))),
        run_config=run_config,
        launcher_args=tuple(launcher_args),
        extra_args=tuple(extra_args),
    )


def _listing(folder: str) -> set[str]:
    return set(os.listdir(folder)) if os.path.isdir(folder) else set()


def new_images(folder: str, before: set[str]) -> list:
    """(image, file name) of every image in `folder` that was not in `before`.
    The pictures are opened here: Gradio only serves files from its allowed
    paths, and the output folder is not one of them."""
    images = []
    for name in sorted(_listing(folder) - before):
        path = os.path.join(folder, name)
        if not is_image_file(path):
            continue
        try:
            with Image.open(path) as opened:
                opened.load()
                images.append((opened.copy(), name))
        except OSError:
            log.warning(f"Cannot open the sample image {path}")
    return images


def make_sample_images(
    run: SampleRun,
    queue: TrainingQueue,
    command_runner: CommandRunner | None = None,
) -> SampleResult:
    """Run the sampling and wait for it. Refused, with nothing started, while a
    sampling or any training runs: they share the GPU, and the training could
    run out of memory."""
    command_runner = command_runner or runner
    if command_runner.is_running():
        return SampleResult(
            None,
            "warning",
            "Sample images are already being made. Wait, or press Stop.",
        )
    private_dir = tempfile.mkdtemp(prefix="kohya_samples_")  # holds a token-free TOML
    try:
        before = _listing(run.sample_dir)
        argv = run.command(private_dir)
        if not queue.launch_direct(
            lambda: command_runner.start(argv, env=setup_environment()), alone=True
        ):
            return SampleResult(
                None,
                "warning",
                "A training is running. Wait for it to end, or stop it, then make "
                "the sample images.",
            )
        end = command_runner.wait_for_end()
    finally:
        shutil.rmtree(private_dir, ignore_errors=True)  # Windows may hold a file
    images = new_images(run.sample_dir, before)
    shown = html.escape(run.sample_dir)
    if end.stopped_by_user:
        message = "Stopped." + (" The images made before are shown." if images else "")
        return SampleResult(images, "warning", message)
    if end.returncode != 0 or not images:
        failure = (
            f"exit code {end.returncode}"
            if end.returncode != 0
            else "no images were made"
        )
        return SampleResult(
            images,
            "warning",
            f"Making sample images failed ({failure}). The console has the reason.",
        )
    return SampleResult(images, "info", f"Sample images saved in {shown}.")


def build_make_sample_images(
    inputs: list, prepare, headless: bool, queue: TrainingQueue
) -> None:
    """The accordion's content. `inputs` is the architecture and every field of
    the form; `prepare(lora_file, arch_key, *field_values)` is the tab's own
    check (`prepare_sample_run` on its values)."""
    gr.Markdown(HELP)
    with gr.Row(elem_classes=["v2-path-row"]):
        lora_file = gr.Textbox(
            label="LoRA file",
            placeholder="Blank: the LoRA this form saves",
            scale=1,
            elem_id="v2_lora_make_samples_file",
        )
        gr.Button(
            "Browse for a file",
            scale=0,
            min_width=0,
            visible=not headless,
            elem_classes=["v2-path-browse", "v2-path-browse-file"],
        ).click(
            get_any_file_path,
            inputs=[lora_file],
            outputs=[lora_file],
            show_progress=False,
        )
    with gr.Row():
        button_make = gr.Button(
            "Make sample images",
            variant="primary",
            elem_id="v2_lora_make_samples_button",
        )
        button_stop = gr.Button("Stop", variant="stop")
    gallery = gr.Gallery(
        label="Sample images", columns=4, object_fit="contain", interactive=False
    )

    def do_make(lora, *form):
        try:
            run = prepare(lora, *form)
        except RunNotReady as problem:
            if problem.message:
                gr.Warning(problem.message)
            return gr.skip()
        result = make_sample_images(run, queue)
        (gr.Info if result.level == "info" else gr.Warning)(result.message)
        return gr.skip() if result.images is None else result.images

    def do_stop():
        if not runner.kill():
            gr.Info("No sample images are being made.")

    # No concurrency limit: the default of one would queue a second click and run
    # it after the first. Unlimited, it reaches make_sample_images and is refused.
    button_make.click(
        do_make,
        inputs=[lora_file, *inputs],
        outputs=[gallery],
        show_progress="full",  # loading a model can take minutes
        concurrency_limit=None,
    )
    button_stop.click(do_stop, show_progress="hidden")
    queue.watch(runner, exclusive=True)
