"""Finetune tab, Dataset Preparation: a folder of images with caption files ->
the metadata JSON that fine-tuning trains from.

v1 ran two sd-scripts helpers hidden inside Start. v2 runs one, on its own
button, and puts the result in the tab's "Metadata JSON file" field:

- `finetune/merge_captions_to_metadata.py` reads `<image><caption extension>`
  for every image in the folder and writes `{"<image path>": {"caption": ...}}`.
  That is all the Finetune dataset (`library/finetuning_dataset.py`) needs, for
  every architecture: it reads `caption` (and optional `tags`, `image_size`).
- `finetune/prepare_buckets_latents.py` (v1's second step) is not run. In the
  pinned sd-scripts it loads the VAE and encodes every image, but the call that
  would save the latents (`save_latents_to_disk` in `library/caching.py`) is
  commented out, so no `.npz` is written; the only change to the JSON is a
  `train_resolution` key nothing reads. The trainers cache latents themselves
  (`cache_latents`, `cache_latents_to_disk`), per architecture.

The script merges into an existing output file, so entries of deleted images
or older captions would survive. It is therefore pointed at a fresh `.part`
file, and that replaces the real file only when it succeeded: a failed or
stopped run leaves the previous file as it was. Hand-added keys (`tags`) of the
old file are not carried over.
"""

import os
import sys
from typing import NamedTuple

import gradio as gr

from kohya_gui.class_tool_runner import ToolRunner
from kohya_gui.common_gui import scriptdir, setup_environment
from kohya_gui.custom_logging import setup_logging
from kohya_gui.image_formats import IMAGE_EXTENSIONS as _IMAGE_EXTENSIONS

log = setup_logging()

CAPTION_SCRIPT = os.path.join(
    scriptdir, "sd-scripts", "finetune", "merge_captions_to_metadata.py"
)
DEFAULT_CAPTION_EXTENSION = ".caption"  # v1's default, and the script's
DEFAULT_METADATA_NAME = "meta_cap.json"
# What sd-scripts' `glob_images_pathlib` looks for (its optional AVIF plug-in
# aside), compared as its globs are: with a lower and an upper case variant of
# each extension, matched ignoring case on Windows only.
IMAGE_EXTENSIONS = frozenset(
    variant for ext in _IMAGE_EXTENSIONS for variant in (ext, ext.upper())
)

runner = ToolRunner()


class Prepared(NamedTuple):
    path: str  # the metadata file written; "" when nothing was
    message: str  # what to tell the person, for a success and a failure alike


def normalize_caption_extension(extension: str) -> str:
    """`extension` with its leading dot; v1's ".caption" when it is blank."""
    extension = (extension or "").strip()
    if not extension:
        return DEFAULT_CAPTION_EXTENSION
    return extension if extension.startswith(".") else "." + extension


def caption_argv(image_dir: str, out_json: str, caption_extension: str) -> list:
    """The argv of the caption step. `image_dir` and `out_json` are absolute, so
    the image keys written to the JSON are absolute too (the dataset joins a
    relative key onto the image folder again)."""
    return [
        sys.executable,
        CAPTION_SCRIPT,
        "--caption_extension",
        caption_extension,
        "--full_path",
        image_dir,
        out_json,
    ]


def metadata_path(output_dir: str, metadata_file: str) -> str:
    """The file to write: the one typed, else `meta_cap.json` in the output
    directory. "" when neither is set."""
    metadata_file = (metadata_file or "").strip()
    if metadata_file:
        return os.path.abspath(metadata_file)
    output_dir = (output_dir or "").strip()
    return (
        os.path.abspath(os.path.join(output_dir, DEFAULT_METADATA_NAME))
        if output_dir
        else ""
    )


def find_problem(image_dir: str, caption_extension: str, out_file: str) -> str:
    """Why the caption step cannot run, in words for the person; "" when it can.

    Checked here because the script only fails with a traceback (and for a
    missing caption file only after it has read part of the folder).
    """
    if not image_dir:
        return (
            "Set Train data dir first (the folder with the images and their "
            "caption files)."
        )
    if not os.path.isdir(image_dir):
        return f"The image folder does not exist: {image_dir}"
    images = sorted(
        name
        for name in os.listdir(image_dir)
        if os.path.normcase(os.path.splitext(name)[1]) in IMAGE_EXTENSIONS
        and os.path.isfile(os.path.join(image_dir, name))
    )
    if not images:
        return (
            f"No images directly in {image_dir}. Point Train data dir at the folder "
            "that holds the images themselves, not at their parent."
        )
    missing = [
        name
        for name in images
        if not os.path.isfile(
            os.path.join(image_dir, os.path.splitext(name)[0] + caption_extension)
        )
    ]
    if missing:
        shown = ", ".join(missing[:3]) + (", ..." if len(missing) > 3 else "")
        return (
            f"{len(missing)} of {len(images)} images have no {caption_extension} "
            f"caption file next to them ({shown}). Add the captions, or change "
            "the Caption file extension."
        )
    if not out_file:
        return "Set the Output directory (or type a metadata file) to write the metadata to."
    if os.path.isdir(out_file):
        return f"The metadata file is a folder: {out_file}. Type a file name."
    folder = os.path.dirname(out_file)
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        return f"Cannot create the metadata folder {folder}: {exc}"
    if not os.access(folder, os.W_OK):
        return f"The metadata folder is not writable: {folder}"
    return ""


def prepare_metadata(
    image_dir: str,
    output_dir: str,
    caption_extension: str,
    metadata_file: str,
    tool_runner: ToolRunner | None = None,
) -> Prepared:
    """Run the caption step on the folder; see the module docstring."""
    tool_runner = tool_runner or runner
    image_dir = (image_dir or "").strip()
    image_dir = os.path.abspath(image_dir) if image_dir else ""
    caption_extension = normalize_caption_extension(caption_extension)
    out_file = metadata_path(output_dir, metadata_file)
    problem = find_problem(image_dir, caption_extension, out_file)
    if problem:
        log.error(problem)
        return Prepared("", problem)

    # The pid keeps two GUIs that write the same file apart. An old `.part` (a
    # killed GUI) must go: the script would merge into it.
    part = f"{out_file}.{os.getpid()}.part"
    if os.path.exists(part):
        os.remove(part)
    run_cmd = caption_argv(image_dir, part, caption_extension)
    log.info(" ".join(run_cmd))
    returncode = tool_runner.run(run_cmd, env=setup_environment())
    tool_runner.report(log, returncode, "preparing the metadata")
    if tool_runner.stopped or returncode != 0 or not os.path.isfile(part):
        if os.path.exists(part):
            os.remove(part)
        reason = (
            "Stopped."
            if tool_runner.stopped
            else f"The caption step failed (exit code {returncode}); see the console."
        )
        return Prepared("", f"{reason} The Metadata JSON file field was not changed.")
    try:
        os.replace(part, out_file)
    except OSError as exc:  # read-only, or open in another program (Windows)
        os.remove(part)
        return Prepared("", f"Cannot replace {out_file}: {exc}")
    return Prepared(out_file, f"Wrote {out_file} and set it as the Metadata JSON file.")


def build_finetune_preparation(components: dict, headless: bool, config) -> None:
    """The accordion's content: a file field, Prepare and Stop. The image
    folder, caption extension and output directory are the tab's own fields.
    `headless` and `config` are unused (no Browse button, nothing saved); they
    are the signature of every builder in `aids.DATASET_PREPARATION_BUILDERS`."""
    gr.Markdown(
        "Builds the metadata JSON that fine-tuning trains from: one caption per "
        "image, read from the caption file next to it (Caption file extension). "
        "Uses Train data dir, Caption file extension and Output directory above, "
        "then fills the Metadata JSON file field. Running it again replaces the "
        "file."
    )
    metadata_file = gr.Textbox(
        label="Metadata file to write",
        placeholder=f"Default: {DEFAULT_METADATA_NAME} in the Output directory",
        info="A full file path, to write the metadata somewhere else.",
    )
    with gr.Row():
        prepare = gr.Button("Prepare metadata", variant="primary")
        runner.stop_button()

    def do_prepare(image_dir, output_dir, caption_extension, metadata_file):
        result = prepare_metadata(
            image_dir, output_dir, caption_extension, metadata_file
        )
        if not result.path:
            gr.Warning(result.message)
            return gr.update()
        gr.Info(result.message)
        return gr.Textbox(value=result.path)

    prepare.click(
        do_prepare,
        inputs=[
            components["train_data_dir"],
            components["output_dir"],
            components["caption_extension"],
            metadata_file,
        ],
        outputs=[components["in_json"]],
        show_progress=False,
    )
