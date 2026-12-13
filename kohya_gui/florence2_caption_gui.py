import os
import sys

import gradio as gr

from .class_tool_runner import ToolRunner
from .common_gui import (
    create_refresh_button,
    get_folder_path,
    list_dirs,
    scriptdir,
    setup_environment,
)
from .custom_logging import setup_logging
from .redaction import redact_command

# Set up logging
log = setup_logging()

PYTHON = sys.executable

# Microsoft's models in the format transformers reads without remote code.
FLORENCE2_MODELS = [
    "florence-community/Florence-2-large",
    "florence-community/Florence-2-large-ft",
    "florence-community/Florence-2-base",
    "florence-community/Florence-2-base-ft",
]

DETAIL_CHOICES = [
    ("Short", "short"),
    ("Detailed", "detailed"),
    ("More detailed", "more_detailed"),
]

runner = ToolRunner()


def caption_images(
    image_folder,
    model,
    detail,
    batch_size,
    caption_extension,
    prefix,
    postfix,
    recursive,
    overwrite,
):
    if not image_folder or not os.path.isdir(image_folder):
        gr.Warning(f"Image folder is missing or not a folder: {image_folder!r}")
        return
    if not model:
        gr.Warning("Please choose a model.")
        return
    if not caption_extension or not caption_extension.strip():
        gr.Warning("Please provide an extension for the caption files.")
        return

    # --name=value: a typed text that starts with "-" is not read as an option.
    run_cmd = [
        PYTHON,
        os.path.join(scriptdir, "tools", "caption_florence2.py"),
        os.path.abspath(image_folder),
        f"--model={model.strip()}",
        f"--detail={detail}",
        f"--batch_size={int(batch_size or 1)}",
        f"--caption_extension={caption_extension}",
        f"--prefix={prefix or ''}",
        f"--postfix={postfix or ''}",
    ]
    if recursive:
        run_cmd.append("--recursive")
    if overwrite:
        run_cmd.append("--overwrite")

    log.info(f"Executing command: {redact_command(run_cmd)}")
    returncode = runner.run(run_cmd, env=setup_environment())
    runner.report(log, returncode, "captioning")
    if returncode == 0:
        gr.Info("Florence-2 captioning done.")
    elif not runner.stopped:
        gr.Warning("Florence-2 captioning failed, see the console.")


###
# Gradio UI
###


def gradio_florence2_caption_gui_tab(headless=False):
    current_train_dir = os.path.join(scriptdir, "data")

    def list_train_dirs(path):
        nonlocal current_train_dir
        current_train_dir = path
        return list(list_dirs(path))

    with gr.Tab("Florence-2 Captioning"):
        gr.Markdown(
            "This utility uses Florence-2 to write natural-language captions, the "
            "kind Flux, SD3 and other models with a T5 or LLM text encoder are "
            "trained on. The model is downloaded on first use (base about 0.5 GB, "
            "large about 1.6 GB)."
        )
        with gr.Group(), gr.Row():
            image_folder = gr.Dropdown(
                label="Image folder to caption (containing the images to caption)",
                choices=[""] + list_train_dirs(current_train_dir),
                value="",
                interactive=True,
                allow_custom_value=True,
            )
            create_refresh_button(
                image_folder,
                lambda: None,
                lambda: {"choices": list_train_dirs(current_train_dir)},
                "open_folder_small",
            )
            image_folder_button = gr.Button(
                "📂",
                elem_id="open_folder_small",
                elem_classes=["tool"],
                visible=(not headless),
            )
            image_folder_button.click(
                get_folder_path,
                outputs=image_folder,
                show_progress=False,
            )
        with gr.Group(), gr.Row():
            model = gr.Dropdown(
                label="Model",
                choices=FLORENCE2_MODELS,
                value=FLORENCE2_MODELS[0],
                interactive=True,
                allow_custom_value=True,
                info="Hugging Face id or local folder, in the transformers format "
                "(not Microsoft's original files)",
            )
            detail = gr.Radio(
                label="Caption detail",
                choices=DETAIL_CHOICES,
                value="more_detailed",
                interactive=True,
                info="SD1.5 and SDXL read 75 tokens by default: Short or Detailed "
                "suits them better",
            )
            batch_size = gr.Number(
                label="Batch size",
                value=1,
                minimum=1,
                step=1,
                precision=0,
                interactive=True,
            )
        with gr.Group(), gr.Row():
            caption_extension = gr.Textbox(
                label="Caption file extension",
                placeholder="Extension for caption file (e.g., .caption, .txt)",
                value=".txt",
                interactive=True,
            )
            prefix = gr.Textbox(
                label="Prefix to add to the caption",
                placeholder="(Optional)",
                interactive=True,
            )
            postfix = gr.Textbox(
                label="Postfix to add to the caption",
                placeholder="(Optional)",
                interactive=True,
            )
        with gr.Row():
            recursive = gr.Checkbox(
                label="Recursive",
                value=False,
                info="Also caption the images in subfolders",
            )
            overwrite = gr.Checkbox(
                label="Overwrite existing captions",
                value=False,
                info="Off: images that already have a caption file are skipped",
            )
        with gr.Row():
            caption_button = gr.Button("Caption images", variant="primary")
            runner.stop_button()

        caption_button.click(
            caption_images,
            inputs=[
                image_folder,
                model,
                detail,
                batch_size,
                caption_extension,
                prefix,
                postfix,
                recursive,
                overwrite,
            ],
            show_progress=False,
        )
