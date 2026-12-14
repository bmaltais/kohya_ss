import gradio as gr

from .basic_caption_gui import gradio_basic_caption_gui_tab
from .convert_model_gui import gradio_convert_model_tab
from .blip2_caption_gui import gradio_blip2_caption_gui_tab
from .florence2_caption_gui import gradio_florence2_caption_gui_tab
from .git_caption_gui import gradio_git_caption_gui_tab
from .wd14_caption_gui import gradio_wd14_caption_gui_tab
from .manual_caption_gui import gradio_manual_caption_gui_tab
from .group_images_gui import gradio_group_images_gui_tab
from .class_gui_config import KohyaSSGUIConfig


def utilities_tab(
    train_data_dir_input=gr.Dropdown(),
    reg_data_dir_input=gr.Dropdown(),
    output_dir_input=gr.Dropdown(),
    logging_dir_input=gr.Dropdown(),
    headless=False,
    config: KohyaSSGUIConfig = {},
):
    with gr.Tab("Captioning"):
        gr.Markdown(
            "BLIP (v1) captioning is not available: its sd-scripts code does not "
            "run on transformers 5. Use the Florence-2, BLIP2 or GIT captioning tabs "
            "instead."
        )
        gradio_basic_caption_gui_tab(headless=headless)
        gradio_florence2_caption_gui_tab(headless=headless)
        gradio_blip2_caption_gui_tab(headless=headless)
        gradio_git_caption_gui_tab(headless=headless)
        gradio_wd14_caption_gui_tab(headless=headless, config=config)
        gradio_manual_caption_gui_tab(headless=headless)
        from kohya_gui.kontext_manual_caption_gui import (
            gradio_kontext_manual_caption_gui_tab,
        )

        gradio_kontext_manual_caption_gui_tab(headless=headless)
    gradio_convert_model_tab(headless=headless)
    gradio_group_images_gui_tab(headless=headless)

    return (
        train_data_dir_input,
        reg_data_dir_input,
        output_dir_input,
        logging_dir_input,
    )
