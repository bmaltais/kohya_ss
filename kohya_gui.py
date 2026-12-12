import contextlib

import gradio as gr

from kohya_gui.about_gui import about_tab
from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.dreambooth_gui import dreambooth_tab
from kohya_gui.finetune_gui import finetune_tab
from kohya_gui.textual_inversion_gui import ti_tab
from kohya_gui.utilities import utilities_tab
from kohya_gui.lora_gui import lora_tab
from kohya_gui.leco_gui import leco_tab
from kohya_gui.anima_lllite_gui import anima_lllite_tab
from kohya_gui.class_lora_tab import LoRATools
from kohya_gui.settings_gui import settings_tab
from kohya_gui.custom_logging import setup_logging
from kohya_gui.launcher_common import (
    build_launch_params,
    initialize_arg_parser,
    launch_ui,
    prepare_startup,
)
from kohya_gui.offline_assets import build_offline_theme, sanitize_readme_for_about


# Function to read file content, suppressing any FileNotFoundError
def read_file_content(file_path):
    with contextlib.suppress(FileNotFoundError):
        with open(file_path, "r", encoding="utf8") as file:
            return file.read()
    return ""


# Function to initialize the Gradio UI interface
def initialize_ui_interface(
    config, config_file_path, headless, release_info, readme_content
):
    # Load custom CSS if available
    css = read_file_content("./assets/style.css")
    # Positions the hover-revealed `info=` tooltip (see assets/style.css);
    # always injected, unlike add_javascript() below which only fires when
    # --language is set. The initial enabled/disabled state comes from the
    # Settings tab's persisted config.toml value; the checkbox there
    # live-updates window.KOHYA_INFO_TOOLTIP_ENABLED via its own js= handler.
    enable_info_tooltip = config.get("settings.enable_info_tooltip", True)
    info_tooltip_js = read_file_content("./assets/js/info_tooltip.js")
    icon_button_titles_js = read_file_content("./assets/js/icon_button_titles.js")
    head = (
        f'<script type="text/javascript">window.KOHYA_INFO_TOOLTIP_ENABLED = {str(enable_info_tooltip).lower()};</script>'
        f'<script type="text/javascript">{info_tooltip_js}</script>'
        f'<script type="text/javascript">{icon_button_titles_js}</script>'
    )
    # Gradio 6 moved app-level shell params (css/head/theme) from Blocks() to
    # launch(); keep them bundled here so launch sites stay in sync.
    theme = build_offline_theme()
    shell_params = {"css": css, "head": head, "theme": theme}

    # Create the main Gradio Blocks interface (no analytics)
    ui_interface = gr.Blocks(
        title=f"Kohya_ss GUI {release_info}",
        analytics_enabled=False,
    )
    with ui_interface:
        # Create tabs for different functionalities
        with gr.Tab("Dreambooth"):
            (
                train_data_dir_input,
                reg_data_dir_input,
                output_dir_input,
                logging_dir_input,
            ) = dreambooth_tab(headless=headless, config=config)
        with gr.Tab("LoRA"):
            lora_tab(headless=headless, config=config)
        with gr.Tab("LECO"):
            leco_tab(headless=headless, config=config)
        with gr.Tab("Anima LLLite"):
            anima_lllite_tab(headless=headless, config=config)
        with gr.Tab("Textual Inversion"):
            ti_tab(headless=headless, config=config)
        with gr.Tab("Finetuning"):
            finetune_tab(headless=headless, config=config)
        with gr.Tab("Utilities"):
            # Utilities tab requires inputs from the Dreambooth tab
            utilities_tab(
                train_data_dir_input=train_data_dir_input,
                reg_data_dir_input=reg_data_dir_input,
                output_dir_input=output_dir_input,
                logging_dir_input=logging_dir_input,
                headless=headless,
                config=config,
            )
            with gr.Tab("LoRA"):
                _ = LoRATools(headless=headless)
        with gr.Tab("Settings"):
            settings_tab(config=config, config_file_path=config_file_path)
        with gr.Tab("About"):
            # About tab to display release information and README content
            about_tab(release_info, readme_content)

        # Display release information in a div element
        gr.Markdown(f"<div class='ver-class'>{release_info}</div>")

    return ui_interface, shell_params


# Function to configure and launch the UI
def UI(**kwargs):
    headless = prepare_startup(kwargs)

    # Load release and README information
    release_info = read_file_content("./.release")
    # Strip remote badges/images so About does not fetch third-party hosts.
    readme_content = sanitize_readme_for_about(read_file_content("./README.md"))

    # Load configuration from the specified file
    config_file_path = kwargs.get("config") or "./config.toml"
    config = KohyaSSGUIConfig(config_file_path=config_file_path)
    if config.is_config_loaded():
        log.info(f"Loaded default GUI values from '{config_file_path}'...")

    # Initialize the Gradio UI interface (shell css/head/theme come back for launch)
    ui_interface, shell_params = initialize_ui_interface(
        config,
        config_file_path,
        headless,
        release_info,
        readme_content,
    )

    launch_ui(
        ui_interface, build_launch_params(kwargs, config.allowed_paths, shell_params)
    )


if __name__ == "__main__":
    # Initialize argument parser and parse arguments
    parser = initialize_arg_parser()
    args = parser.parse_args()

    # Set up logging based on the debug flag
    log = setup_logging(debug=args.debug)

    # Launch the UI with the provided arguments
    UI(**vars(args))
