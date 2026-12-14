import contextlib

import gradio as gr

from kohya_gui.about_gui import about_tab
from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.class_lora_tab import LoRATools
from kohya_gui.custom_logging import setup_logging
from kohya_gui.guides_gui import gradio_guides
from kohya_gui.launcher_common import (
    build_launch_params,
    initialize_arg_parser,
    launch_ui,
    log,
    prepare_startup,
)
from kohya_gui.offline_assets import build_offline_theme, sanitize_readme_for_about
from kohya_gui.settings_gui import settings_tab
from kohya_gui.utilities import utilities_tab

from kohya_gui_v2.queue_tab import build_queue_tab, training_queue
from kohya_gui_v2.tabs.anima_lllite_tab import anima_lllite_tab
from kohya_gui_v2.tabs.dreambooth_tab import dreambooth_tab
from kohya_gui_v2.tabs.finetune_tab import finetune_tab
from kohya_gui_v2.tabs.leco_tab import leco_tab
from kohya_gui_v2.tabs.lora_tab import lora_tab
from kohya_gui_v2.tabs.textual_inversion_tab import textual_inversion_tab


def read_file_content(file_path):
    with contextlib.suppress(FileNotFoundError):
        with open(file_path, "r", encoding="utf8") as file:
            return file.read()
    return ""


def initialize_ui_interface(
    config, release_info, headless=False, config_file_path=None, readme_content=""
):
    # v2 reuses the legacy stylesheet verbatim (tooltip reveal, folder-button
    # chrome, .styler/.ver-class fixes) so both GUIs render identically off
    # one source, then layers only v2-specific additions (section tints,
    # filter, row spacing) on top. Never fork the shared rules into a second,
    # independently-drifting copy.
    css = (
        read_file_content("./assets/style.css")
        + "\n"
        + read_file_content("./assets/style_v2.css")
    )

    # Same hover-info tooltip script the legacy GUI uses.
    enable_info_tooltip = True
    if config is not None:
        try:
            enable_info_tooltip = config.get("settings.enable_info_tooltip", True)
        except Exception:
            enable_info_tooltip = True
    info_tooltip_js = read_file_content("./assets/js/info_tooltip.js")
    # Live parameter filter (typing, the clear button, Esc), browser-side only.
    filter_js = read_file_content("./assets/js/v2_filter.js")
    # Tooltip and aria-label for the path-field Browse buttons (Gradio's
    # Button has no info= slot; the button's own text is its name). Delegated on
    # mouseover and focus -- like info_tooltip.js -- rather than a
    # DOMContentLoaded pass, since these buttons exist inside Gradio's
    # client-rendered tree, not the static head-injected HTML.
    path_browse_tooltip_js = """
function labelBrowseButton(e) {
    const btn = e.target.closest && e.target.closest(".v2-path-browse");
    if (btn && !btn.title) {
        const text = btn.classList.contains("v2-path-browse-folder")
            ? "Browse for a folder"
            : "Browse for a file";
        btn.title = text;
        btn.setAttribute("aria-label", text);
    }
}
document.addEventListener("mouseover", labelBrowseButton, true);
document.addEventListener("focusin", labelBrowseButton, true);
"""
    head = (
        f'<script type="text/javascript">'
        f"window.KOHYA_INFO_TOOLTIP_ENABLED = {str(bool(enable_info_tooltip)).lower()};"
        f"</script>"
        f'<script type="text/javascript">{info_tooltip_js}</script>'
        f'<script type="text/javascript">{path_browse_tooltip_js}</script>'
        f'<script type="text/javascript">{filter_js}</script>'
    )

    # Gradio 6 moved app-level shell params (css/head/theme) from Blocks() to
    # launch(); return them so UI() passes them there, as classic_ui.py does.
    shell_params = {"css": css, "head": head, "theme": build_offline_theme()}
    ui_interface = gr.Blocks(
        title=f"Kohya_ss GUI {release_info}",
        elem_classes=["v2-app"],
        analytics_enabled=False,
    )
    with ui_interface:
        with gr.Tab("LoRA"):
            lora_tab(headless=headless, config=config)

        with gr.Tab("DreamBooth"):
            _, dreambooth_names, dreambooth_fields = dreambooth_tab(
                headless=headless, config=config
            )

        with gr.Tab("Finetune"):
            finetune_tab(headless=headless, config=config)

        with gr.Tab("Textual Inversion"):
            textual_inversion_tab(headless=headless, config=config)

        with gr.Tab("LeCo"):
            leco_tab(headless=headless, config=config)

        with gr.Tab("Anima LLLite"):
            anima_lllite_tab(headless=headless, config=config)

        with gr.Tab("Queue"):
            build_queue_tab(training_queue, ui_interface)

        # v1's own Utilities, LoRA tools and Guides, called as they are. v1's
        # utilities_tab takes the folder fields of its DreamBooth tab, so it
        # gets the v2 DreamBooth tab's.
        folder_fields = dict(zip(dreambooth_names, dreambooth_fields))
        with gr.Tab("Utilities"):
            utilities_tab(
                train_data_dir_input=folder_fields["train_data_dir"],
                reg_data_dir_input=folder_fields["reg_data_dir"],
                output_dir_input=folder_fields["output_dir"],
                logging_dir_input=folder_fields["logging_dir"],
                headless=headless,
                config=config,
            )

        with gr.Tab("LoRA tools"):
            LoRATools(headless=headless)

        with gr.Tab("Guides"):
            with gr.Tab("LoRA"):
                gradio_guides("LoRA", "LoRA")
            with gr.Tab("Finetuning"):
                gradio_guides("Finetuning", "Finetuning")

        # v1's own Settings and About tabs, reused as they are.
        with gr.Tab("Settings"):
            settings_tab(
                config=config, config_file_path=config_file_path or "./config.toml"
            )

        with gr.Tab("About"):
            about_tab(release_info, readme_content)

        gr.Markdown(
            f"<div class='ver-class'>{release_info} - previous GUI: start with --classic</div>"
        )

    return ui_interface, shell_params


def UI(**kwargs):
    headless = prepare_startup(kwargs)

    release_info = read_file_content("./.release")
    # Strip remote badges/images so About does not fetch third-party hosts.
    readme_content = sanitize_readme_for_about(read_file_content("./README.md"))

    config_file_path = kwargs.get("config") or "./config.toml"
    config = KohyaSSGUIConfig(config_file_path=config_file_path)
    if config.is_config_loaded():
        log.info(f"Loaded default GUI values from '{config_file_path}'...")

    ui_interface, shell_params = initialize_ui_interface(
        config,
        release_info,
        headless=headless,
        config_file_path=config_file_path,
        readme_content=readme_content,
    )

    launch_ui(
        ui_interface, build_launch_params(kwargs, config.allowed_paths, shell_params)
    )


def main(argv=None):
    args = initialize_arg_parser().parse_args(argv)
    setup_logging(debug=args.debug)

    if args.classic:
        from kohya_gui.classic_ui import UI as classic_UI

        classic_UI(**vars(args))
    else:
        UI(**vars(args))


if __name__ == "__main__":
    main()
