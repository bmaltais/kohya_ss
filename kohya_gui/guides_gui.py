import os

import gradio as gr

from .common_gui import scriptdir


def gradio_guides(name: str, doc_folder: str):
    """The Guides text of a training family: an intro line, then the family's
    `docs/<doc_folder>/top_level.md` when the file exists."""
    gr.Markdown(f"This section provide Various {name} guides and information...")
    top_level_path = os.path.join(scriptdir, "docs", doc_folder, "top_level.md")
    if os.path.exists(top_level_path):
        with open(top_level_path, "r", encoding="utf-8") as file:
            guides_top_level = file.read() + "\n"
        gr.Markdown(guides_top_level)
