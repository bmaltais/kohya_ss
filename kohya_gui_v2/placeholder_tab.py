import gradio as gr


def placeholder_tab() -> None:
    """Landing text of the preview tab; the training tabs are in
    kohya_gui_v2/tabs/."""
    gr.Markdown(
        "# kohya_gui_v2 (preview)\n\n"
        "This is the parallel, architecture-registry-based rewrite of the "
        "kohya_ss training GUI. It is under active development alongside "
        "the existing GUI (`kohya_gui.py`) and does not yet train models.\n\n"
        "See `docs/gui_v2.md` for what it covers."
    )
