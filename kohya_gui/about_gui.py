import gradio as gr


def about_tab(release_info: str, readme_content: str) -> None:
    """About tab: release information and the (sanitized) README, shared by both GUIs."""
    gr.Markdown(f"kohya_ss GUI release {release_info}")
    with gr.Tab("README"):
        gr.Markdown(readme_content)
