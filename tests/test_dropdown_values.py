"""Regression tests for GH issue #3160: Gradio 6 raises when a dropdown gets a
value that is not in its choices.

- finetune's open_configuration reset the Presets dropdown to "" (not a choice).
- the caption extension dropdown refused a typed extension such as `.txt-no`.
"""

import inspect
import unittest

import gradio as gr

from kohya_gui import finetune_gui, lora_gui
from kohya_gui.class_basic_training import BasicTraining
from kohya_gui.class_gui_config import KohyaSSGUIConfig


def find_dropdown(blocks: gr.Blocks, label: str) -> gr.Dropdown:
    return next(
        b
        for b in blocks.blocks.values()
        if isinstance(b, gr.Dropdown) and b.label == label
    )


def open_configuration_values(gui_module) -> tuple:
    """Call open_configuration with no file and no preset, as the GUI does when
    it only resets the fields; every other argument is a placeholder 0."""
    kwargs = {p: 0 for p in inspect.signature(gui_module.open_configuration).parameters}
    kwargs.update(ask_for_file=False, apply_preset=False, file_path="")
    return gui_module.open_configuration(**kwargs)


class TestPresetsDropdownAfterOpenConfiguration(unittest.TestCase):
    def check(self, gui_module, tab_fn):
        with gr.Blocks() as blocks:
            tab_fn(headless=True, config=KohyaSSGUIConfig())
        presets = find_dropdown(blocks, "Presets")
        params = [
            p
            for p in inspect.signature(gui_module.open_configuration).parameters
            if p not in ("ask_for_file", "apply_preset", "file_path")
        ]
        # values[0] is file_path, then one value per remaining parameter.
        value = open_configuration_values(gui_module)[
            1 + params.index("training_preset")
        ]
        # preprocess raises gr.Error for a value outside the choices.
        self.assertEqual(presets.preprocess(value), "none")

    def test_finetune(self):
        self.check(finetune_gui, finetune_gui.finetune_tab)

    def test_lora(self):
        self.check(lora_gui, lora_gui.lora_tab)


class TestCaptionExtensionDropdown(unittest.TestCase):
    def test_accepts_typed_extension(self):
        with gr.Blocks():
            caption_extension = BasicTraining(
                sdxl_checkbox=gr.Checkbox(), config=KohyaSSGUIConfig()
            ).caption_extension
        self.assertEqual(caption_extension.preprocess(".txt-no"), ".txt-no")


if __name__ == "__main__":
    unittest.main()
