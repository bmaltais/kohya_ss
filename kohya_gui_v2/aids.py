"""v1's newcomer aids on the v2 tabs: which tab has which, and the pieces.

The tables are the one place for the facts (they follow v1: a Dataset
Preparation accordion on LoRA, DreamBooth and Textual Inversion, a Presets
dropdown on LoRA and Finetune, Tensorboard buttons on the tabs that write logs).
The widgets themselves are v1's, called as they are. The exception is the
Finetune tab's Dataset Preparation (`finetune_prep.py`): v1 builds that tab's
metadata JSON hidden inside Start, v2 has a button for it.
"""

import os

import gradio as gr

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.class_tensorboard import TensorboardManager
from kohya_gui.common_gui import list_presets, scriptdir
from kohya_gui.dataset_balancing_gui import gradio_dataset_balancing_tab
from kohya_gui.dreambooth_folder_creation_gui import (
    gradio_dreambooth_folder_creation_tab,
)

from .finetune_prep import build_finetune_preparation

TENSORBOARD_TYPES = ("lora", "dreambooth", "finetune", "textual_inversion")
# training type -> its folder under presets/
PRESET_FOLDERS = {"lora": "lora", "finetune": "finetune"}
NO_PRESET = "none"

PRESETS_ROOT = os.path.join(scriptdir, "presets")


def preset_choices(training_type: str) -> list:
    """The Presets dropdown's choices ("none" first); empty when the tab has none."""
    folder = PRESET_FOLDERS.get(training_type)
    if folder is None:
        return []
    return [NO_PRESET] + list_presets(os.path.join(PRESETS_ROOT, folder))


def preset_path(training_type: str, name: str) -> str:
    """The JSON file of the preset `name` (a choice of `preset_choices`)."""
    return os.path.join(PRESETS_ROOT, PRESET_FOLDERS[training_type], f"{name}.json")


def build_folder_builder(components: dict, headless: bool, config) -> None:
    """v1's folder builder and dataset balancing, "Copy info" filling the tab's
    own train data, regularisation, output and logging folder fields."""
    gr.Markdown("This section provide Dreambooth tools to help setup your dataset...")
    gradio_dreambooth_folder_creation_tab(
        train_data_dir_input=components["train_data_dir"],
        reg_data_dir_input=components["reg_data_dir"],
        output_dir_input=components["output_dir"],
        logging_dir_input=components["logging_dir"],
        headless=headless,
        config=config if config is not None else KohyaSSGUIConfig(""),
    )
    gradio_dataset_balancing_tab(headless=headless)


# training type -> what its Dataset Preparation accordion holds
DATASET_PREPARATION_BUILDERS = {
    "lora": build_folder_builder,
    "dreambooth": build_folder_builder,
    "textual_inversion": build_folder_builder,
    "finetune": build_finetune_preparation,
}
DATASET_PREPARATION_TYPES = tuple(DATASET_PREPARATION_BUILDERS)


def build_dataset_preparation(
    training_type: str, components: dict, headless: bool, config
) -> None:
    """The tab's Dataset Preparation content. Call it inside the accordion."""
    DATASET_PREPARATION_BUILDERS[training_type](components, headless, config)


def build_tensorboard(components: dict, headless: bool) -> None:
    """v1's Start/Stop tensorboard buttons, fed by the logging directory field."""
    TensorboardManager(headless=headless, logging_dir=components["logging_dir"])
