"""`kohya_gui_v2/run_preparation.py`: a run gets files of its own, and a form
that cannot run is refused with a message instead of touching the page."""

from pathlib import Path

import pytest
import toml

from kohya_gui_v2.run_preparation import RunNotReady, prepare_run, write_run_toml
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY


def test_runs_in_one_folder_get_their_own_toml_and_prompt_file(tmp_path):
    # Written back to back, so within one second: the stamp alone would collide.
    paths = [
        write_run_toml({"sample_prompts": f"prompt {i}"}, str(tmp_path), "lora")
        for i in range(3)
    ]
    assert len(set(paths)) == 3
    prompt_files = set()
    for i, path in enumerate(paths):
        prompt_file = Path(toml.load(path)["sample_prompts"])
        assert prompt_file.stem == Path(path).stem
        assert prompt_file.read_text(encoding="utf-8") == f"prompt {i}"
        prompt_files.add(prompt_file)
    assert len(prompt_files) == 3


def test_a_form_without_a_model_is_refused_with_a_message():
    values = {spec.name: spec.default for spec in LORA_REGISTRY}
    with pytest.raises(RunNotReady) as refused:
        prepare_run(
            LORA_REGISTRY,
            values,
            arch_key="sd15",
            training_type="lora",
            arch_scripts={"sd15": "train_network.py"},
            required_cli_fields=None,
            headless=True,
        )
    assert "missing required field(s)" in refused.value.message
