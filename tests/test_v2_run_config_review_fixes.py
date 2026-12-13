"""Review findings on the v2 run config (Greptile on #3658, #3659, #3665, #3670).

Each block names the finding it pins: a dataset config that satisfies the
required image folder, sample prompts written only when the run TOML is built,
a warmup ratio that survives, a zero that reaches the trainer, and a path
without stray whitespace.
"""

import os
from pathlib import Path

import pytest
import test_preset_commands as layer1
import toml
from smoke import commands
from test_v2_v1_parity import TABS, run_toml

from kohya_gui.common_gui import resolve_lr_warmup_steps
from kohya_gui_v2.run_preparation import (
    missing_required_fields,
    with_prompt_file,
    write_run_toml,
)
from kohya_gui_v2.tab_builder import strip_path_values

DATA = layer1.REPO_ROOT / "tests" / "smoke" / "fixtures" / "img with spaces"


# --- #3658 tab_builder.py:598: a dataset config is the image folder -----------


@pytest.mark.parametrize(
    "tab", [t for t, (r, *_x) in TABS.items() if "train_data_dir" in r.names()]
)
def test_dataset_config_satisfies_the_image_folder(tab):
    registry, derive, _tt, arch = TABS[tab]
    values = {spec.name: spec.default for spec in registry}
    values.update(
        pretrained_model_name_or_path="/m/model.safetensors",
        output_dir="/o",
        resolution="512,512",
        train_data_dir="",
        dataset_config="/d/config.toml",
    )
    values.update(derive(values, arch))  # Anima LLLite sets train_data_dir to None
    assert missing_required_fields(registry, values) == []
    values["dataset_config"] = ""
    assert missing_required_fields(registry, values) == ["Image folder"]


# --- #3658 dreambooth_derivations.py:268 and lora_derivations.py:468 ----------

PROMPTS = "a photo of sks person --w 512 --h 512"


@pytest.mark.parametrize("tab", TABS)
def test_sample_prompts_stay_text_until_the_run_toml_is_written(tab, tmp_path):
    registry, derive, tt, arch = TABS[tab]
    if "sample_prompts" not in registry.names():
        pytest.skip("no sample prompts field")
    out = tmp_path / "out"
    values = {spec.name: spec.default for spec in registry}
    values.update(sample_prompts=PROMPTS, output_dir=str(out), architecture=arch)
    # Save, Open and every Print/Start derive again from what the form holds.
    for _ in range(2):
        values.update(derive(values, arch))
        assert values["sample_prompts"] == PROMPTS
    assert not out.exists(), "derive wrote into the output folder"

    config = run_toml(tab, arch, sample_prompts=PROMPTS, output_dir=str(out))
    assert config["sample_prompts"] == PROMPTS  # still the text: nothing written yet
    out.mkdir()
    path = write_run_toml(config, str(out), tt)
    prompt_file = out / "sample" / f"{Path(path).stem}.txt"
    assert prompt_file.read_text(encoding="utf-8") == PROMPTS
    assert toml.load(path)["sample_prompts"] == str(prompt_file)


@pytest.mark.parametrize("tab", ["lora", "dreambooth", "finetune", "textual_inversion"])
def test_print_writes_the_prompt_file_and_points_the_toml_at_it(tab, tmp_path):
    """Through the tab's own Print entry, after a second Print (the prompts must
    not turn into the file's path)."""
    out = tmp_path / "out"
    fields = {
        "pretrained_model_name_or_path": "/m/model.safetensors",
        "train_data_dir": str(DATA),
        "output_dir": str(out),
        "output_name": "x",
        "sample_prompts": PROMPTS,
        "sample_every_n_steps": 10,
    }
    for _ in range(2):
        argv, run_toml_ = commands.v2_argv(tab, fields, "accelerate")
        # The prompt file is named after the run's TOML, so each run has its own.
        toml_path = Path(argv[argv.index("--config_file") + 1])
        prompt_file = out / "sample" / f"{toml_path.stem}.txt"
        assert run_toml_["sample_prompts"] == str(prompt_file)
        assert prompt_file.read_text(encoding="utf-8") == PROMPTS


# --- #3658 dreambooth_derivations.py:146, #3670 wording.py:136: warmup ratio ----


@pytest.mark.parametrize(
    "steps, expected",
    [(0.1, 0.1), ("0.1", 0.1), (0.5, 0.5), (1, 1), ("100", 100), (10.0, 10), (0, 0)],
)
def test_warmup_fraction_is_kept_by_the_helper(steps, expected):
    result = resolve_lr_warmup_steps(0, steps)
    assert result == expected
    assert isinstance(result, float) == isinstance(expected, float)


@pytest.mark.parametrize("tab", ["lora", "dreambooth", "finetune", "textual_inversion"])
@pytest.mark.parametrize("typed", [0.1, "0.1"])
def test_warmup_ratio_reaches_the_run_toml(tab, typed):
    assert run_toml(tab, lr_warmup_steps=typed)["lr_warmup_steps"] == 0.1
    assert run_toml(tab, lr_warmup_steps=100)["lr_warmup_steps"] == 100


# --- #3665 lora_fields_generated.py:2598: a real zero -------------------------

# Fields where 0 means something the trainer's default does not: no gradient
# clipping (default 1.0), no regularisation loss (1.0), no uniform sampling (0.01).
ZERO_FIELDS = ["timestep_uniform_ratio", "max_grad_norm", "prior_loss_weight"]


@pytest.mark.parametrize("name", ZERO_FIELDS)
@pytest.mark.parametrize("tab", TABS)
def test_a_zero_survives_into_the_run_toml(tab, name):
    registry, _derive, tt, arch = TABS[tab]
    specs = [
        s
        for s in registry.for_selection(arch_key=None, training_type=tt)
        if s.name == name
    ]
    if not specs:
        pytest.skip("not a field of this tab")
    spec = specs[0]
    archs = (
        [a for a in (registry["architecture"].choices or [arch])]
        if "architecture" in registry.names()
        else [arch]
    )
    arch = next(a for a in archs if spec.supports_arch(a))
    config = run_toml(tab, arch, **{name: 0})
    assert config[name] == 0
    assert (
        run_toml(tab, arch, **{name: ""}).get(name) is None
    )  # a cleared widget stays out


# --- #3659 tab_builder.py:649: paths are stripped once ------------------------


def test_strip_path_values_strips_paths_only():
    values = {
        "output_dir": "/tmp/models ",
        "train_data_dir": " /d ",
        "pretrained_model_name_or_path": "/m/x.safetensors\n",
        "output_name": "name ",
        "sample_prompts": "a prompt ",
        "resolution": "512,512",
        "keep_checking": True,
    }
    assert strip_path_values(values) == {
        **values,
        "output_dir": "/tmp/models",
        "train_data_dir": "/d",
        "pretrained_model_name_or_path": "/m/x.safetensors",
    }


@pytest.mark.parametrize("tab", ["lora", "dreambooth"])
def test_output_dir_with_a_trailing_space_is_one_folder_everywhere(tab, tmp_path):
    out = tmp_path / "models"
    fields = {
        "pretrained_model_name_or_path": "/m/model.safetensors",
        "train_data_dir": str(DATA),
        "output_dir": f"{out} ",
        "output_name": "x",
    }
    _argv, config = commands.v2_argv(tab, fields, "accelerate")
    assert config["output_dir"] == str(out)
    assert out.is_dir()
    if os.name != "nt":  # Windows drops a trailing space: "models " is models
        assert not Path(f"{out} ").exists()
    assert list(out.glob("config_*_v2-*.toml"))


def test_an_existing_prompt_file_path_is_kept(tmp_path):
    # Greptile on #3674: an opened run TOML puts the prompt file's path in the
    # field; writing it as prompt text would overwrite the user's prompts.
    prompts = tmp_path / "sample" / "prompt.txt"
    prompts.parent.mkdir()
    prompts.write_text("a photo of a cat --w 512\n")
    config = with_prompt_file(
        {"sample_prompts": str(prompts)}, str(tmp_path), "other.txt"
    )
    assert config["sample_prompts"] == str(prompts)
    assert prompts.read_text() == "a photo of a cat --w 512\n"


@pytest.mark.parametrize(
    "arch, legacy",
    [
        ("anima", "anima_sigmoid_scale"),
        ("lumina", "lumina_sigmoid_scale"),
        ("anima", "anima_discrete_flow_shift"),
        ("lumina", "lumina_discrete_flow_shift"),
    ],
)
def test_a_legacy_zero_is_not_dropped_by_the_fallback(arch, legacy):
    # Greptile on #3674: `legacy or plain` turned an imported 0 into None.
    from kohya_gui_v2.tabs.finetune_derivations import derive

    name = legacy.split("_", 1)[1]
    assert derive({legacy: 0}, arch)[name] == 0.0


@pytest.mark.parametrize(
    "legacy",
    [
        "anima_sigmoid_scale",
        "lumina_sigmoid_scale",
        "anima_discrete_flow_shift",
        "lumina_discrete_flow_shift",
    ],
)
def test_legacy_flow_keys_are_known_sources(legacy):
    # Greptile on #3674: keys derive() reads must not be reported as ignored.
    from kohya_gui_v2 import legacy_import

    assert legacy in legacy_import._composite_source_keys_for("finetune")


def test_a_leftover_anima_vae_is_not_used_for_another_architecture():
    # Greptile on #3672: v1 keeps the Anima field when the architecture changes.
    from kohya_gui_v2.tabs.finetune_derivations import derive

    values = {"anima_vae": "/m/anima.safetensors", "vae": "/m/sdxl.safetensors"}
    assert derive(values, "sdxl")["vae"] == values["vae"]
    assert derive(values, "anima")["vae"] == values["anima_vae"]
    values["vae"] = ""
    assert derive(values, "sdxl")["vae"] is None
