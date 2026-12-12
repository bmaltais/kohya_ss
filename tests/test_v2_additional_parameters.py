"""v2 has v1's Additional parameters box: same command, never in the run TOML,
kept by Save and Open, filled by v1 files, presets and config.toml."""

import glob
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import test_preset_commands as layer1
import toml
from smoke import commands
from smoke.matrix import CASES
from test_v2_smoke_commands import merged_fields

from kohya_gui_v2 import tab_builder
from kohya_gui_v2.config_defaults import NOT_CARRIED, config_defaults
from kohya_gui_v2.config_io import load_config, save_config
from kohya_gui_v2.legacy_import import REGISTRIES, import_json

WITH_BOX = ("lora", "dreambooth", "finetune", "textual_inversion")
CASE_OF = {
    "lora": "cpu-sd15-lora",
    "dreambooth": "sd15-dreambooth",
    "finetune": "sd15-finetune",
    "textual_inversion": "sd15-textual-inversion",
}
TEXT = r'--max_grad_norm=0 --log_prefix "my run" --network_train_unet_only --x C:\a\b'
EXPECTED = ["--max_grad_norm=0", "--log_prefix", "my run"]


def after_config(argv):
    i = argv.index("--config_file")
    return argv[i + 2 :]


@pytest.mark.parametrize("tab", WITH_BOX)
def test_the_tab_has_v1s_box(tab):
    spec = REGISTRIES[tab]["additional_parameters"]
    assert spec.label == "Additional parameters"
    assert spec.gui_only and spec.default == ""
    assert spec.placeholder.startswith("(Optional) Use to provide additional")
    assert spec.group == "advanced"


@pytest.mark.parametrize("tab", ["leco", "anima_lllite"])
def test_tabs_without_the_box_in_v1_do_not_get_one(tab):
    assert "additional_parameters" not in REGISTRIES[tab].names()


@pytest.mark.parametrize("tab", WITH_BOX)
def test_v2_command_ends_with_the_arguments_and_the_toml_has_none(tab, tmp_path):
    case = next(c for c in CASES if c.id == CASE_OF[tab])
    fields = {**merged_fields(case, tmp_path), "additional_parameters": TEXT}
    v1_cmd, v1_toml = commands.v1_argv(tab, fields, "accelerate")
    v2_cmd, v2_toml = commands.v2_argv(tab, fields, "accelerate")
    assert after_config(v2_cmd) == after_config(v1_cmd)
    assert after_config(v2_cmd)[:3] == EXPECTED
    assert after_config(v2_cmd)[-2:] == ["--x", r"C:\a\b"]
    assert "additional_parameters" not in v2_toml


def test_an_unclosed_quote_starts_no_run_and_writes_no_toml(tmp_path):
    case = next(c for c in CASES if c.id == CASE_OF["lora"])
    fields = {**merged_fields(case, tmp_path), "additional_parameters": '--x "a b'}
    with patch.object(tab_builder.gr, "Warning") as warning:
        with pytest.raises(AssertionError, match="built no command"):
            commands.v2_argv("lora", fields, "accelerate")
    assert "quote" in warning.call_args.args[0]
    assert not list((tmp_path / "out").glob("*.toml"))


def test_v2_extra_accelerate_args_keep_a_quoted_value(tmp_path):
    case = next(c for c in CASES if c.id == CASE_OF["lora"])
    fields = {
        **merged_fields(case, tmp_path),
        "extra_accelerate_launch_args": '--machine_rank 4 --name "a b"',
    }
    cmd, _ = commands.v2_argv("lora", fields, "accelerate")
    i = cmd.index("--machine_rank")
    assert cmd[i : i + 4] == ["--machine_rank", "4", "--name", "a b"]


def test_save_keeps_the_text_and_drops_a_secret(tmp_path):
    registry = REGISTRIES["lora"]
    path = tmp_path / "saved.toml"
    save_config(registry, {"additional_parameters": TEXT}, str(path))
    assert toml.load(path)["additional_parameters"] == TEXT
    assert load_config(registry, str(path))["additional_parameters"] == TEXT

    text = f'--seed 1 --wandb_api_key SECRET1 --huggingface_token="SECRET2 x" {TEXT}'
    save_config(registry, {"additional_parameters": text}, str(path))
    saved = path.read_text(encoding="utf-8")
    assert "SECRET" not in saved and "--seed 1" in saved


def test_open_on_a_v1_json_fills_it(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text(json.dumps({"additional_parameters": TEXT, "network_dim": 8}))
    result = import_json(str(path), training_type="lora")
    assert result.values["additional_parameters"] == TEXT
    assert "additional_parameters" in result.supplied_keys
    assert "additional_parameters" not in result.unrecognized_keys


def test_config_toml_fills_it(tmp_path):
    config = {"advanced.additional_parameters": TEXT}

    class Config:
        get = staticmethod(lambda key, default=None: config.get(key, default))

    got = config_defaults(Config(), "lora", ["sd15", "sdxl"], "sd15")
    assert got.initial["additional_parameters"] == TEXT
    for tab in WITH_BOX:
        assert (tab, "advanced.additional_parameters") not in NOT_CARRIED


PRESETS = [
    p
    for p in sorted(glob.glob(os.path.join(layer1.PRESETS_DIR, "*", "*.json")))
    if json.load(open(p, encoding="utf-8")).get("additional_parameters")
]


def test_there_are_nine_presets_with_additional_parameters():
    assert len(PRESETS) == 9


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: os.path.basename(p))
def test_every_preset_gives_v2_the_command_v1_gives(path, tmp_path):
    tab = os.path.basename(os.path.dirname(path))
    (tmp_path / "data" / "1_img").mkdir(parents=True)
    (tmp_path / "out").mkdir()
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "empty.toml").write_text("")
    v1_cmd, _ = layer1.build_command(
        layer1.Case(tab, "preset", preset=Path(path)), tmp_path
    )
    result = import_json(path, training_type=tab)
    do_train, names, defaults, _ = commands.v2_tab(tab)
    values = dict(zip(names, defaults))
    values.update(result.values)
    model = tmp_path / "model.safetensors"
    values.update(
        pretrained_model_name_or_path=str(model),
        train_data_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "v2out"),
        logging_dir=str(tmp_path / "v2out"),
        reg_data_dir="",
    )
    captured = []
    with patch.object(
        tab_builder,
        "print_command_and_toml",
        lambda cmd, toml_path: captured.append(cmd),
    ):
        do_train(result.architecture, True, *[values[n] for n in names])
    assert captured, f"v2 built no command for {path}"
    assert after_config([str(a) for a in captured[0]]) == after_config(v1_cmd)
    assert after_config(v1_cmd), "the preset has extra arguments"
