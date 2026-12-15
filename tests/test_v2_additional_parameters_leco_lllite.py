"""LeCo and Anima LLLite have the Additional parameters box too (v1's tabs never
did): in the tab, never in the run TOML, after --config_file in the trainer
command, secrets hidden, kept by Save and Open."""

import json
import logging
from unittest.mock import patch

import pytest
import toml
from smoke import commands
from smoke.matrix import CASES
from test_v2_smoke_commands import merged_fields

from kohya_gui.redaction import REDACTED, redact_command
from kohya_gui_v2 import tab_builder
from kohya_gui_v2.config_defaults import config_defaults
from kohya_gui_v2.config_io import load_config, save_config
from kohya_gui_v2.legacy_import import REGISTRIES, import_json

TABS = ("leco", "anima_lllite")
TEXT = '--seed 7 --log_prefix "my run"'
SECRET = "typed_SECRET_0123"


def build_fields(tab, root):
    """The form values of a command the tab can build, with scratch files."""
    if tab == "leco":
        case = next(c for c in CASES if c.id == "sd15-leco")
        return merged_fields(case, root)
    model = root / "model.safetensors"
    model.write_bytes(b"")
    (root / "out").mkdir(exist_ok=True)
    return {
        "pretrained_model_name_or_path": str(model),
        "train_data_dir": str(
            commands.layer1.REPO_ROOT
            / "tests"
            / "smoke"
            / "fixtures"
            / "img with spaces"
        ),
        "output_dir": str(root / "out"),
        "output_name": "smoke",
        "logging_dir": str(root / "out" / "logs"),
    }


@pytest.mark.parametrize("tab", TABS)
def test_the_tab_has_the_box(tab):
    spec = REGISTRIES[tab]["additional_parameters"]
    assert spec.label == "Additional parameters"
    assert spec.gui_only and spec.default == ""
    assert spec.placeholder.startswith("(Optional) Use to provide additional")
    assert spec.group == "advanced"


@pytest.mark.parametrize("tab", TABS)
def test_the_arguments_end_the_command_and_the_toml_has_none(tab, tmp_path):
    fields = {**build_fields(tab, tmp_path), "additional_parameters": TEXT}
    command, run_toml = commands.v2_argv(tab, fields, "accelerate")
    after = command[command.index("--config_file") + 2 :]
    assert after == ["--seed", "7", "--log_prefix", "my run"]
    assert "additional_parameters" not in run_toml


@pytest.mark.parametrize("tab", TABS)
def test_a_secret_in_it_is_hidden_in_the_logs_and_the_printed_command(
    tab, tmp_path, caplog, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    fields = {
        **build_fields(tab, tmp_path),
        "additional_parameters": f"--seed 7 --wandb_api_key {SECRET}",
    }
    do_train, names, *_ = commands.v2_tab(tab)
    values = commands.v2_form(tab, fields)
    with caplog.at_level(logging.DEBUG):
        do_train(
            commands.v2_architecture(tab, fields), True, *[values[n] for n in names]
        )
    shown = caplog.text + capsys.readouterr().out
    assert "--seed 7" in shown and SECRET not in shown
    printed = tmp_path / "logs" / "print_command.txt"
    assert printed.is_file() and SECRET not in printed.read_text(encoding="utf-8")
    command, _ = commands.v2_argv(tab, fields, "accelerate")
    assert SECRET in command and SECRET not in redact_command(command)
    assert REDACTED in redact_command(command)


@pytest.mark.parametrize("tab", TABS)
def test_save_keeps_the_text_drops_a_secret_and_open_restores_it(tab, tmp_path):
    registry = REGISTRIES[tab]
    path = tmp_path / "saved.toml"
    save_config(registry, {"additional_parameters": TEXT}, str(path))
    assert toml.load(path)["additional_parameters"] == TEXT
    assert load_config(registry, str(path))["additional_parameters"] == TEXT

    save_config(
        registry,
        {"additional_parameters": f"--seed 1 --huggingface_token {SECRET}"},
        str(path),
    )
    saved = path.read_text(encoding="utf-8")
    assert SECRET not in saved and "--seed 1" in saved


@pytest.mark.parametrize("tab", TABS)
def test_an_unclosed_quote_starts_no_run(tab, tmp_path):
    fields = {**build_fields(tab, tmp_path), "additional_parameters": '--x "a b'}
    with patch.object(tab_builder.gr, "Warning") as warning:
        with pytest.raises(AssertionError, match="built no command"):
            commands.v2_argv(tab, fields, "accelerate")
    assert "quote" in warning.call_args.args[0]


@pytest.mark.parametrize("tab", TABS)
def test_open_fills_it_from_a_v1_json_and_config_toml(tab, tmp_path):
    path = tmp_path / "v1.json"
    path.write_text(json.dumps({"additional_parameters": TEXT}))
    result = import_json(str(path), training_type=tab)
    assert result.values["additional_parameters"] == TEXT
    assert "additional_parameters" not in result.unrecognized_keys

    config = {"advanced.additional_parameters": TEXT}

    class Config:
        get = staticmethod(lambda key, default=None: config.get(key, default))

    arch = {"leco": "sd15", "anima_lllite": "anima_lllite"}[tab]
    got = config_defaults(Config(), tab, [arch], arch)
    assert got.initial["additional_parameters"] == TEXT
