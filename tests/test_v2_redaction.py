"""W6: v2 never prints, logs or saves a secret (GH #3603 for the v2 GUI)."""

import logging
import os

import gradio as gr
import pytest

from kohya_gui import common_gui
from kohya_gui.class_command_executor import CommandExecutor
from kohya_gui.redaction import REDACTED, redact_command
from kohya_gui_v2 import run_preparation
from kohya_gui_v2.config_io import save_config
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import lora_tab

HF_TOKEN = "hf_FAKE_TOKEN_for_test_0123456789"
WANDB_KEY = "wandb_FAKE_KEY_for_test_0123456789"


@pytest.fixture
def lora_open(tmp_path):
    """The v2 LoRA tab's `do_open` and the index of its token field in the result."""
    with gr.Blocks() as demo:
        _, names, _ = lora_tab(headless=True)
    do_open = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "do_open"
    )
    # result = [path textbox] + one update per field + [architecture]
    return do_open, names.index("huggingface_token") + 1, names.index("output_name") + 1


def test_open_keeps_a_typed_token_when_the_file_has_none(lora_open, tmp_path):
    do_open, token_at, name_at = lora_open
    toml_file = tmp_path / "saved.toml"
    toml_file.write_text('output_name = "from_file"\n', encoding="utf-8")
    json_file = tmp_path / "legacy.json"
    json_file.write_text('{"output_name": "from_json"}', encoding="utf-8")
    for path, expected in ((toml_file, "from_file"), (json_file, "from_json")):
        result = do_open(str(path))
        # gr.update() with no "value" leaves the field as it is: the typed token stays.
        assert "value" not in result[token_at]
        assert result[name_at]["value"] == expected


def test_open_loads_a_token_the_file_does_hold(lora_open, tmp_path):
    do_open, token_at, _ = lora_open
    toml_file = tmp_path / "with_token.toml"
    toml_file.write_text(f'huggingface_token = "{HF_TOKEN}"\n', encoding="utf-8")
    assert do_open(str(toml_file))[token_at]["value"] == HF_TOKEN


@pytest.fixture
def lora(tmp_path, monkeypatch):
    """The v2 LoRA tab's `do_train` and a helper that builds its argument list."""
    monkeypatch.chdir(tmp_path)
    # A valid N_name image folder, so v1's layout preflight passes.
    subject = tmp_path / "images" / "10_subject"
    subject.mkdir(parents=True)
    (subject / "a.png").write_bytes(b"")
    with gr.Blocks() as demo:
        arch, names, components = lora_tab(headless=True)
    do_train = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "do_train"
    )
    values = dict(zip(names, (c.value for c in components)))
    values.update(
        pretrained_model_name_or_path="model.safetensors",
        train_data_dir=str(tmp_path / "images"),
        resolution="512,512",
        output_dir=str(tmp_path / "out"),
        logging_dir=str(tmp_path / "logs"),
        huggingface_token=HF_TOKEN,
        wandb_api_key=WANDB_KEY,
    )

    def train(print_only, **overrides):
        merged = {**values, **overrides}
        return do_train(arch.value, print_only, *[merged[n] for n in names])

    return train, tmp_path


def _run_toml(out_dir):
    (path,) = [p for p in out_dir.iterdir() if p.suffix == ".toml"]
    return path.read_text(encoding="utf-8")


def test_printed_command_and_toml_are_redacted(lora, caplog, capsys):
    train, tmp_path = lora
    with caplog.at_level(logging.DEBUG):
        train(True)
    shown = caplog.text + capsys.readouterr().out
    assert HF_TOKEN not in shown and WANDB_KEY not in shown
    assert REDACTED in shown
    assert "learning_rate" in shown
    # print_command_and_toml also keeps logs/print_command.txt
    saved_cmd = (tmp_path / "logs" / "print_command.txt").read_text(encoding="utf-8")
    assert HF_TOKEN not in saved_cmd
    # The file the trainer reads still holds the real values.
    run_toml = _run_toml(tmp_path / "out")
    assert HF_TOKEN in run_toml and WANDB_KEY in run_toml


def test_output_dir_with_trailing_space_is_checked_and_written_alike(lora):
    train, tmp_path = lora
    train(True, output_dir=str(tmp_path / "out") + " ")
    assert (tmp_path / "out").is_dir()
    assert _run_toml(tmp_path / "out")


def test_save_config_never_writes_secrets(tmp_path):
    path = tmp_path / "saved.toml"
    save_config(
        LORA_REGISTRY,
        {
            "huggingface_token": HF_TOKEN,
            "wandb_api_key": WANDB_KEY,
            "output_name": "my_lora",
        },
        str(path),
    )
    text = path.read_text(encoding="utf-8")
    assert HF_TOKEN not in text and WANDB_KEY not in text
    assert "huggingface_token" not in text and "wandb_api_key" not in text
    assert "my_lora" in text


def test_redact_command_hides_secret_flag_values_only():
    argv = ["python", "--huggingface_token", HF_TOKEN, "--wandb_api_key=" + WANDB_KEY]
    argv += ["--max_token_length", "75", "--config_file", "a.toml"]
    shown = redact_command(argv)
    assert HF_TOKEN not in shown and WANDB_KEY not in shown
    assert "--max_token_length 75 --config_file a.toml" in shown
    # A secret flag with no value must not swallow the next flag or its value.
    assert redact_command(["--huggingface_token", "--config_file", "a.toml"]) == (
        "--huggingface_token --config_file a.toml"
    )
    assert redact_command(["--api_key", "--x=1", "keep"]) == "--api_key --x=1 keep"


def test_executor_logs_the_command_redacted(caplog, monkeypatch):
    popen_calls = []

    class FakePopen:
        stdout = None

        def __init__(self, cmd, **kw):
            popen_calls.append(cmd)

        def poll(self):
            return 0

    monkeypatch.setattr("kohya_gui.command_runner.subprocess.Popen", FakePopen)
    with caplog.at_level(logging.INFO):
        CommandExecutor().execute_command(
            run_cmd=["trainer", "--huggingface_token", HF_TOKEN]
        )
    assert HF_TOKEN not in caplog.text
    assert popen_calls == [["trainer", "--huggingface_token", HF_TOKEN]]


def test_train_checks_output_and_logging_dirs(lora, monkeypatch):
    train, tmp_path = lora
    required, validated = [], []
    monkeypatch.setattr(
        run_preparation,
        "require_writable_directory",
        lambda path, **kw: required.append((path, kw)) or False,
    )
    monkeypatch.setattr(
        run_preparation,
        "validate_folder_path",
        lambda path, **kw: validated.append((path, kw)) or True,
    )
    train(True)
    assert required == [(str(tmp_path / "out"), {"headless": True})]
    assert validated[0][0] == str(tmp_path / "logs")
    assert (
        validated[0][1]["can_be_written_to"] and validated[0][1]["create_if_not_exists"]
    )
    # A refused output dir stops the run before any file is written.
    assert not (tmp_path / "out").exists()


def test_unwritable_logging_dir_stops_the_run(lora, monkeypatch):
    train, tmp_path = lora
    monkeypatch.setattr(run_preparation, "validate_folder_path", lambda *a, **k: False)
    train(True)
    assert not (tmp_path / "out").exists()


def test_run_uses_the_shared_training_environment(lora, monkeypatch):
    # v1's setup_environment() carries PYTHONPATH, TF quieting and, on Windows, USE_LIBUV=0.
    train, _ = lora
    seen = {}
    monkeypatch.setattr(
        CommandExecutor,
        "execute_command",
        lambda self, run_cmd, **kw: seen.update(cmd=run_cmd, **kw),
    )
    train(False)
    assert seen["env"] == common_gui.setup_environment()
    assert seen["env"]["TF_ENABLE_ONEDNN_OPTS"] == "0"
    # Compare normalised entries: on Windows scriptdir uses "/" and os.path.join "\\".
    entries = [
        os.path.normpath(p) for p in seen["env"]["PYTHONPATH"].split(os.pathsep) if p
    ]
    assert os.path.normpath(os.path.join(common_gui.scriptdir, "sd-scripts")) in entries


def test_a_secret_typed_in_additional_parameters_is_never_shown_or_saved(
    lora, caplog, capsys
):
    train, tmp_path = lora
    secret = "typed_SECRET_0123"
    text = f'--seed 7 --wandb_api_key {secret} --huggingface_token="{secret} x"'
    with caplog.at_level(logging.DEBUG):
        train(True, additional_parameters=text)
    shown = caplog.text + capsys.readouterr().out
    assert secret not in shown
    assert "--seed 7" in shown
    assert secret not in (tmp_path / "logs" / "print_command.txt").read_text(
        encoding="utf-8"
    )
    # Never in the run TOML: it holds trainer settings only.
    assert "additional_parameters" not in _run_toml(tmp_path / "out")

    path = tmp_path / "saved.toml"
    save_config(LORA_REGISTRY, {"additional_parameters": text}, str(path))
    saved = path.read_text(encoding="utf-8")
    assert secret not in saved and "--seed 7" in saved
