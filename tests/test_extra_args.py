"""Free-text argument boxes (Additional parameters, Extra accelerate launch
arguments): one parser for v1 and v2, and no secret saved or shown."""

import json

import pytest
from conftest import build_train_model_kwargs, mock_executor

from kohya_gui import common_gui, dreambooth_gui, textual_inversion_gui
from kohya_gui.class_accelerate_launch import AccelerateLaunch
from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.extra_args import ExtraArgsError, split_extra_args
from kohya_gui.redaction import REDACTED, redact_command, strip_secret_args

SECRET = "hf_FAKE_secret_0123"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", []),
        ("   ", []),
        ("--a 1  --b=2", ["--a", "1", "--b=2"]),
        ('--x "a b"', ["--x", "a b"]),
        ('--x="a b"', ["--x=a b"]),
        ("--x 'a b'", ["--x", "a b"]),
        ('--lr_scheduler_args "T_max=30" "eta_min=0e-0"', None),
        (r"--output_dir C:\Users\me\out", ["--output_dir", r"C:\Users\me\out"]),
        (r'--output_dir "C:\My Files\out"', ["--output_dir", r"C:\My Files\out"]),
        ('--x ""', ["--x", ""]),
    ],
)
def test_split_extra_args(text, expected):
    if expected is None:
        expected = ["--lr_scheduler_args", "T_max=30", "eta_min=0e-0"]
    assert split_extra_args(text) == expected


@pytest.mark.parametrize("text", ['--x "a b', "--x 'a b", '--x="a b'])
def test_an_unclosed_quote_is_a_clear_error(text):
    with pytest.raises(ExtraArgsError, match="quote"):
        split_extra_args(text)


def test_validate_extra_args_names_the_box_and_stops(monkeypatch):
    shown = []
    monkeypatch.setattr(common_gui, "output_message", lambda **kw: shown.append(kw))
    assert common_gui.validate_extra_args({"Additional parameters": "--a 1"}, True)
    assert not shown
    ok = common_gui.validate_extra_args(
        {"Additional parameters": '--a "b', "Extra accelerate launch arguments": ""},
        True,
    )
    assert not ok
    assert "Additional parameters" in shown[0]["msg"]
    assert "quote" in shown[0]["msg"]


def test_v1_additional_parameters_become_argv_as_typed():
    text = r'--x "a b" --path C:\Users\me\out --y=1'
    run_cmd = common_gui.run_cmd_advanced_training(
        run_cmd=["t.py"], additional_parameters=text
    )
    assert run_cmd == ["t.py", "--x", "a b", "--path", r"C:\Users\me\out", "--y=1"]


def test_v1_extra_accelerate_args_use_the_same_parser():
    run_cmd = AccelerateLaunch.run_cmd(
        [], extra_accelerate_launch_args='--machine_rank 4 --name "a b"'
    )
    assert run_cmd == ["--machine_rank", "4", "--name", "a b"]


def test_redact_command_hides_raw_secret_arguments():
    argv = ["t.py"] + split_extra_args(
        f'--wandb_api_key "{SECRET} two" --huggingface_token={SECRET} '
        f'--seed 1 --x "a b" --password --not-a-flag!'
    )
    shown = redact_command(argv)
    assert SECRET not in shown and "two" not in shown and "not-a-flag" not in shown
    assert f"--wandb_api_key {REDACTED}" in shown
    assert f"--huggingface_token={REDACTED}" in shown
    assert "--seed 1" in shown


def test_strip_secret_args_keeps_the_rest_as_typed():
    text = (
        f'--a "x y" --wandb_api_key {SECRET} --huggingface_token="{SECRET} b" '
        f"--token={SECRET} --b 2"
    )
    assert strip_secret_args(text) == '--a "x y" --b 2'
    assert strip_secret_args("--a 1") == "--a 1"
    assert strip_secret_args("") == ""
    # a secret flag with no value, and an unclosed quote, still drop the secret
    assert strip_secret_args("--a 1 --password") == "--a 1"
    assert SECRET not in strip_secret_args(f'--a 1 --wandb_api_key "{SECRET}')


def test_v1_save_never_writes_a_secret_typed_in_a_box(tmp_path):
    out = tmp_path / "saved.json"
    common_gui.SaveConfigFile(
        parameters=[
            ("additional_parameters", f"--seed 1 --wandb_api_key {SECRET}"),
            ("extra_accelerate_launch_args", f"--token={SECRET} --machine_rank 4"),
            ("output_name", "keeps --wandb_api_key words"),
        ],
        file_path=str(out),
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == {
        "additional_parameters": "--seed 1",
        "extra_accelerate_launch_args": "--machine_rank 4",
        "output_name": "keeps --wandb_api_key words",
    }


def test_a_printed_command_keeps_its_arguments_apart():
    shown = redact_command(["t.py", *split_extra_args('--log_prefix "my run" --s 1')])
    assert shown in (
        "t.py --log_prefix 'my run' --s 1",
        't.py --log_prefix "my run" --s 1',  # Windows
    )


def test_reading_a_box_from_config_toml_does_not_log_its_secret(tmp_path, caplog):
    path = tmp_path / "config.toml"
    path.write_text(
        f"[advanced]\nadditional_parameters = '--seed 1 --wandb_api_key {SECRET}'\n"
    )
    config = KohyaSSGUIConfig(str(path))
    with caplog.at_level("DEBUG"):
        assert SECRET in config.get("advanced.additional_parameters")
    assert SECRET not in caplog.text and "--seed 1" in caplog.text


@pytest.mark.parametrize("bad", ["lr_scheduler_args", "optimizer_args"])
@pytest.mark.parametrize(
    "gui, fixture",
    [
        (dreambooth_gui, "dreambooth-AdamW.json"),
        (textual_inversion_gui, "TI-AdamW8bit-toml.json"),
    ],
    ids=["dreambooth", "textual_inversion"],
)
def test_v1_wrong_argument_gives_the_start_button_back(gui, fixture, bad, monkeypatch):
    monkeypatch.setattr(gui, "executor", None)  # teardown restores the real one
    executor = mock_executor(gui)
    kwargs = build_train_model_kwargs(
        gui.train_model,
        f"tests/fixtures/config/{fixture}",
        overrides={"lr_scheduler_args": "", "optimizer_args": "", bad: "not valid"},
    )
    kwargs["print_only"] = False
    start, _, _ = gui.train_model(**kwargs)
    assert start.visible
    executor.execute_command.assert_not_called()


def test_v1_gpu_id_given_as_a_number_is_an_argument():
    # `gpu_ids = 0` in config.toml or a .json is a number; argv holds text.
    assert AccelerateLaunch.run_cmd([], gpu_ids=0) == ["--gpu_ids", "0"]
    assert AccelerateLaunch.run_cmd([], gpu_ids="0, 1") == ["--gpu_ids", "0, 1"]
