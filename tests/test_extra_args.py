"""Free-text argument boxes (Additional parameters, Extra accelerate launch
arguments): one parser for v1 and v2, and no secret saved or shown."""

import json

import pytest

from kohya_gui import common_gui
from kohya_gui.class_accelerate_launch import AccelerateLaunch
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
