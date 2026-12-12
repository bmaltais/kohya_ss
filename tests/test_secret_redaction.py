"""GH #3603: API tokens must not reach setup.log, the printed TOML or saved configs."""

import json
import logging

from kohya_gui.class_gui_config import KohyaSSGUIConfig
from kohya_gui.common_gui import SaveConfigFile, print_command_and_toml

HF_TOKEN = "hf_FAKE_TOKEN_for_test_0123456789"
WANDB_KEY = "wandb_FAKE_KEY_for_test_0123456789"


def test_config_get_does_not_log_secret_values(tmp_path, caplog):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        f'[huggingface]\ntoken = "{HF_TOKEN}"\n\n[advanced]\nwandb_api_key = "{WANDB_KEY}"\n'
        '[model]\nname = "visible-value"\n',
        encoding="utf-8",
    )
    config = KohyaSSGUIConfig(config_file_path=str(config_file))

    with caplog.at_level(logging.DEBUG):
        assert config.get("huggingface.token") == HF_TOKEN
        assert config.get("advanced.wandb_api_key") == WANDB_KEY
        assert config.get("model.name") == "visible-value"

    assert HF_TOKEN not in caplog.text
    assert WANDB_KEY not in caplog.text
    assert "visible-value" in caplog.text


def test_print_command_and_toml_redacts_secret_values(tmp_path, caplog, capsys):
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        f'huggingface_token = "{HF_TOKEN}"\nwandb_api_key = "{WANDB_KEY}"\n'
        'learning_rate = 0.0001\noutput_name = "my_lora"\n',
        encoding="utf-8",
    )

    with caplog.at_level(logging.DEBUG):
        print_command_and_toml(["accelerate", "launch"], str(toml_file))

    output = caplog.text + capsys.readouterr().out
    assert HF_TOKEN not in output
    assert WANDB_KEY not in output
    assert "learning_rate = 0.0001" in output
    assert 'output_name = "my_lora"' in output
    # The temp file passed to the trainer still holds the real values.
    assert HF_TOKEN in toml_file.read_text(encoding="utf-8")


def test_save_config_file_never_writes_secrets(tmp_path):
    out = tmp_path / "saved.json"
    SaveConfigFile(
        parameters=[
            ("huggingface_token", HF_TOKEN),
            ("wandb_api_key", WANDB_KEY),
            ("learning_rate", 0.0001),
            ("file_path", "x"),
        ],
        file_path=str(out),
        exclusion=["file_path", "save_as"],
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == {"learning_rate": 0.0001}


def test_secret_key_matching_spares_unrelated_token_settings():
    from kohya_gui.redaction import is_secret_key

    for key in ("huggingface_token", "wandb_api_key", "token", "db_password"):
        assert is_secret_key(key), key
    for key in ("max_token_length", "keep_tokens", "num_vectors_per_token"):
        assert not is_secret_key(key), key


def _argv_like_additional_parameters(text):
    """What run_cmd_advanced_training builds from the additional-parameters box."""
    import shlex

    return ["python", "train.py"] + [shlex.quote(arg) for arg in text.split()]


def test_redact_command_hides_secrets_whatever_the_shell_quoting(capsys, tmp_path):
    from kohya_gui.redaction import REDACTED, redact_command

    secret = "hf_QUOTED_secret_0123"
    forms = [
        f"--huggingface_token={secret}",
        f"--huggingface_token='{secret}'",
        f'--huggingface_token="{secret}"',
        f"'--huggingface_token={secret}'",
        f"--huggingface_token {secret}",
        f"--huggingface_token '{secret}'",
        f'--huggingface_token "{secret}"',
        f"--wandb_api_key='{secret}'",
        f"--huggingface_token='a'\"'\"'b{secret}'",
    ]
    for form in forms:
        for argv in (
            _argv_like_additional_parameters(form),
            # the same text with no shlex.quote layer (the user's own argv)
            ["python", "train.py"] + form.split(),
        ):
            shown = redact_command(argv)
            assert secret not in shown, (form, shown)
            assert REDACTED in shown, (form, shown)

    # A secret flag still keeps unrelated neighbours intact.
    shown = redact_command(
        _argv_like_additional_parameters(
            f"--max_token_length=75 --huggingface_token='{secret}' --seed=1"
        )
    )
    assert "--max_token_length=75" in shown and "--seed=1" in shown


def test_print_command_and_toml_redacts_quoted_secret_argument(tmp_path, capsys):
    secret = "hf_QUOTED_secret_0123"
    toml_file = tmp_path / "config.toml"
    toml_file.write_text("learning_rate = 0.0001\n", encoding="utf-8")

    print_command_and_toml(
        _argv_like_additional_parameters(f"--huggingface_token='{secret}'"),
        str(toml_file),
    )

    assert secret not in capsys.readouterr().out


def test_redact_command_hides_a_quoted_secret_that_starts_with_dashes():
    # Greptile on #3673: additional parameters are shlex.quoted word by word, so a
    # password like `--MySecret!` arrives as `'--MySecret!'`. Unquoted it looks like
    # a flag, but shlex.quote never quotes a plain `--flag`: it is the value.
    from kohya_gui.redaction import REDACTED, redact_command

    shown = redact_command(_argv_like_additional_parameters("--password --MySecret!"))
    assert "MySecret" not in shown
    assert shown.endswith(f"--password {REDACTED}")
    # A real flag after a secret flag with no value is still shown.
    assert redact_command(["train.py", "--password", "--fp16"]).endswith("--fp16")
