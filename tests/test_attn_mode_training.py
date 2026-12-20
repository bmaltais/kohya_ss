"""Regression for kohya_ss#3716: `sageattn` is inference-only in sd-scripts.

A training run with it trains with a rising loss, so no training run may start
with it. The classic GUI returns before it writes a config, and the v2 run is
refused before the trainer starts. The option stays in the dropdowns so that
saved presets still load (Gradio refuses a value that is not a choice).
"""

from unittest.mock import patch

import pytest
from conftest import build_train_model_kwargs, mock_executor
from test_loha_lokr_gui import ANIMA_BASE, FIXTURE, NUMERIC_FIXUPS, STRING_OVERRIDES
from test_v2_network_args_box import _values

from kohya_gui import lora_gui
from kohya_gui.common_gui import effective_attn_mode, training_attn_mode_problem
from kohya_gui_v2.run_preparation import RunNotReady, prepare_run
from kohya_gui_v2.tabs.lora_derivations import derive as derive_lora
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY


@pytest.mark.parametrize("mode", ["torch", "xformers", "flash", "sdpa", "", None])
def test_training_modes_other_than_sageattn_pass(mode):
    assert training_attn_mode_problem(mode) == ""


@pytest.mark.parametrize(
    "configured, extra, expected",
    [
        ("torch", "--attn_mode sageattn", "sageattn"),
        ("torch", "--attn_mode=sageattn", "sageattn"),
        ("sageattn", "--attn_mode torch", "torch"),
        ("sageattn", "--attn_mode torch --attn_mode sageattn", "sageattn"),
        (None, "--network_dim 8", None),
        (None, "", None),
        ("torch", "--attn_mode", "torch"),
        ("torch", '--attn_mode "unclosed', "torch"),
    ],
)
def test_additional_parameters_win_over_the_form(configured, extra, expected):
    # argparse keeps the last --attn_mode, and Additional parameters come last.
    assert effective_attn_mode(configured, extra) == expected


def test_sageattn_is_a_training_problem_that_names_the_mode():
    problem = training_attn_mode_problem("sageattn")
    assert "sageattn" in problem
    assert "inference" in problem


def _classic_train(**overrides):
    with patch.object(lora_gui, "print_command_and_toml") as printed:
        kwargs = build_train_model_kwargs(
            lora_gui.train_model,
            FIXTURE,
            numeric_fixups=NUMERIC_FIXUPS,
            string_overrides=STRING_OVERRIDES,
            overrides={**ANIMA_BASE, "LoRA_type": "Kohya LoHa", **overrides},
        )
        mock_executor(lora_gui)
        with patch.object(lora_gui, "get_executable_path", return_value="accelerate"):
            lora_gui.train_model(**kwargs)
    return printed.called


def test_classic_gui_does_not_start_a_sageattn_run():
    assert _classic_train(anima_attn_mode="sageattn") is False


def test_classic_gui_still_starts_a_torch_run():
    assert _classic_train(anima_attn_mode="torch") is True


def test_classic_gui_refuses_sageattn_typed_in_additional_parameters():
    assert (
        _classic_train(
            anima_attn_mode="torch", additional_parameters="--attn_mode sageattn"
        )
        is False
    )


def _anima_run(tmp_path, attn_mode, additional_parameters=""):
    # attn_mode is only written to the run for the Anima, HunyuanImage and MOSS
    # architectures, so the check must see an Anima run to matter.
    values = _values(tmp_path, LORA_REGISTRY, derive_lora)
    values.update(
        architecture="anima",
        attn_mode=attn_mode,
        additional_parameters=additional_parameters,
        **_anima_paths(tmp_path),
    )
    values.update(derive_lora(values, "anima"))
    return prepare_run(
        LORA_REGISTRY,
        values,
        arch_key="anima",
        training_type="lora",
        arch_scripts={"anima": "anima_train_network.py"},
        required_cli_fields=None,
        headless=True,
    )


def _anima_paths(tmp_path):
    return {
        "anima_qwen3": str(tmp_path / "qwen3.safetensors"),
        "anima_vae": str(tmp_path / "vae.safetensors"),
    }


def test_v2_refuses_a_sageattn_anima_run_before_the_trainer(tmp_path):
    with pytest.raises(RunNotReady) as refused:
        _anima_run(tmp_path, "sageattn")
    assert refused.value.message == training_attn_mode_problem("sageattn")


def test_v2_refuses_sageattn_typed_in_additional_parameters(tmp_path):
    with pytest.raises(RunNotReady) as refused:
        _anima_run(tmp_path, "torch", "--attn_mode=sageattn")
    assert refused.value.message == training_attn_mode_problem("sageattn")


def test_v2_starts_an_anima_run_with_torch(tmp_path):
    assert _anima_run(tmp_path, "torch").run_config["attn_mode"] == "torch"
