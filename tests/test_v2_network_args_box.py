"""The LoRA tab's Network args box adds its key=value pairs to the run.

The box is its own GUI-only field (`extra_network_args`): Save and Open keep it
exactly as typed. `network_args` has no widget: `derive()` builds it from the
LoRA type and its fields (LyCORIS algorithm, dropout, LoRA+...) and puts what
was typed after them. sd-scripts keeps the last value of a repeated key, so a
typed pair overrides a derived one. A token without "=" is refused before the
trainer loads anything.
"""

import json
import sys

import pytest
import toml
from test_v2_config_file_tolerance import SD_SCRIPTS_DIR, _read_config_from_file
from test_v2_v1_parity import run_toml

from kohya_gui_v2.config_io import save_config
from kohya_gui_v2.run_preparation import RunNotReady, prepare_run
from kohya_gui_v2.tab_builder import load_form_file
from kohya_gui_v2.tabs.leco_derivations import derive as derive_leco
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_derivations import derive as derive_lora
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY

if SD_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SD_SCRIPTS_DIR)

LOCON = {"LoRA_type": "LyCORIS/LoCon", "conv_dim": 4, "conv_alpha": 2}


def _form(**overrides):
    values = {spec.name: spec.default for spec in LORA_REGISTRY}
    values.update(overrides)
    values["architecture"] = "sd15"
    return values


def _run_args(**overrides):
    return run_toml("lora", **overrides).get("network_args")


def _save_and_open(tmp_path, form, name="config.toml"):
    """What Save writes (the form with derive()'s values over it) and what Open
    then puts back in the form."""
    path = str(tmp_path / name)
    save_config(LORA_REGISTRY, {**form, **derive_lora(form, "sd15")}, path)
    return path, load_form_file(LORA_REGISTRY, "lora", "sd15", path)[0]


# The run


def test_typed_pairs_follow_the_derived_args():
    derived = _run_args(**LOCON)
    assert derived[:3] == ["preset=full", "conv_dim=4", "conv_alpha=2"]
    both = _run_args(**LOCON, extra_network_args="exclude_patterns=[r'.*foo.*']")
    assert both == derived + ["exclude_patterns=[r'.*foo.*']"]


def test_typed_pairs_alone_on_plain_lora():
    # The case the box exists for: conv_dim on plain LoRA has no field of its own.
    args = _run_args(LoRA_type="Standard", extra_network_args="conv_dim=4 conv_alpha=2")
    assert args == ["conv_dim=4", "conv_alpha=2"]


def test_empty_box_leaves_the_command_unchanged():
    for blank in ("", "  ", None):
        assert _run_args(**LOCON, extra_network_args=blank) == _run_args(**LOCON)
        assert (
            derive_lora(_form(**LOCON, extra_network_args=blank), "sd15")[
                "network_args"
            ]
            == derive_lora(_form(**LOCON), "sd15")["network_args"]
        )
    assert _run_args(LoRA_type="Standard") is None


def test_the_network_args_widget_value_is_not_read():
    # network_args is derived only: a leftover value in its hidden component
    # (an opened config's list) adds nothing.
    assert _run_args(**LOCON, network_args="conv_dim=8") == _run_args(**LOCON)


def test_typed_pair_overrides_a_derived_one():
    args = _run_args(**LOCON, extra_network_args="conv_dim=8")
    # Both are sent; the trainer's dict keeps the last value of a key.
    assert args.index("conv_dim=4") < args.index("conv_dim=8")
    assert dict(a.split("=", 1) for a in args)["conv_dim"] == "8"


def test_a_typed_pair_equal_to_a_derived_one_is_kept():
    # No dedup: the box keeps what was typed, and the run just repeats the pair.
    args = _run_args(**LOCON, rank_dropout=0.1, extra_network_args="rank_dropout=0.1")
    assert args.count("rank_dropout=0.1") == 2


def test_the_trainer_receives_derived_and_typed_keys():
    """Through sd-scripts' own config reader and network_args parser."""
    from train_network import NetworkTrainer

    config = run_toml(
        "lora",
        LoRA_type="Kohya LoCon",
        conv_dim=4,
        conv_alpha=2,
        rank_dropout=0.1,
        extra_network_args="conv_dim=8 exclude_patterns=foo",
    )
    args = _read_config_from_file("train_network", config)
    kwargs = NetworkTrainer.parse_network_args(args)
    assert kwargs["rank_dropout"] == "0.1"  # derived
    assert kwargs["conv_alpha"] == "2"  # derived
    assert kwargs["conv_dim"] == "8"  # typed over derived
    assert kwargs["exclude_patterns"] == "foo"  # typed


def test_print_command_reaches_the_network_module(tmp_path):
    """The Print button's real command, read back by sd-scripts: the typed
    conv_dim/conv_alpha and the derived dropout and LoRA+ arrive in create_network."""
    import importlib
    from unittest.mock import patch

    import torch
    from smoke import commands
    from smoke.matrix import CASES
    from test_v2_smoke_commands import merged_fields

    from library.args import read_config_from_file
    from train_network import NetworkTrainer, setup_parser

    case = next(c for c in CASES if c.id == "sd15-lora-standard")
    fields = {
        **merged_fields(case, tmp_path),
        "extra_network_args": "conv_dim=4 conv_alpha=2",
        "rank_dropout": 0.1,
        "loraplus_lr_ratio": 4,
    }
    argv, config = commands.v2_argv("lora", fields, "accelerate")
    toml_path = next(a for a in argv if a.endswith(".toml"))
    parser = setup_parser()
    with patch.object(sys, "argv", ["prog", "--config_file", toml_path]):
        args = read_config_from_file(
            parser.parse_args(["--config_file", toml_path]), parser
        )
    assert args.network_args == [
        "rank_dropout=0.1",
        "loraplus_lr_ratio=4",
        "conv_dim=4",
        "conv_alpha=2",
    ]
    kwargs = NetworkTrainer.parse_network_args(args)
    network = importlib.import_module(args.network_module).create_network(
        1.0,
        args.network_dim,
        args.network_alpha,
        None,
        [],
        torch.nn.Module(),
        neuron_dropout=args.network_dropout,
        **kwargs,
    )
    assert (network.conv_lora_dim, network.conv_alpha) == (4, 2.0)
    assert (network.rank_dropout, network.loraplus_lr_ratio) == (0.1, 4.0)


# The widgets


def test_the_box_is_a_gui_only_field_and_network_args_has_no_widget():
    box = LORA_REGISTRY["extra_network_args"]
    assert box.gui_only and box.label == "Network args" and box.group == "network"
    assert LORA_REGISTRY["network_args"].hidden
    assert LORA_REGISTRY["network_module"].hidden  # derived only, the same way
    assert "extra_network_args" not in LECO_REGISTRY.names()
    assert not LECO_REGISTRY["network_args"].hidden


def test_the_box_explains_how_it_works():
    info = LORA_REGISTRY["extra_network_args"].info
    assert "added after" in info and "takes your value" in info
    assert "single quotes" in info and "no spaces" in info


def test_the_box_is_not_in_the_run_toml():
    assert "extra_network_args" not in run_toml("lora", extra_network_args="a=1")


# Save / Open


def test_save_writes_the_run_list_and_the_box_as_typed(tmp_path):
    form = _form(**LOCON, extra_network_args="exclude_patterns=foo")
    path, opened = _save_and_open(tmp_path, form)
    saved = toml.load(path)
    # A trainer's --config_file reads the file as it is: the whole run list.
    assert saved["network_args"] == _run_args(
        **LOCON, extra_network_args="exclude_patterns=foo"
    )
    assert saved["extra_network_args"] == "exclude_patterns=foo"
    assert opened["extra_network_args"] == "exclude_patterns=foo"


def test_a_saved_config_is_a_runnable_trainer_config(tmp_path):
    from train_network import NetworkTrainer

    form = _form(**LOCON, rank_dropout=0.1, extra_network_args="conv_dim=8")
    path, _ = _save_and_open(tmp_path, form)
    args = _read_config_from_file("train_network", toml.load(path))
    kwargs = NetworkTrainer.parse_network_args(args)
    assert (kwargs["rank_dropout"], kwargs["conv_dim"]) == ("0.1", "8")


def test_open_fills_only_the_box_and_the_run_does_not_double(tmp_path):
    form = _form(
        **LOCON, rank_dropout=0.1, extra_network_args="rank_dropout=0.1 conv_dim=8"
    )
    run = derive_lora(form, "sd15")["network_args"]
    for cycle in range(3):
        path, opened = _save_and_open(tmp_path, form, f"c{cycle}.toml")
        # Exactly as typed, including a pair equal to a derived one.
        assert opened["extra_network_args"] == "rank_dropout=0.1 conv_dim=8"
        form = {**form, "extra_network_args": opened["extra_network_args"]}
        assert derive_lora(form, "sd15")["network_args"] == run


def test_a_typed_pair_equal_to_a_derived_one_survives_a_change_of_the_field(tmp_path):
    form = _form(**LOCON, rank_dropout=0.1, extra_network_args="rank_dropout=0.1")
    _, opened = _save_and_open(tmp_path, form)
    reopened = {**form, **opened, "rank_dropout": 0.3}
    args = run_toml("lora", **reopened)["network_args"]
    assert dict(a.split("=", 1) for a in args)["rank_dropout"] == "0.1"


def test_save_with_nothing_typed_writes_no_box(tmp_path):
    path, opened = _save_and_open(tmp_path, _form(**LOCON))
    assert opened["extra_network_args"] == ""
    assert "extra_network_args" not in toml.load(path)


def test_a_config_saved_before_the_box_opens_with_an_empty_one(tmp_path):
    """v28.x saved network_args only (the derived list; a typed one was lost)."""
    path = tmp_path / "old.toml"
    path.write_text('network_args = ["preset=full", "conv_dim=4"]\n')
    opened = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))[0]
    assert opened["extra_network_args"] == ""
    # What the hidden component holds is never added to the run.
    assert _run_args(**LOCON, **{"network_args": opened["network_args"]}) == _run_args(
        **LOCON
    )


# v1 files


def test_a_v1_json_import_leaves_the_box_out_of_what_it_supplies(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text(json.dumps({**LOCON, "network_args": "exclude_patterns=foo"}))
    opened = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))[0]
    # A key the file does not give keeps the form's value: a preset never clears
    # or fills what the person typed.
    assert "extra_network_args" not in opened


def test_a_v1_json_that_names_the_box_sets_it(tmp_path):
    path = tmp_path / "v2like.json"
    path.write_text(json.dumps({**LOCON, "extra_network_args": "conv_dim=8"}))
    opened = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))[0]
    assert opened["extra_network_args"] == "conv_dim=8"


def test_a_v1_preset_load_keeps_the_typed_box(tmp_path):
    from kohya_gui_v2.tab_builder import form_updates

    path = tmp_path / "preset.json"
    path.write_text(json.dumps(LOCON))
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))
    updates = form_updates(list(LORA_REGISTRY), values, arch)
    by_name = dict(zip(LORA_REGISTRY.names(), updates))
    # gr.update() with no value: the component keeps what it holds.
    assert "value" not in by_name["extra_network_args"]


# Refused before the trainer starts


def _values(tmp_path, registry, derive, **overrides):
    out = tmp_path / "out"
    data = tmp_path / "data" / "1_x"
    out.mkdir(exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    form = {spec.name: spec.default for spec in registry}
    form.update(
        pretrained_model_name_or_path="model.safetensors",
        train_data_dir=str(data.parent),
        output_dir=str(out),
        resolution="512,512",
        architecture="sd15",
        **overrides,
    )
    return {**form, **derive(form, "sd15")}


def _prepare(registry, values, training_type, script):
    return prepare_run(
        registry,
        values,
        arch_key="sd15",
        training_type=training_type,
        arch_scripts={"sd15": script},
        required_cli_fields=None,
        headless=True,
    )


def test_lora_runs_with_a_key_value_box(tmp_path):
    values = _values(
        tmp_path, LORA_REGISTRY, derive_lora, extra_network_args="conv_dim=4"
    )
    run = _prepare(LORA_REGISTRY, values, "lora", "train_network.py")
    assert run.run_config["network_args"] == ["conv_dim=4"]


@pytest.mark.parametrize("typed", ["conv_dim", "conv_dim = 4", "a=1 b"])
def test_lora_refuses_a_token_without_equals(tmp_path, typed):
    values = _values(tmp_path, LORA_REGISTRY, derive_lora, extra_network_args=typed)
    with pytest.raises(RunNotReady) as refused:
        _prepare(LORA_REGISTRY, values, "lora", "train_network.py")
    token = "conv_dim" if typed.startswith("conv_dim") else "b"
    assert refused.value.message == (
        f"Network args: '{token}' is not key=value; write key=value with no spaces."
    )


def test_leco_refuses_a_token_without_equals(tmp_path):
    values = _values(tmp_path, LECO_REGISTRY, derive_leco, network_args="conv_dim")
    with pytest.raises(RunNotReady) as refused:
        _prepare(LECO_REGISTRY, values, "leco", "train_leco.py")
    assert "'conv_dim' is not key=value" in refused.value.message


def test_leco_key_value_box_is_unchanged(tmp_path):
    values = _values(
        tmp_path, LECO_REGISTRY, derive_leco, network_args="conv_dim=4 conv_alpha=2"
    )
    run = _prepare(LECO_REGISTRY, values, "leco", "train_leco.py")
    assert run.run_config["network_args"] == ["conv_dim=4", "conv_alpha=2"]
    assert derive_leco(values, "sd15").get("network_args") is None
