"""v2's Print button builds the same command v1 does, for every smoke case.

Each case of the GPU smoke matrix (``tests/smoke/matrix.py``, written in v1's
field names) is built twice, no GPU and no browser: through v1's print-command
entry (layer 1) and through the function v2's Print button calls
(``tests/smoke/commands.py``). The script, its arguments and every key of the
run TOML must agree, except where this file lists why they may not. A
difference that is not explained here fails the test.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import test_preset_commands as layer1
from smoke import commands
from smoke.matrix import CASES, FAMILIES, SMOKE_BASE, Env, Fixture

# v2-only cases have no v1 command to compare with: each is checked on its own.
# case id -> (network_module, network_args the case's fields must produce)
V2_ONLY_NETWORKS = {
    "sd15-oftv2-native": ("networks.oft_v2", ["block_size=8"]),
    "sd15-boft-native": (
        "networks.boft",
        ["block_size=8", "boft_n_butterfly_factor=2"],
    ),
}

DATA = layer1.REPO_ROOT / "tests" / "smoke" / "fixtures" / "img with spaces"


def anywhere(case):
    return True


def finetune(case):
    return case.tab == "finetune"


# v1 key -> (why v2 sends a different value or none, the cases it holds for).
# Each is deliberate; the same key differing anywhere else still fails.
WARMUP = (
    "v1's LR warmup (%) defaults to 10, sent as 0.1; v2 has no percentage "
    "field (W7c) and its warmup steps default to 0"
)
SAMPLE_PROMPTS = (
    "v1 always writes a prompt file under output_dir; v2 sets the key only "
    "when there are prompts (and no sample_every_n_*, the trainer ignores both)"
)
IN_JSON = (
    "with no metadata folder v1 sends '/meta_lat.json'; v2 sends nothing "
    "(its field is the whole path, blank here)"
)
TRAIN_DATA_DIR = (
    "with a dataset_config v1 leaves the image folder out; v2 sends it "
    "(sd-scripts takes the folders from the config)"
)
DELIBERATE = {
    "lr_warmup_steps": (WARMUP, anywhere),
    "sample_prompts": (SAMPLE_PROMPTS, anywhere),
    "in_json": (IN_JSON, finetune),
    "train_data_dir": (TRAIN_DATA_DIR, finetune),
}
# accelerate flags v1 sends and v2 leaves out, with the value that is the default
ACCELERATE_DEFAULTS = {"--dynamo_backend": "no"}


def merged_fields(case, root: Path) -> dict:
    """The case's fields as the smoke runner sends them, with every model path
    pointed at an empty scratch file."""
    model = root / "model.safetensors"
    model.write_bytes(b"")
    fields = {**FAMILIES.get(case.family, {}), **case.fields}
    fields = {
        k: str(model) if isinstance(v, (Env, Fixture)) else v for k, v in fields.items()
    }
    (root / "out").mkdir(exist_ok=True)
    paths = {
        "train_data_dir": str(DATA),
        "output_dir": str(root / "out"),
        "output_name": "smoke",
        "logging_dir": str(root / "out" / "logs"),
    }
    return {**SMOKE_BASE, **fields, **paths}


def split_argv(argv):
    """(accelerate flags, script name, script flags) with the TOML path made constant."""
    i = next(n for n, a in enumerate(argv) if a.endswith(".py"))
    launch = argv.index("launch")
    script_args = [
        # Any separator: Windows paths use "\\".
        "<toml>" if a.endswith(".toml") and os.path.dirname(a) else a
        for a in argv[i + 1 :]
    ]
    flags = {}
    rest = argv[launch + 1 : i]
    for n in range(0, len(rest), 2):
        flags[rest[n]] = rest[n + 1]
    return flags, Path(argv[i]).name, sorted(script_args)


def same_number(a, b) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == b


def normalised(value):
    """network_args strings with their numbers compared as numbers ('0.0' is '0')."""
    if isinstance(value, list):
        return [normalised(v) for v in value]
    if isinstance(value, str) and "=" in value:
        key, _, text = value.partition("=")
        try:
            return key, float(text)
        except ValueError:
            return value
    return value


def unexplained(case, key, v1, v2, parser_default) -> str | None:
    """Why v1 and v2 may differ on `key`: None when it is not explained."""
    if key in DELIBERATE and DELIBERATE[key][1](case):
        return None
    if v1 == v2 or same_number(v1, v2) or normalised(v1) == normalised(v2):
        return None
    if v1 is None and (v2 == parser_default or same_number(v2, parser_default)):
        return None  # v2 sends what the trainer would use anyway
    if v1 is None and v2 == 0 and parser_default is None:
        return None  # v2 sends 0 for "off" where the trainer's default is unset
    if v2 is None and v1 == []:
        return None  # v1 sends an empty list
    return f"{key}: v1={v1!r} v2={v2!r} (trainer default {parser_default!r})"


@pytest.fixture(scope="module")
def parsers():
    return layer1.Parsers()


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if not c.v2_only],
    ids=lambda c: c.id,  # v1 has no v2-only type
)
def test_v2_print_command_matches_v1(case, tmp_path, parsers):
    fields = merged_fields(case, tmp_path)
    v1_argv, v1_toml = commands.v1_argv(case.tab, fields, "accelerate")
    v2_argv, v2_toml = commands.v2_argv(case.tab, fields, "accelerate")

    flags1, script1, args1 = split_argv(v1_argv)
    flags2, script2, args2 = split_argv(v2_argv)
    assert script2 == script1
    assert args2 == args1  # --config_file, and LeCo's --prompts_file
    for flag, default in ACCELERATE_DEFAULTS.items():
        flags1 = {k: v for k, v in flags1.items() if (k, v) != (flag, default)}
        flags2 = {k: v for k, v in flags2.items() if (k, v) != (flag, default)}
    assert flags2 == flags1

    parser = parsers.get(script1.removesuffix(".py"))
    defaults = {a.dest: a.default for a in parser._actions}
    problems = [
        message
        for key in sorted(set(v1_toml) | set(v2_toml))
        if (
            message := unexplained(
                case, key, v1_toml.get(key), v2_toml.get(key), defaults.get(key)
            )
        )
    ]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "case", [c for c in CASES if c.v2_only], ids=lambda c: c.id
)  # no v1 to compare with: the command must be the trainer's own
def test_v2_only_command_is_one_the_trainer_parses(case, tmp_path, parsers):
    argv, config = commands.v2_argv(
        case.tab, merged_fields(case, tmp_path), "accelerate"
    )
    _, script, args = split_argv(argv)
    parser = parsers.get(script.removesuffix(".py"))
    problems = layer1.cli_problems(parser, script, args)
    problems += layer1.toml_problems(parser, script, config)
    assert not [str(p) for p in problems]
    assert layer1.network_problems(config, script) == []


@pytest.mark.parametrize(
    "case", [c for c in CASES if c.id in V2_ONLY_NETWORKS], ids=lambda c: c.id
)
def test_v2_only_print_command_is_valid(case, tmp_path, parsers):
    from library.args import read_config_from_file

    module, network_args = V2_ONLY_NETWORKS[case.id]
    argv, config = commands.v2_argv(
        case.tab, merged_fields(case, tmp_path), "accelerate"
    )
    _, script, _ = split_argv(argv)
    parser = parsers.get(script.removesuffix(".py"))

    assert not layer1.toml_problems(parser, script, config)
    assert config["network_module"] == module
    assert config["network_args"] == network_args
    assert "network_dim" not in config
    assert "network_alpha" not in config

    toml_path = next(a for a in argv if a.endswith(".toml"))
    with patch.object(sys, "argv", ["prog", "--config_file", toml_path]):
        args = read_config_from_file(
            parser.parse_args(["--config_file", toml_path]), parser
        )
    assert args.network_module == module
    assert args.network_args == network_args
