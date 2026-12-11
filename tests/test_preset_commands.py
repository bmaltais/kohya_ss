"""Layer 1 of #3621: every shipped preset still builds a command sd-scripts accepts.

For each training tab and each preset under ``presets/`` (plus the tab defaults,
and one case per LoRA type), this drives the GUI's own wiring in print-only mode:
the tab's ``load_configuration`` / ``apply_preset`` entry loads the preset, then
its ``print_command`` entry runs ``train_model(print_only=True)``. The command
and the TOML it wrote are then checked against the target script's own
``setup_parser()``:

* every CLI flag after the script parses;
* every TOML key is a parser dest (``read_config_from_file`` accepts unknown
  keys silently, so this is checked explicitly);
* every TOML value has the type the parser declares and is one of its
  ``choices``;
* ``network_module`` imports and ``optimizer_type`` / ``optimizer_args`` are
  accepted by ``library.optimizer.get_optimizer`` on a one-element CPU tensor.

No GPU, no model download: the model and dataset paths are scratch files.
Mismatches found on the pinned sd-scripts live in ``KNOWN_MISMATCHES``. Each one
has a ``xfail(strict=True)`` test, so fixing it turns that test into a failure
that asks for the entry to be removed. Anything not listed fails
``test_command_accepted_by_sd_scripts`` and names tab, preset and key.
"""

import argparse
import functools
import importlib
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gradio as gr
import pytest
import toml

from kohya_gui import common_gui
from kohya_gui.class_gui_config import KohyaSSGUIConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
SD_SCRIPTS = REPO_ROOT / "sd-scripts"
PRESETS_DIR = REPO_ROOT / "presets"
if str(SD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SD_SCRIPTS))

# TOML keys the GUI consumes itself and that never reach an sd-scripts parser.
# A key goes here only with the reason it is safe. Nothing qualifies today:
# the GUI-only keys it writes (see KNOWN_MISMATCHES) do land in the TOML.
GUI_ONLY_TOML_KEYS: dict[str, str] = {}


@dataclass(frozen=True)
class Problem:
    kind: str  # flag | cli | toml-key | toml-value | network | optimizer
    key: str
    script: str
    detail: str

    def __str__(self) -> str:
        if self.kind == "flag":
            return f"{self.key} not accepted by {self.script}.py"
        if self.kind == "toml-key":
            return f"toml key {self.key} not accepted by {self.script}.py"
        if self.kind == "toml-value":
            return f"toml key {self.key}: {self.detail}"
        return f"{self.kind} {self.key}: {self.detail}"


# (kind, key) -> reason. Real mismatches found on the pinned sd-scripts, shown
# as strict xfails: each is a bug to triage, not something to hide.
KNOWN_MISMATCHES: dict[tuple[str, str], str] = {
    ("cli", "train_leco"): (
        "train_leco.py declares --prompts_file required=True, argparse checks it "
        "before read_config_from_file, and the GUI only writes it to the TOML: "
        "the LeCo tab cannot start a run"
    ),
    (
        "cli",
        "sdxl_train_leco",
    ): "same as train_leco: --prompts_file is only in the TOML",
    ("toml-key", "epoch"): (
        "GUI-only value (it computes max_train_steps from it) is also written to "
        "the TOML; sd-scripts has max_train_epochs and silently ignores epoch"
    ),
    ("toml-key", "noise_offset_type"): (
        "GUI-only selector (Original/Multires) is written to the TOML; ignored"
    ),
    ("toml-key", "learning_rate_te"): (
        "flux/sd3/anima/lumina trainers have no learning_rate_te: the GUI's text "
        "encoder LR is silently ignored there"
    ),
    ("toml-key", "prior_loss_weight"): (
        "sdxl_train/sd3_train/flux_train have no prior_loss_weight (only train_db "
        "does): the GUI value is silently ignored"
    ),
    ("toml-key", "train_text_encoder"): (
        "flux/anima/lumina fine-tune trainers have no train_text_encoder: silently ignored"
    ),
    ("toml-value", "bucket_reso_steps"): (
        "presets store 64.0 / 1.0 and the GUI passes the float through; the "
        "parser declares int, and TOML values skip argparse's int() conversion"
    ),
    ("toml-value", "dynamo_backend"): (
        "GUI writes accelerate's 'no'; the parser's choices exclude it. TOML values "
        "skip argparse, and sd-scripts reads it only with --torch_compile: benign"
    ),
    ("toml-value", "max_token_length"): (
        "GUI writes 75; the parser accepts None, 150 or 225. TOML values skip "
        "argparse, but 75 takes sd-scripts' long-prompt path instead of the default"
    ),
    ("toml-value", "persistent_data_loader_workers"): (
        "finetune/dreambooth write int(...) (0 or 1) for a store_true flag; works "
        "only because 0/1 are falsy/truthy"
    ),
}

# tab name -> (kohya_gui module, name of its *_tab function, preset subfolder)
TABS = {
    "lora": ("lora_gui", "lora_tab", "lora"),
    "dreambooth": ("dreambooth_gui", "dreambooth_tab", "dreambooth"),
    "finetune": ("finetune_gui", "finetune_tab", "finetune"),
    "textual_inversion": ("textual_inversion_gui", "ti_tab", None),
    "leco": ("leco_gui", "leco_tab", None),
    "anima_lllite": ("anima_lllite_gui", "anima_lllite_tab", None),
}

# Family checkboxes per tab. Applied on top of the tab defaults.
FAMILIES = {
    "lora": {
        "sdxl": {"sdxl": True},
        "sd3": {"sd3_checkbox": True},
    },
    "dreambooth": {
        "sdxl": {"sdxl": True},
        "sd3": {"sd3_checkbox": True},
        "flux1": {"flux1_checkbox": True},
    },
    "finetune": {
        "sdxl": {"sdxl": True},
        "sd3": {"sd3_checkbox": True},
        "flux1": {"flux1_checkbox": True},
        "anima": {"anima_checkbox": True},
        "lumina": {"lumina_checkbox": True},
    },
    "textual_inversion": {"sdxl": {"sdxl": True}},
    "leco": {"sdxl": {"sdxl": True}},
}

# LoRA types that need a model-family checkbox to pass the GUI's own checks.
LORA_TYPE_FAMILY = {
    "Anima": {"anima_checkbox": True},
    "Flux1": {"flux1_checkbox": True},
    "Flux1 OFT": {"flux1_checkbox": True},
    "HunyuanImage-2.1": {"hunyuan_image_checkbox": True},
    "Lumina": {"lumina_checkbox": True},
    "Kohya LoHa": {"sdxl": True},
    "Kohya LoKr": {"sdxl": True},
}


@dataclass(frozen=True)
class Case:
    tab: str
    name: str
    preset: Path | None = None
    overrides: tuple[tuple[str, Any], ...] = ()

    @property
    def label(self) -> str:
        return f"{self.tab}-{self.name}"


@dataclass
class Harness:
    module: Any
    registry: list
    entries: dict

    @property
    def components(self) -> dict:
        return self.entries["components"]


@functools.cache
def harness(tab: str) -> Harness:
    module_name, tab_fn, _ = TABS[tab]
    module = importlib.import_module(f"kohya_gui.{module_name}")
    with gr.Blocks():
        getattr(module, tab_fn)(headless=True, config=KohyaSSGUIConfig())
    return Harness(
        module, module.last_built_field_registry, module.last_built_gui_entries
    )


def _choice_values(component) -> list:
    return [c[1] if isinstance(c, (tuple, list)) else c for c in component.choices]


def build_cases() -> list[Case]:
    cases = []
    for tab, (_, _, preset_dir) in TABS.items():
        cases.append(Case(tab, "defaults"))
        for fam, overrides in FAMILIES.get(tab, {}).items():
            cases.append(
                Case(tab, f"defaults[{fam}]", overrides=tuple(overrides.items()))
            )
        if preset_dir:
            root = PRESETS_DIR / preset_dir
            for path in sorted(root.rglob("*.json")):
                rel = path.relative_to(root)
                if rel.parts[0] == "user_presets":
                    continue
                cases.append(Case(tab, f"presets/{preset_dir}/{rel}", preset=path))
    lora_type = dict(harness("lora").registry)["LoRA_type"]
    for lora in _choice_values(lora_type):
        family = LORA_TYPE_FAMILY.get(lora, {})
        overrides = {"LoRA_type": lora, **family}
        cases.append(Case("lora", f"type[{lora}]", overrides=tuple(overrides.items())))
    return cases


CASES = build_cases()


# ---------------------------------------------------------------- scratch data


@pytest.fixture(scope="module")
def scratch():
    with tempfile.TemporaryDirectory(prefix="preset-commands-") as tmp:
        root = Path(tmp)
        (root / "data" / "1_img").mkdir(parents=True)
        (root / "out").mkdir()
        (root / "model.safetensors").write_bytes(b"")
        (root / "empty.toml").write_text("")
        yield root


# Fields the GUI validates as existing paths before it builds a command. A
# preset names files of the author's machine, so each is pointed at scratch.
MODEL_FIELDS = (
    "pretrained_model_name_or_path",
    "vae",
    "anima_qwen3",
    "anima_vae",
    "anima_llm_adapter_path",
)
# Filled with the scratch model when empty, so the flag is emitted and checked.
REQUIRED_MODEL_FIELDS = ("pretrained_model_name_or_path", "anima_qwen3", "anima_vae")
FILE_FIELDS = ("network_weights",)
TOML_FIELDS = ("dataset_config", "log_tracker_config")
FOLDER_FIELDS = ("resume", "anima_t5_tokenizer_path")
ALWAYS_SCRATCH_DIRS = {
    "train_data_dir": "data",
    "image_folder": "data",
    "conditioning_data_dir": "data",
    "output_dir": "out",
    "logging_dir": "out",
    "train_dir": "out",
}


def scratch_paths(values: dict, root: Path) -> dict:
    """Return ``values`` with every environment-specific path made valid."""
    values = dict(values)
    for key, sub in ALWAYS_SCRATCH_DIRS.items():
        if key in values:
            values[key] = str(root / sub)
    if "prompts_file" in values:
        values["prompts_file"] = str(root / "empty.toml")
    if "reg_data_dir" in values:
        values["reg_data_dir"] = ""
    for key in MODEL_FIELDS:
        if key not in values:
            continue
        current = values[key]
        empty_ok = key not in REQUIRED_MODEL_FIELDS
        if not (current and common_gui.validate_model_path(current)) and not (
            empty_ok and not current
        ):
            values[key] = str(root / "model.safetensors")
    for key in FILE_FIELDS:
        if values.get(key) and not os.path.isfile(values[key]):
            values[key] = str(root / "model.safetensors")
    for key in TOML_FIELDS:
        if values.get(key) and not os.path.isfile(values[key]):
            values[key] = str(root / "empty.toml")
    for key in FOLDER_FIELDS:
        if values.get(key) and not os.path.isdir(values[key]):
            values[key] = str(root / "data")
    lycoris = values.get("LyCORIS_preset")
    if lycoris and lycoris not in _lycoris_choices() and not os.path.isfile(lycoris):
        values["LyCORIS_preset"] = str(root / "empty.toml")
    return values


@functools.cache
def _lycoris_choices() -> frozenset:
    from kohya_gui import lora_gui

    return frozenset(lora_gui.LYCORIS_PRESETS_CHOICES)


# ------------------------------------------------------- GUI command building


def _gui_values(h: Harness, case: Case) -> dict:
    """Field name -> value, as the GUI holds it after the case's preset load."""
    data = {comp: comp.value for _, comp in h.registry}
    c = h.components
    data[c["dummy_db_false"]] = False
    data[c["dummy_db_true"]] = False
    data[c["config_file_name"]] = ""
    if "training_preset" in c:
        data[c["training_preset"]] = "none"
    if case.preset is not None:
        preset_root = PRESETS_DIR / TABS[case.tab][2]
        if "apply_preset" in h.entries:
            data[c["training_preset"]] = str(
                case.preset.relative_to(preset_root).with_suffix("")
            )
            data[c["dummy_db_true"]] = True  # the entry's apply_preset flag
            result = h.entries["apply_preset"](data)
        else:
            data[c["config_file_name"]] = str(case.preset)
            result = h.entries["load_configuration"](data)
        assert result is not None, f"{case.preset} could not be opened by the GUI"
        values = {name: result[comp] for name, comp in h.registry}
        assert values != {
            name: data[comp] for name, comp in h.registry
        }, f"loading {case.preset.name} changed no field"
    else:
        values = {name: data[comp] for name, comp in h.registry}
    values.update(dict(case.overrides))
    return values


class _ErrorLog(logging.Handler):
    """Collects the ERROR lines train_model logs when it refuses to build."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def build_command(case: Case, root: Path) -> tuple[list[str], dict]:
    """Run the tab's print-command entry; return (argv, TOML contents)."""
    h = harness(case.tab)
    values = scratch_paths(_gui_values(h, case), root)
    c = h.components
    data = {comp: values[name] for name, comp in h.registry}
    data[c["dummy_headless"]] = True
    data[c["dummy_db_true"]] = True
    data[c["dummy_db_false"]] = False
    captured, errors = [], _ErrorLog()
    logging.getLogger().addHandler(errors)
    with (
        patch.object(h.module, "get_executable_path", return_value="accelerate"),
        patch.object(
            h.module,
            "print_command_and_toml",
            lambda cmd, path: captured.append((cmd, path)),
        ),
    ):
        try:
            h.entries["print_command"](data)
        finally:
            logging.getLogger().removeHandler(errors)
    assert captured, f"no command built: {'; '.join(errors.messages) or 'see log'}"
    run_cmd, toml_path = captured[0]
    with open(toml_path, encoding="utf-8") as f:
        return [str(a) for a in run_cmd], toml.load(f)


# ------------------------------------------------------ sd-scripts validation


class ParserError(Exception):
    pass


class Parsers:
    """One ``setup_parser()`` per sd-scripts script, built on first use."""

    def __init__(self):
        self._parsers: dict[str, argparse.ArgumentParser] = {}

    def get(self, script: str) -> argparse.ArgumentParser:
        if script not in self._parsers:
            parser = importlib.import_module(script).setup_parser()

            def error(message):
                raise ParserError(message)

            parser.error = error
            self._parsers[script] = parser
        return self._parsers[script]


def split_command(argv: list[str]) -> tuple[str, list[str]]:
    for i, token in enumerate(argv):
        if token.endswith(".py"):
            return Path(token).stem, argv[i + 1 :]
    raise AssertionError(f"no script in command: {argv}")


def cli_problems(parser, script: str, args: list[str]) -> list[Problem]:
    try:
        _, extras = parser.parse_known_args(args)
    except ParserError as e:
        return [Problem("cli", script, script, f"command line rejected: {e}")]
    return [Problem("flag", t, script, "") for t in extras if t.startswith("-")]


def _value_problem(action, value) -> str | None:
    """Why ``value`` is not what ``action`` declares, or None.

    argparse never validates a value that arrives through the TOML namespace,
    so sd-scripts would take these as they are.
    """
    if action.choices is not None:
        for item in value if isinstance(value, list) else [value]:
            if item not in action.choices:
                return f"{item!r} not in choices {list(action.choices)}"
    if isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse.BooleanOptionalAction,
        ),
    ):
        return None if isinstance(value, bool) else f"expected bool, got {value!r}"
    if action.nargs in ("*", "+") or isinstance(action.nargs, int):
        if not isinstance(value, list):
            return f"expected list, got {value!r}"
        items = value
    else:
        items = [value]
    expected = {int: (int,), float: (int, float), str: (str,), None: (str,)}.get(
        action.type
    )
    for item in items if expected else ():
        if isinstance(item, bool) or not isinstance(item, expected):
            return f"expected {getattr(action.type, '__name__', 'str')}, got {item!r}"
    return None


def toml_problems(parser, script: str, config: dict) -> list[Problem]:
    flat = {}
    for key, value in config.items():  # read_config_from_file flattens sections
        flat.update(value if isinstance(value, dict) else {key: value})
    actions = {a.dest: a for a in parser._actions if a.dest != "help"}
    problems = []
    for key, value in flat.items():
        if key in GUI_ONLY_TOML_KEYS:
            continue
        if key not in actions:
            problems.append(Problem("toml-key", key, script, ""))
        elif detail := _value_problem(actions[key], value):
            problems.append(Problem("toml-value", key, script, detail))
    return problems


def network_problems(config: dict, script: str) -> list[Problem]:
    name = config.get("network_module")
    if not name:
        return []
    try:
        module = importlib.import_module(name)
    except Exception as e:  # any import failure means the network cannot load
        return [Problem("network", name, script, f"not importable: {e!r}")]
    if not hasattr(module, "create_network"):
        return [Problem("network", name, script, "has no create_network()")]
    return []


def optimizer_problems(parser, config: dict, script: str) -> list[Problem]:
    """Build the optimizer on a one-element CPU tensor, as sd-scripts would."""
    if "optimizer_type" not in config and "optimizer_args" not in config:
        return []
    import torch
    from library.optimizer import get_optimizer

    args = argparse.Namespace(**{a.dest: a.default for a in parser._actions})
    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
    try:
        get_optimizer(args, [torch.nn.Parameter(torch.zeros(1))])
    except (ImportError, RuntimeError, OSError):
        return []  # needs a GPU or an optional package: not a GUI mismatch
    except Exception as e:
        key = f"{config.get('optimizer_type')} {config.get('optimizer_args')}"
        return [Problem("optimizer", key, script, f"rejected by get_optimizer: {e!r}")]
    return []


class Results:
    """Problems per case, computed once and shared by every test in the module."""

    def __init__(self, root: Path):
        self.root = root
        self.parsers = Parsers()
        self._problems: dict[str, list[Problem]] = {}

    def problems(self, case: Case) -> list[Problem]:
        if case.label not in self._problems:
            argv, config = build_command(case, self.root)
            script, args = split_command(argv)
            parser = self.parsers.get(script)
            self._problems[case.label] = (
                cli_problems(parser, script, args)
                + toml_problems(parser, script, config)
                + network_problems(config, script)
                + optimizer_problems(parser, config, script)
            )
        return self._problems[case.label]

    def all_problems(self) -> list[tuple[Case, Problem]]:
        return [(c, p) for c in CASES for p in self.problems(c)]


@pytest.fixture(scope="module")
def results(scratch):
    return Results(scratch)


# ------------------------------------------------------------------- the tests


def is_known(problem: Problem) -> bool:
    return (problem.kind, problem.key) in KNOWN_MISMATCHES


@pytest.mark.parametrize("case", [pytest.param(c, id=c.label) for c in CASES])
def test_command_accepted_by_sd_scripts(case: Case, results):
    unexpected = [p for p in results.problems(case) if not is_known(p)]
    if unexpected:
        pytest.fail("\n".join(f"{case.label}: {p}" for p in unexpected), pytrace=False)


@pytest.mark.parametrize(
    "known",
    [
        pytest.param(
            k,
            id=f"{k[0]}:{k[1]}",
            marks=pytest.mark.xfail(strict=True, reason=reason),
        )
        for k, reason in KNOWN_MISMATCHES.items()
    ],
)
def test_known_mismatch_still_present(known, results):
    """Fails while the mismatch exists (xfail). Passing means it is fixed: drop the entry."""
    hits = [
        f"{c.label}: {p}" for c, p in results.all_problems() if (p.kind, p.key) == known
    ]
    assert not hits, f"{len(hits)} cases, e.g.\n" + "\n".join(hits[:3])


def test_every_tab_has_cases():
    assert {c.tab for c in CASES} == set(TABS)
    for tab, (_, _, preset_dir) in TABS.items():
        if preset_dir:
            assert any(c.tab == tab and c.preset for c in CASES), tab
