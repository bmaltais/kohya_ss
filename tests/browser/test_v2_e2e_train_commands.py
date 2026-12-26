"""End to end, per training tab: a newcomer fills the essentials, presses
"Print training command" and gets a command that is valid.

Each test opens a tab, types what a first run needs (a model file, the smoke
fixture dataset, an output folder, the tab's task fields), picks an
architecture where there is a choice, presses the button and reads the command
v2 shows in its toast. It must name the architecture's sd-scripts script and
the run TOML written to the output folder must carry what was typed; the
command line and that TOML are then parsed by the script's own
``setup_parser()`` (layer 1's helpers, ``tests/test_preset_commands.py``).

Run: ``uv run pytest -m browser tests/browser`` (see conftest.py).
"""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
import test_preset_commands as layer1
import toml

from kohya_gui.accelerate_command import ACCELERATE_LAUNCH
from kohya_gui.extra_args import split_extra_args

from .test_v2_gui_browser import choose_architecture, open_sections, select_tab

FIXTURES = layer1.REPO_ROOT / "tests" / "smoke" / "fixtures"
DATASET = str(FIXTURES / "img with spaces")


@dataclass
class Run:
    tab: str  # tab label
    training_type: str
    script: str  # sd-scripts script the command must name
    arch: str | None = None  # None: leave the default architecture
    # field -> value typed; a Path-valued one names a file made for the run
    typed: dict = field(default_factory=dict)
    ticked: tuple = ()  # checkboxes ticked (they sit in a closed section)

    @property
    def id(self):
        return f"{self.training_type}-{self.arch or 'default'}"


CLI_FIELDS = ("prompts_file",)
MODEL = "model"  # a placeholder for the file made for the run


def lora(arch, script, **more):
    return Run(
        "LoRA",
        "lora",
        script,
        arch,
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_lora",
            "network_dim": "16",
            "network_alpha": "8",
            **more,
        },
    )


RUNS = [
    lora(None, "train_network.py"),
    lora("sdxl", "sdxl_train_network.py"),
    lora("flux1", "flux_train_network.py", clip_l=MODEL, t5xxl=MODEL, ae=MODEL),
    Run(
        "DreamBooth",
        "dreambooth",
        "train_db.py",
        None,
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_db",
        },
    ),
    Run(
        "DreamBooth",
        "dreambooth",
        "sdxl_train.py",
        "sdxl",
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_db_xl",
        },
    ),
    Run(
        "DreamBooth",
        "dreambooth",
        "flux_train.py",
        "flux1",
        {
            "pretrained_model_name_or_path": MODEL,
            "clip_l": MODEL,
            "t5xxl": MODEL,
            "ae": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_db_flux",
        },
    ),
    Run(
        "Finetune",
        "finetune",
        "fine_tune.py",
        None,
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "in_json": str(FIXTURES / "finetune_metadata.json"),
            "output_dir": "out",
            "output_name": "e2e_ft",
        },
    ),
    Run(
        "Finetune",
        "finetune",
        "sdxl_train.py",
        "sdxl",
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "in_json": str(FIXTURES / "finetune_metadata.json"),
            "output_dir": "out",
            "output_name": "e2e_ft_xl",
            "vae": MODEL,
        },
    ),
    Run(
        "Textual Inversion",
        "textual_inversion",
        "train_textual_inversion.py",
        None,
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_ti",
            "token_string": "e2etoken",
            "init_word": "painting",
            "num_vectors_per_token": "2",
        },
        ticked=("use_object_template",),
    ),
    Run(
        "Textual Inversion",
        "textual_inversion",
        "sdxl_train_textual_inversion.py",
        "sdxl",
        {
            "pretrained_model_name_or_path": MODEL,
            "train_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_ti_xl",
            "token_string": "e2etoken",
        },
    ),
    Run(
        "LeCo",
        "leco",
        "train_leco.py",
        None,
        {
            "pretrained_model_name_or_path": MODEL,
            "prompts_file": str(FIXTURES / "leco_prompts.toml"),
            "output_dir": "out",
            "output_name": "e2e_leco",
            "network_dim": "8",
        },
    ),
    Run(
        "LeCo",
        "leco",
        "sdxl_train_leco.py",
        "sdxl",
        {
            "pretrained_model_name_or_path": MODEL,
            "prompts_file": str(FIXTURES / "leco_prompts.toml"),
            "output_dir": "out",
            "output_name": "e2e_leco_xl",
        },
    ),
    Run(
        "Anima LLLite",
        "anima_lllite",
        "anima_train_control_net_lllite.py",
        None,
        {
            "pretrained_model_name_or_path": MODEL,
            "qwen3": MODEL,
            "vae": MODEL,
            "train_data_dir": DATASET,
            "conditioning_data_dir": DATASET,
            "output_dir": "out",
            "output_name": "e2e_lllite",
        },
    ),
]
TABS = {r.training_type: r.tab for r in RUNS}


def type_into(page, training_type, name, value):
    box = page.locator(
        f"#v2_{training_type}_{name} textarea, #v2_{training_type}_{name} input"
    ).first
    box.fill(value)
    box.blur()


def print_command(page):
    """Press Print and return the command v2 shows (its toast)."""
    page.locator(".v2-action-bar:visible").get_by_role(
        "button", name="Print training command"
    ).click()
    toast = page.locator(".toast-body", has_text="--config_file").first
    toast.wait_for(state="visible", timeout=15000)
    command = toast.locator(".toast-message-text").inner_text()
    page.locator(".toast-close").first.click()
    return split_extra_args(command)  # keeps the backslashes of Windows paths


def drive(page, run: Run, tmp_path: Path):
    """What a newcomer does on `run`'s tab; returns (argv, run TOML)."""
    select_tab(page, run.tab, run.training_type)
    if run.arch:
        choose_architecture(page, run.training_type, run.arch)
    typed = {}
    for name, value in run.typed.items():
        if value == MODEL:
            value = tmp_path / "model.safetensors"
            value.write_bytes(b"")
        elif value == "out":
            value = tmp_path / "out"
            value.mkdir(exist_ok=True)
        typed[name] = str(value)
        type_into(page, run.training_type, name, str(value))
    if run.ticked:
        open_sections(page, run.training_type)
        for name in run.ticked:
            page.locator(f"#v2_{run.training_type}_{name} input[type=checkbox]").check()
    # Gradio takes the last typed value a moment after the blur.
    page.wait_for_timeout(300)
    argv = print_command(page)
    config_path = Path(argv[-1])
    assert argv[-2] == "--config_file", argv
    assert config_path.parent == tmp_path / "out", argv
    return argv, typed, toml.loads(config_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("training_type", list(TABS))
def test_a_newcomer_reaches_a_valid_printed_command(page, tmp_path, training_type):
    parsers = layer1.Parsers()
    for number, run in enumerate(r for r in RUNS if r.training_type == training_type):
        run_dir = tmp_path / str(number)
        run_dir.mkdir()
        argv, typed, config = drive(page, run, run_dir)

        script, args = layer1.split_command(argv)
        assert script + ".py" == run.script, (run.id, argv)
        assert tuple(argv[:3]) == ACCELERATE_LAUNCH, (run.id, argv)

        for name, value in typed.items():
            if name in CLI_FIELDS:  # LeCo's trainer takes it before --config_file
                assert argv[argv.index(f"--{name}") + 1] == value, (run.id, name)
                continue
            expected = int(value) if value.isdigit() else value
            assert config.get(name) == expected, (run.id, name, config.get(name))

        for name in run.ticked:
            assert config.get(name) is True, (run.id, name)

        parser = parsers.get(script)
        problems = layer1.cli_problems(parser, script, args)
        problems += layer1.toml_problems(parser, script, config)
        assert not [str(p) for p in problems], run.id
    assert not page.browser_errors
