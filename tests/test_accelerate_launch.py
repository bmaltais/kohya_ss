"""Both GUIs start training as a Python module, never through a console script.

Windows 11 Smart App Control blocks the unsigned ``accelerate.exe`` in the venv
(#3723), which ``uv run accelerate`` resolves to as well.
"""

import os
import sys

import pytest
import test_preset_commands as layer1
from smoke import commands
from smoke.matrix import CASES
from test_v2_smoke_commands import merged_fields

PREFIX = [sys.executable, "-m", "accelerate.commands.launch"]
CONSOLE_SCRIPTS = {"accelerate", "accelerate.exe", "uv", "uv.exe"}


def assert_launches_the_module(argv):
    assert argv[: len(PREFIX)] == PREFIX, argv
    script = next(n for n, arg in enumerate(argv) if arg.endswith(".py"))
    names = {os.path.basename(arg).lower() for arg in argv[:script]}
    assert not names & CONSOLE_SCRIPTS, argv


scratch = layer1.scratch  # the fixture: a dataset, a model file, an output folder


@pytest.mark.parametrize("tab", layer1.TABS)
def test_classic_gui(tab, scratch):
    argv, _ = layer1.build_command(layer1.Case(tab, "defaults"), scratch)
    assert_launches_the_module(argv)


def test_new_gui(tmp_path):
    case = next(c for c in CASES if c.id == "cpu-sd15-lora")
    argv, _ = commands.v2_argv(case.tab, merged_fields(case, tmp_path))
    assert_launches_the_module(argv)
