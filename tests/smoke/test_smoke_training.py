"""Layer 2 of #3621: each training mode still starts and trains a few steps.

Opt-in (``uv run pytest -m smoke tests/smoke``). Every case builds its command
through the GUI's own print-only path (the same entry layer 1 uses), runs it for
real, then checks the exit code, the logged loss and the file it wrote.
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

import checks
import test_preset_commands as layer1
from kohya_gui import common_gui
from matrix import CASES, FAMILIES, SMOKE_BASE, Case, Env

pytestmark = pytest.mark.smoke

DATA = Path(__file__).resolve().parent / "fixtures" / "img with spaces"
ACCELERATE = Path(sys.executable).parent / "accelerate"
TIMEOUT_S = 420
# tqdm line of every sd-scripts trainer: "steps:  75%|..| 3/4 [..., avr_loss=0.05]" (TI prints loss=)
PROGRESS = re.compile(r"(\d+)/(\d+) \[[^\]]*(?:avr_)?loss=([^\],\s]+)")


def resolve_env(case: Case) -> dict:
    """The case's fields with every Env filled in; skip when one is unset."""
    fields = {**FAMILIES.get(case.family, {}), **case.fields}
    missing = [
        v.name
        for v in fields.values()
        if isinstance(v, Env) and v.name not in os.environ
    ]
    if missing:
        pytest.skip(f"{', '.join(missing)} not set")
    return {
        k: os.environ[v.name] if isinstance(v, Env) else v for k, v in fields.items()
    }


def build_argv(case: Case, fields: dict, out: Path) -> tuple[list[str], dict]:
    paths = {
        "train_data_dir": str(DATA),
        "output_dir": str(out),
        "output_name": "smoke",
        "logging_dir": str(out / "logs"),
    }
    merged = {**SMOKE_BASE, **fields, **paths}
    harness = layer1.harness(case.tab)
    seeded = layer1.Case(case.tab, case.id, overrides=tuple(merged.items()))
    values = layer1._gui_values(harness, seeded)
    return layer1.print_command(case.tab, values, accelerate=str(ACCELERATE))


def last_error(log: str) -> str:
    """The exception a crashed trainer printed, not accelerate's wrapper of it."""
    errors = re.findall(r"^[\w.]+(?:Error|Exception|Invalid): .*$", log, re.MULTILINE)
    errors = [e for e in errors if not e.startswith("subprocess.CalledProcessError")]
    return errors[-1] if errors else "no error line"


def last_progress(log: str) -> tuple[int, str]:
    matches = PROGRESS.findall(log)
    assert matches, "no progress line with avr_loss in the training log"
    steps, _, loss = matches[-1]
    return int(steps), loss


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_trains_a_few_steps(case: Case, tmp_path_factory, smoke_results):
    fields = resolve_env(case)
    out = tmp_path_factory.mktemp(case.id)
    argv, toml_config = build_argv(case, fields, out)

    start = time.time()
    proc = subprocess.run(
        argv,
        env=common_gui.setup_environment(),
        cwd=layer1.REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=TIMEOUT_S,
    )
    seconds = time.time() - start
    (out / "train.log").write_text(proc.stdout)
    tail = "\n".join(proc.stdout.splitlines()[-25:])
    assert (
        proc.returncode == 0
    ), f"exit code {proc.returncode}: {last_error(proc.stdout)}\nlog {out}/train.log\n{tail}"

    steps, loss = last_progress(proc.stdout)
    assert steps == case.steps, f"trained {steps} steps, expected {case.steps}"
    assert checks.is_finite(loss), f"loss is {loss}"

    checked = checks.check_output(case, toml_config, out / "smoke.safetensors")
    smoke_results.append(
        {
            "case": case.id,
            "steps": steps,
            "loss": loss,
            "seconds": seconds,
            "checked": checked,
        }
    )
    for weights in out.glob("*.safetensors"):
        weights.unlink()  # keep the log, free the (tmpfs) space
    if case.load_xfail:
        pytest.xfail(case.load_xfail)
