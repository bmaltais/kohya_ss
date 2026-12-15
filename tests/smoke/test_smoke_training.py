"""Layer 2 of #3621: each training mode still starts and trains a few steps.

Opt-in (``uv run pytest -m smoke tests/smoke``). Every case builds its command
through the GUI's own print-only path (the same entry layer 1 uses), runs it for
real, then checks the exit code, the logged loss and the file it wrote. A few
cases run a second time with the command v2's Print button builds
(``V2_CASES``, marker ``v2``, ids ``v2-<case>``): ``-m "smoke and v2"``.
"""

import os
import re
import subprocess
import time
from pathlib import Path

import pytest
import test_preset_commands as layer1

from kohya_gui import common_gui
from smoke import checks, commands
from smoke.matrix import (
    CASES,
    FAMILIES,
    SMOKE_BASE,
    V2_CASES,
    Case,
    Env,
    Fixture,
)

pytestmark = pytest.mark.smoke

DATA = Path(__file__).resolve().parent / "fixtures" / "img with spaces"
TIMEOUT_S = 420
# tqdm line of every sd-scripts trainer: "steps:  75%|..| 3/4 [..., avr_loss=0.05]" (TI prints loss=)
PROGRESS = re.compile(r"(\d+)/(\d+) \[[^\]]*(?:avr_)?loss=([^\],\s]+)")


def resolve_env(case: Case, request) -> dict:
    """The case's fields with every Env and Fixture filled in; skip when an Env is unset."""
    fields = {**FAMILIES.get(case.family, {}), **case.fields}
    missing = [
        v.name
        for v in fields.values()
        if isinstance(v, Env) and v.name not in os.environ
    ]
    if missing:
        pytest.skip(f"{', '.join(missing)} not set")
    resolved = {}
    for k, v in fields.items():
        if isinstance(v, Env):
            v = os.environ[v.name]
        elif isinstance(v, Fixture):
            v = request.getfixturevalue(v.name)
        resolved[k] = v
    return resolved


def merge_fields(fields: dict, out: Path) -> dict:
    paths = {
        "train_data_dir": str(DATA),
        "output_dir": str(out),
        "output_name": "smoke",
        "logging_dir": str(out / "logs"),
    }
    return {**SMOKE_BASE, **fields, **paths}


def build_argv(
    case: Case, fields: dict, out: Path, gui: str = "v1"
) -> tuple[list[str], dict]:
    merged = merge_fields(fields, out)
    accelerate = common_gui.get_executable_path("accelerate")
    build = commands.v2_argv if gui == "v2" else commands.v1_argv
    return build(case.tab, merged, accelerate)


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


def check_samples_with_the_lora(case: Case, fields: dict, out: Path, env: dict):
    """The tab's Make sample images button, on the LoRA the run just saved (the
    field is blank: it is the one the form saves), makes one 64 px image."""
    merged = {
        **merge_fields(fields, out),
        "sample_prompts": "a stub --w 64 --h 64 --s 2 --d 1",
        "sample_sampler": "euler_a",
    }
    shown = commands.v2_make_samples(
        case.tab, merged, common_gui.get_executable_path("accelerate"), env
    )
    pictures = list((out / "sample").glob("*.png"))
    assert len(pictures) == 1, f"expected one sample image in {out / 'sample'}"
    assert [name for _, name in shown] == [pictures[0].name]
    assert shown[0][0].size == (64, 64)


RUNS = [("v1", c) for c in CASES if not c.v2_only] + [
    ("v2", c) for c in CASES if c.id in V2_CASES or c.v2_only
]


@pytest.mark.parametrize(
    "gui, case",
    RUNS,
    ids=[c.id if gui == "v1" else f"v2-{c.id}" for gui, c in RUNS],
)
def test_trains_a_few_steps(gui, case: Case, request, tmp_path_factory, smoke_results):
    fields = resolve_env(case, request)
    run_id = case.id if gui == "v1" else f"v2-{case.id}"
    out = tmp_path_factory.mktemp(run_id)
    argv, toml_config = build_argv(case, fields, out, gui)

    env = common_gui.setup_environment()
    if case.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""  # a GPU box runs it on the CPU too
    start = time.time()
    proc = subprocess.run(
        argv,
        check=False,  # the exit code is asserted below with the log's tail
        env=env,
        cwd=layer1.REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",  # the trainer runs in UTF-8 mode (common_gui.setup_environment)
        errors="replace",
        timeout=TIMEOUT_S,
    )
    seconds = time.time() - start
    (out / "train.log").write_text(proc.stdout, encoding="utf-8")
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
            "case": run_id,
            "steps": steps,
            "loss": loss,
            "seconds": seconds,
            "checked": checked,
        }
    )
    if gui == "v2" and (case.cpu or case.samples):
        check_samples_with_the_lora(case, fields, out, env)
    for weights in out.glob("*.safetensors"):
        weights.unlink()  # keep the log, free the (tmpfs) space
    if case.load_xfail:
        pytest.xfail(case.load_xfail)
