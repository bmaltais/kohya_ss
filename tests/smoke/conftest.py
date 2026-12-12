"""Opt-in marker for the GPU smoke runner (layer 2 of #3621).

Everything under ``tests/smoke`` carries the ``smoke`` marker and is deselected
unless the run asks for it (``pytest -m smoke tests/smoke``), so ``pytest tests/``
stays a CPU-only run.
"""

from pathlib import Path

import pytest

SMOKE_DIR = Path(__file__).resolve().parent
RESULTS = pytest.StashKey[list]()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "smoke: GPU smoke training run (opt-in: pytest -m smoke tests/smoke)"
    )
    config.addinivalue_line(
        "markers",
        'cpu: smoke case that needs no GPU (pytest -m "smoke and cpu" tests/smoke)',
    )
    config.addinivalue_line(
        "markers",
        'v2: smoke case run with the command v2 builds (pytest -m "smoke and v2" tests/smoke)',
    )
    config.stash[RESULTS] = []


def _in_smoke(item) -> bool:
    return SMOKE_DIR in Path(str(item.path)).parents


def pytest_collection_modifyitems(config, items):
    smoke = [i for i in items if _in_smoke(i)]
    for item in smoke:
        item.add_marker(pytest.mark.smoke)
        params = getattr(getattr(item, "callspec", None), "params", {})
        if getattr(params.get("case"), "cpu", False):
            item.add_marker(pytest.mark.cpu)
        if params.get("gui") == "v2":
            item.add_marker(pytest.mark.v2)
    if "smoke" in (config.getoption("markexpr") or ""):
        return
    config.hook.pytest_deselected(items=smoke)
    items[:] = [i for i in items if not _in_smoke(i)]


@pytest.fixture(scope="session")
def random_sd15(tmp_path_factory) -> str:
    """Path of a random-init SD1.5 checkpoint (about 2 GB, 30 s to write)."""
    from smoke.random_sd15 import write_random_sd15

    path = tmp_path_factory.mktemp("random_sd15") / "random_sd15.safetensors"
    return str(write_random_sd15(path))


@pytest.fixture(scope="session")
def smoke_results(pytestconfig) -> list:
    return pytestconfig.stash[RESULTS]


def pytest_terminal_summary(terminalreporter, config):
    rows = config.stash[RESULTS]
    if not rows:
        return
    header = ("case", "steps", "last loss", "seconds", "output checked")
    table = [header] + [
        (r["case"], r["steps"], r["loss"], f"{r['seconds']:.0f}", r["checked"])
        for r in rows
    ]
    widths = [max(len(str(row[i])) for row in table) for i in range(len(header))]
    terminalreporter.section("smoke training summary")
    for n, row in enumerate(table):
        terminalreporter.write_line(
            "  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip()
        )
        if n == 0:
            terminalreporter.write_line("  ".join("-" * w for w in widths))
    terminalreporter.write_line(
        f"total {sum(r['seconds'] for r in rows):.0f} s over {len(rows)} runs"
    )
