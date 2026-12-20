"""gui-uv.sh must start every `uv run` after the GUI with the environment it synced.

A bare `uv run` syncs the default groups (cuda on Linux). The training launch
(`uv run accelerate launch`) runs that bare `uv run`, so with --use-rocm or
--use-ipex it swapped the ROCm/XPU torch back to CUDA. The script therefore syncs
once with the chosen group and exports UV_NO_SYNC=1 for the GUI and its children.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "gui-uv.sh"

# A fake `uv` that records its argv and the UV_NO_SYNC it was given.
_SHIM = """#!/usr/bin/env bash
printf '%s | UV_NO_SYNC=%s\\n' "$*" "${UV_NO_SYNC:-}" >> "$UV_LOG"
if [ "$1" = sync ] && [ -n "$UV_FAIL_SYNC" ]; then exit 1; fi
"""


def _run_launcher(*args: str, fail_sync: bool = False) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        shim = bin_dir / "uv"
        shim.write_text(_SHIM, encoding="utf-8")
        shim.chmod(0o755)
        script = root / "gui-uv.sh"
        shutil.copy(_SCRIPT, script)
        log = root / "uv.log"
        env = {k: v for k, v in os.environ.items() if k != "UV_NO_SYNC"}
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
        env["UV_LOG"] = str(log)
        if fail_sync:
            env["UV_FAIL_SYNC"] = "1"
        subprocess.run(
            ["bash", str(script), *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


@unittest.skipIf(os.name == "nt", "gui-uv.sh is a POSIX shell script")
class TestGuiUvLaunch(unittest.TestCase):
    def test_failed_sync_does_not_start_the_gui(self) -> None:
        calls = _run_launcher("--use-rocm", fail_sync=True)
        self.assertEqual(len(calls), 1, calls)
        self.assertTrue(calls[0].startswith("sync"), calls)

    def test_default_syncs_once_then_gui_runs_without_sync(self) -> None:
        calls = _run_launcher()
        self.assertEqual(len(calls), 2, calls)
        sync, gui = calls
        self.assertTrue(sync.startswith("sync"), sync)
        self.assertNotIn("--group", sync)
        self.assertIn("kohya_gui.py", gui)
        self.assertTrue(gui.endswith("UV_NO_SYNC=1"), gui)

    def test_rocm_sync_uses_rocm_group_and_children_do_not_resync(self) -> None:
        sync, gui = _run_launcher("--use-rocm")
        self.assertIn("--no-default-groups --group rocm", sync)
        self.assertTrue(gui.endswith("UV_NO_SYNC=1"), gui)

    def test_ipex_sync_uses_xpu_group_and_children_do_not_resync(self) -> None:
        sync, gui = _run_launcher("--use-ipex")
        self.assertIn("--no-default-groups --group xpu", sync)
        self.assertTrue(gui.endswith("UV_NO_SYNC=1"), gui)

    def test_script_flags_are_not_passed_to_the_gui(self) -> None:
        _, gui = _run_launcher("--use-rocm", "--quiet", "--listen")
        self.assertIn("kohya_gui.py --listen", gui)
        self.assertNotIn("--use-rocm", gui)


if __name__ == "__main__":
    unittest.main()
