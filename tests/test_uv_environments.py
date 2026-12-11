"""Guard the uv platform matrix in pyproject.toml.

Linux aarch64 (DGX Spark / GB10) must stay a locked environment, and the
x86_64-only GPU stacks (rocm, xpu) must be marker-gated so the aarch64
resolution does not try to find ROCm or XPU wheels that do not exist.
"""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

_pyproject = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
)


class TestUvEnvironments(unittest.TestCase):
    def test_linux_aarch64_environment_is_locked(self) -> None:
        self.assertIn(
            "sys_platform == 'linux' and platform_machine == 'aarch64'",
            _pyproject["tool"]["uv"]["environments"],
        )

    def test_rocm_and_xpu_groups_are_x86_64_only(self) -> None:
        for group in ("rocm", "xpu"):
            for dep in _pyproject["dependency-groups"][group]:
                self.assertIn(
                    "platform_machine == 'x86_64'",
                    dep,
                    f"{group} dependency {dep!r} must be gated to x86_64",
                )

    def test_xformers_is_not_installed_on_aarch64(self) -> None:
        for dep in _pyproject["dependency-groups"]["cuda"]:
            if dep.startswith("xformers"):
                self.assertIn("platform_machine != 'aarch64'", dep)


if __name__ == "__main__":
    unittest.main()
