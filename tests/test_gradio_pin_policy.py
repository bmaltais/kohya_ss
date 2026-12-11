"""Regression for issue #3460: Gradio pins must stay exact and match uv.lock.

Open lower-only ranges (gradio>=X) force the resolver to try many candidates
against exact pins on shared deps (huggingface-hub, aiofiles, ...). Exact pins
for gradio and gradio-client keep resolution deterministic and aligned with
uv.lock.
"""

from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

from packaging.version import Version

_repo_root = Path(__file__).resolve().parents[1]

# Align with uv.lock resolved versions (gradio 6.17.3 / client 2.5.0)
_GRADIO_EXPECTED = Version("6.17.3")
_GRADIO_CLIENT_EXPECTED = Version("2.5.0")


def _pyproject_deps() -> list[str]:
    text = (_repo_root / "pyproject.toml").read_text(encoding="utf-8")
    return list(tomllib.loads(text)["project"]["dependencies"])


def _parse_pyproject_pin(package: str) -> Version:
    """Parse an exact pin (pkg==X.Y.Z) from pyproject.toml dependencies."""
    package_norm = package.lower().replace("_", "-")
    for dep in _pyproject_deps():
        dep_name = re.split(r"[<>=!\[]", dep, maxsplit=1)[0].strip()
        if dep_name.lower().replace("_", "-") != package_norm:
            continue
        match = re.search(r"==\s*([0-9][^\s;]+)", dep)
        if not match:
            raise AssertionError(
                f"{package} is declared in pyproject.toml but is not an exact == pin: {dep!r}"
            )
        return Version(match.group(1))
    raise AssertionError(f"{package} not found in pyproject.toml dependencies")


def _uv_lock_package_version(package: str) -> Version:
    """Read version for a top-level package block in uv.lock."""
    text = (_repo_root / "uv.lock").read_text(encoding="utf-8")
    # uv.lock uses TOML tables: name = "pkg" then version = "X.Y.Z"
    pattern = re.compile(
        rf'(?m)^name = "{re.escape(package)}"\nversion = "([^"]+)"',
    )
    match = pattern.search(text)
    if not match:
        raise AssertionError(f"{package} not found as a package entry in uv.lock")
    return Version(match.group(1))


class TestGradioPinPolicy(unittest.TestCase):
    def test_pyproject_pins_gradio_exactly(self) -> None:
        self.assertEqual(_parse_pyproject_pin("gradio"), _GRADIO_EXPECTED)

    def test_pyproject_pins_gradio_client_exactly(self) -> None:
        self.assertEqual(_parse_pyproject_pin("gradio-client"), _GRADIO_CLIENT_EXPECTED)

    def test_uv_lock_gradio_matches_declared_pin(self) -> None:
        self.assertEqual(
            _uv_lock_package_version("gradio"), _parse_pyproject_pin("gradio")
        )

    def test_uv_lock_gradio_client_matches_declared_pin(self) -> None:
        self.assertEqual(
            _uv_lock_package_version("gradio-client"),
            _parse_pyproject_pin("gradio-client"),
        )


if __name__ == "__main__":
    unittest.main()
