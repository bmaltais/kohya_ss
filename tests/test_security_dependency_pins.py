"""Regression for issue #3479: dependency pins must meet known CVE floors.

Pins live in pyproject.toml (the uv path) and must stay above security floors.

Residual risk (not cleared by pin floors):
- CVE-2026-0994 (protobuf JSON recursion) — no upstream patch at triage time
- CVE-2024-8020 (pytorch-lightning DoS) — mitigated by not installing Lightning
  (local stub only under sd-scripts/pytorch_lightning/)
"""

from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

from packaging.version import Version

_repo_root = Path(__file__).resolve().parents[1]

# CVE floors from triage of bmaltais/kohya_ss#3479
_ONNX_MIN = Version("1.22.0")  # CVE-2024-7776, CVE-2024-5187, 2026 advisories
_PROTOBUF_MIN = Version("4.25.8")  # CVE-2025-4565
_TRANSFORMERS_MIN = Version("4.53.0")  # transformers ReDoS / deserial CVEs
_SENTENCEPIECE_MIN = Version("0.2.1")  # CVE-2026-1260


def _pyproject_deps() -> list[str]:
    text = (_repo_root / "pyproject.toml").read_text(encoding="utf-8")
    return list(tomllib.loads(text)["project"]["dependencies"])


def _parse_pyproject_pin(package: str) -> Version:
    """Parse an exact pin (pkg==X.Y.Z) from pyproject.toml dependencies."""
    # Normalize underscores/hyphens for matching package names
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


def _declared_dependency_names() -> set[str]:
    """Normalized package names declared in pyproject.toml."""
    names: set[str] = set()
    for dep in _pyproject_deps():
        name = re.split(r"[<>=!\[]", dep, maxsplit=1)[0].strip()
        if name:
            names.add(name.lower().replace("_", "-"))
    return names


class TestSecurityDependencyPins(unittest.TestCase):
    def test_onnx_pin_meets_security_floor(self) -> None:
        proj = _parse_pyproject_pin("onnx")
        self.assertGreaterEqual(
            proj,
            _ONNX_MIN,
            f"pyproject.toml onnx=={proj} is below {_ONNX_MIN} (CVE-2024-7776)",
        )

    def test_protobuf_pin_meets_security_floor(self) -> None:
        proj = _parse_pyproject_pin("protobuf")
        self.assertGreaterEqual(
            proj,
            _PROTOBUF_MIN,
            f"pyproject.toml protobuf=={proj} is below {_PROTOBUF_MIN} (CVE-2025-4565)",
        )

    def test_transformers_pin_meets_security_floor(self) -> None:
        self.assertGreaterEqual(_parse_pyproject_pin("transformers"), _TRANSFORMERS_MIN)

    def test_sentencepiece_pin_meets_security_floor(self) -> None:
        self.assertGreaterEqual(
            _parse_pyproject_pin("sentencepiece"), _SENTENCEPIECE_MIN
        )

    def test_pytorch_lightning_not_declared_as_dependency(self) -> None:
        names = _declared_dependency_names()
        self.assertNotIn(
            "pytorch-lightning",
            names,
            "pytorch-lightning must not be reintroduced (CVE-2024-8019 / CVE-2024-8020)",
        )


if __name__ == "__main__":
    unittest.main()
