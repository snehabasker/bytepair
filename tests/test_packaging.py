from __future__ import annotations

import re
from pathlib import Path

import pytest

import bytepair

ROOT = Path(__file__).resolve().parents[1]


def _version(path: Path) -> str:
    m = re.search(r'^version = "([^"]+)"', path.read_text(encoding="utf-8"), re.M)
    assert m, path
    return m.group(1)


@pytest.mark.skipif(not (ROOT / "rust" / "Cargo.toml").exists(), reason="no source tree")
def test_versions_agree():
    py = _version(ROOT / "pyproject.toml")
    assert _version(ROOT / "rust" / "Cargo.toml") == py
    assert bytepair.__version__ == py
    assert f"## [{py}]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_public_api_is_typed():
    pkg = Path(bytepair.__file__).parent
    assert (pkg / "py.typed").exists()
    assert (pkg / "_core.pyi").exists()
