"""The JavaScript search on its own, and loading the browser scripts (tests/js). No model or official code needed."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_search_unit_tests():
    files = sorted((ROOT / "tests" / "js").glob("*.test.js"))
    run = subprocess.run(["node", "--test", *files], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:]
