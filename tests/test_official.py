"""On CI, the tests that need the authors' code must run, on the commit this project was checked against."""

import os
import subprocess

import pytest

from routing import official


@pytest.mark.skipif(not os.environ.get("CI"), reason="on your own computer the official code is optional")
def test_ci_has_the_official_code():
    assert official.AVAILABLE, f"not found in {official.ROOT}"


@pytest.mark.skipif(not (official.ROOT / ".git").exists(), reason="needs a git clone of optw_rl")
def test_the_official_code_is_the_pinned_commit():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=official.ROOT, check=True, capture_output=True, text=True)
    assert head.stdout.strip() == official.COMMIT
