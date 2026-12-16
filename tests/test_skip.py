"""Skipping closed places gives the page's solver the same answers as sending every place, under ONNX Runtime Web, on
the benchmark and on random days. The solver without skipping is compared with PyTorch in test_optw_js.py."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from routing import official
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import rules
from scripts.export import write_problem

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not official.AVAILABLE or shutil.which("node") is None, reason="needs the official optw_rl code and node"
)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("skip")
    rules.export(folder / "state.onnx")
    for region in official.REGIONS:
        write_problem(region, pointer_network.export(region, folder / f"{region}.onnx"), folder / f"{region}_problem.json")
    return folder


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_skipping_closed_places_gives_the_same_answers(folder, region):
    run = subprocess.run(["node", ROOT / "tests" / "js" / "skip_check.js", folder, region], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    cases = json.loads(run.stdout.strip().splitlines()[-1])
    assert len(cases) == 13
    for case in cases:
        full, skip, name = case["full"], case["skip"], (case["day"], case["width"])
        assert (skip["score"], skip["route"]) == (full["score"], full["route"]), name
        assert skip["sequences"] == full["sequences"], name
        # the switch did something: every place without it, fewer with it
        assert full["fewest"] == full["most"] == case["places"], name
        assert skip["fewest"] < case["places"], name
