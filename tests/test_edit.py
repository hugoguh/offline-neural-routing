"""Editing the day: the ranges offered are those of the authors' training sampler, and random days pass the check."""

import json
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from routing import official
from routing.problems.optw import instance

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not official.AVAILABLE, reason="needs node and the official optw_rl code"
)
KINDS = {"pr01": ("Cordeau", "uni_samp", "uniform"), "t101": ("Gavalas", "corr_samp", "duration")}


def node(script: str, region: str, **extra):
    nodes, dist = instance.load(region)
    problem = {"nodes": nodes.flatten().tolist(), "dist": dist.flatten().tolist()}
    code = ('const edit = require("./js/problems/optw-edit.js"); const [input] = [JSON.parse(require("fs").readFileSync(0))];'
            'const base = {nodes: Float32Array.from(input.problem.nodes), dist: Float32Array.from(input.problem.dist)};'
            + script)
    out = subprocess.run(["node", "-e", code], cwd=ROOT, check=True, capture_output=True, text=True,
                         input=json.dumps({"problem": problem, **extra})).stdout
    return json.loads(out)


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_the_offered_hours_are_the_ones_the_authors_sampler_draws(region):
    from src.sampling_norm_utils import sample_new_instance

    kind, sample, _ = KINDS[region]
    nodes, dist = instance.load(region)
    torch.manual_seed(0)
    args = Namespace(device=torch.device("cpu"), instance_type=kind, sample_type=sample)
    days = [sample_new_instance(torch.from_numpy(nodes), torch.from_numpy(dist), args)[0] for _ in range(2000)]
    starts = [float(d[0, 3]) for d in days]
    ends = [float(d[0, 4]) for d in days]

    lim = node("const l = edit.limits(base); console.log(JSON.stringify({l, minEnd: input.starts.map(l.endMin)}));",
               region, starts=starts)
    limits, min_end = lim["l"], lim["minEnd"]

    assert min(starts) >= limits["startMin"] and max(starts) <= limits["startMax"]
    assert max(ends) <= limits["endMax"]
    assert all(end >= low for end, low in zip(ends, min_end))
    # ... and the range is not much wider than what the sampler gives (2000 draws come close to its ends)
    width = limits["startMax"] - limits["startMin"]
    assert min(starts) - limits["startMin"] < 0.02 * width and limits["startMax"] - max(starts) < 0.02 * width
    assert limits["endMax"] - max(ends) < 0.02 * width


LIMITS = {"pr01": (-166, 624, 1165), "t101": (271, 898, 1448)}  # start from, start to, end up to: the sampler's, found by hand


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_the_offered_limits_and_scores(region):
    out = node("const l = edit.limits(base); console.log(JSON.stringify([l.startMin, l.startMax, l.endMax, l.top]));", region)
    nodes = instance.load(region)[0]

    assert out[:3] == list(LIMITS[region])
    assert out[3] == nodes[1:-1, 5].max()  # scores go up to the benchmark's highest, not the sampler's 1.1 times that


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_random_days_are_found_pass_the_check_and_the_check_rejects_some(region):
    script = """
      let seed = 7; const rand = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
      const days = Array.from({length: 300}, () => edit.random(base, rand, input.scores));
      const raw = Array.from({length: 300}, () => edit.random(base, rand, input.scores, 1)).filter(Boolean).length;
      console.log(JSON.stringify({found: days.filter(Boolean).length, raw, stops: days.map((d) => d.stops)}));
    """
    out = node(script, region, scores=KINDS[region][2])

    assert out["found"] == 300 and min(out["stops"]) >= 8
    assert 0 < out["raw"] < 300  # a first draw is sometimes rejected, but a day is almost always found
