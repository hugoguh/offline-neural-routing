"""Edited days solved by the page's own code (the edit, the state graph, the network and the beam search under ONNX
Runtime Web) give legal routes and the same score as the authors' search on the same edited table."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from routing import official, reference
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance, rules
from scripts.export import write_problem

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not official.AVAILABLE or shutil.which("node") is None, reason="needs the official optw_rl code and node"
)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("edited")
    rules.export(folder / "state.onnx")
    for region in official.REGIONS:
        write_problem(region, pointer_network.export(region, folder / f"{region}.onnx"), folder / f"{region}_problem.json")
    return folder


def route_score(nodes, dist, route):
    """The score of a route [0, ..., last], by the problem's rules written out here; fails if one is broken."""
    last, here, time, seen = len(nodes) - 1, 0, float(nodes[0, 3]), set()
    assert route[0] == 0 and route[-1] == last, route
    for j in route[1:-1]:
        begin = max(time + dist[here, j], nodes[j, 3])
        end = begin + nodes[j, 2]
        assert begin <= nodes[j, 4] and end + dist[j, last] <= nodes[0, 6], f"place {j} cannot be visited then: {route}"
        assert j not in seen and 0 < j < last, route
        seen.add(j)
        here, time = j, end
    return float(sum(nodes[j, 5] for j in seen))


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_edited_days_give_legal_routes_and_the_authors_score(folder, region):
    run = subprocess.run(["node", ROOT / "tests" / "js" / "solve_edited.js", folder, region], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    days = json.loads(run.stdout.strip().splitlines()[-1])

    benchmark, dist = instance.load(region)
    path = folder / f"{region}.onnx"
    network = reference.Adapter(reference.ort_backend(path), *reference.initial_state(path))
    assert len(days) == 5
    for day in days:
        nodes = np.array(day["nodes"], dtype=np.float32).reshape(benchmark.shape)
        edit = day["edit"]
        # the edit changed what it says it changed, and nothing else
        same = np.ones(nodes.shape, dtype=bool)
        for i, score in edit["scores"].items():
            assert nodes[int(i), 5] == score
            same[int(i), 5] = False
        if edit["start"] is not None:
            assert nodes[0, 3] == nodes[-1, 3] == edit["start"]
            same[[0, -1], 3] = False
        if edit["end"] is not None:
            assert nodes[0, 4] == nodes[-1, 4] == edit["end"] and (nodes[:, 6] == edit["end"]).all()
            same[[0, -1], 4] = False
            same[:, 6] = False
        assert (nodes[same] == benchmark[same]).all()

        # the page's route is legal, and its total is the score it reports
        route = day["route"][:-1] + [len(nodes) - 1]  # the page ends the route at the start, 0; the table ends at its copy
        assert route_score(nodes, dist, route) == pytest.approx(day["score"], abs=1e-3)
        # and the authors' search on the same table finds the same score
        python_score, _ = reference.solve(network, nodes, dist, 16, scale=rules.scale(benchmark))
        assert day["score"] == pytest.approx(python_score, abs=1e-3), (edit, day["route"])
