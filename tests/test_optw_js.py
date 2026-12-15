"""The JavaScript decoder and the state graph under ONNX Runtime Web, against PyTorch."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.export import write_problem
from routing import official
from routing import reference
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance
from routing.problems.optw import rules
from test_optw_state import CASES, recorded  # noqa: F401  (fixture: the official functions' calls)

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not official.AVAILABLE or shutil.which("node") is None, reason="needs the official optw_rl code and node"
)


def call_record(name, args, kwargs, out, nodes, dist):
    """One official call as (state graph inputs, expected outputs, rows that count)."""
    count, rows = len(nodes), None
    if name == "one_step_update":
        _, _, current, chosen, time, rows, _ = args
        ones = torch.ones(len(current), count, dtype=torch.uint8)
        feeds, expected = (current, chosen, time, ones, True, False), {"current_out": out[0], "time_out": out[1]}
        expected = {key: value[rows] for key, value in expected.items()}
    elif name == "feasibility_control":
        _, mask, _, current, time, index = args
        feeds = (current, current, time, mask[index], False, not kwargs.get("first_step"))
        expected = {"mask_out": out[1][index]}
    elif name == "adjacency_matrix":
        _, mask, _, current, time = args
        feeds, expected = (current, current, time, mask, False, False), {"mask_out": mask, "adj_mask": out}
    else:
        _, time, current, _, index = args
        ones = torch.ones(len(index), count, dtype=torch.uint8)
        feeds, expected = (current, current, time, ones, False, False), {"dynamic": out}
    *tensors, advance, mark = feeds
    values = (nodes, dist, *tensors, torch.tensor(advance), torch.tensor(mark),
              torch.tensor(rules.scale(nodes), dtype=torch.float32))
    return dict(zip(rules.INPUTS, values)), expected, None if rows is None else rows.tolist()


def write_calls(folder, region, calls):
    nodes, dist = map(torch.from_numpy, instance.load(region))
    blob, manifest = bytearray(), []

    def store(tensor):
        array = tensor.contiguous().numpy()
        entry = {"type": "bool" if array.dtype == bool else array.dtype.name, "shape": list(array.shape),
                 "offset": len(blob), "length": array.nbytes}
        blob.extend(array.tobytes())
        return entry

    for call in calls:
        feeds, expected, rows = call_record(*call, nodes, dist)
        manifest.append({"feeds": {k: store(v) for k, v in feeds.items()},
                         "expected": {k: store(v) for k, v in expected.items()}, "rows": rows})
    (folder / f"{region}_calls.json").write_text(json.dumps(manifest))
    (folder / f"{region}_calls.bin").write_bytes(blob)


def trace(region, beam):
    """The official PyTorch run: at every step the candidates it kept and the score of every candidate."""
    from src.solution_construction import BeamSearch, RunEpisode

    net, data = pointer_network.load_network(region), instance.load(region)
    count, steps = len(data[0]), []
    with pytest.MonkeyPatch.context() as patch:
        if beam is None:
            original = RunEpisode.select_actions

            def spy(self, policy, infer_type):
                out = original(self, policy, infer_type)
                steps.append({"chosen": [{"beam": 0, "action": int(out[0]), "sum": 0}],
                              "scores": [None] * count, "nodes": count})
                return out

            patch.setattr(RunEpisode, "select_actions", spy)
        else:
            original = BeamSearch.select_actions

            def spy(self, policy, sum_log_probs, mask, infer_type):
                out = original(self, policy, sum_log_probs, mask, infer_type)
                total = sum_log_probs.unsqueeze(1) + policy.log()
                scores = [float(s) if m and np.isfinite(float(s)) else None
                          for s, m in zip(total.flatten(), mask.flatten())]
                chosen = [{"beam": int(b), "action": int(a), "sum": scores[int(b) * count + int(a)]}
                          for a, b in zip(out[0].flatten(), out[2].flatten())]
                steps.append({"chosen": chosen, "scores": scores, "nodes": count})
                return out

            patch.setattr(BeamSearch, "select_actions", spy)
        score, sequences = reference.solve(net, *data, beam=beam)

    if beam is None:
        finished = [sequences[0].tolist()]
    else:  # rows are padded with zeros after the end node
        finished = [row[: row.index(count - 1) + 1] for row in sequences.tolist()]
    route = finished[[float(data[0][s, 5].sum()) for s in finished].index(score)][:]
    route[-1] = 0
    return {"score": score, "route": route, "sequences": finished, "steps": steps}


WIDTHS = [16, 32, 64]  # the demo page's widths besides greedy and 128


@pytest.fixture(scope="module")
def report(tmp_path_factory, recorded):  # noqa: F811
    folder = tmp_path_factory.mktemp("js")
    rules.export(folder / "state.onnx")
    for region in official.REGIONS:
        path = pointer_network.export(region, folder / f"{region}.onnx")
        write_problem(region, path, folder / f"{region}_problem.json")
        write_calls(folder, region, [c for r, beam in CASES if r == region for c in recorded(r, beam)])
        for beam, name in [(None, "greedy"), (reference.BEAM, "beam")]:
            (folder / f"{region}-{name}_trace.json").write_text(json.dumps(trace(region, beam)))
        for width in WIDTHS:
            (folder / f"{region}-beam{width}_trace.json").write_text(json.dumps(trace(region, width)))
    run = subprocess.run(["node", ROOT / "tests" / "js" / "node_check.js", folder], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    if log := os.environ.get("OPTW_JS_REPORT"):
        Path(log).write_text(json.dumps(out, indent=1) + "\n")
    return out


KEYS = ["pr01-greedy", "pr01-beam", "t101-greedy", "t101-beam"]
SCORES = {"pr01-greedy": 306, "pr01-beam": 308, "t101-greedy": 397, "t101-beam": 399}


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_state_graph_in_the_web_runtime_is_exact(report, region):
    result = report["state"][region]
    assert result["compared"] == {"pr01": 282, "t101": 312}[region] and result["count"] == 0, result


@pytest.mark.parametrize("key", KEYS)
def test_each_step_keeps_the_candidates_pytorch_kept(report, key):
    assert report["steps"][key]["ok"], report["steps"][key]


@pytest.mark.parametrize("key", KEYS)
def test_free_run_reaches_the_same_score_route_and_sequences(report, key):
    result = report["free"][key]
    assert result["score"] == SCORES[key] and result["sameRoute"] and result["sameSequences"], result
    assert result["clockForward"], "the progress clock went backwards"
    region, kind = key.split("-")
    log = (ROOT / "tests" / "official_runs" / f"{region}_{'gr' if kind == 'greedy' else 'bs'}.log").read_text()
    official_route = json.loads(log.split("route: ")[1].split("\n")[0])
    assert result["route"] == official_route  # printed by the unmodified official script


@pytest.mark.parametrize("control", ["open-lookahead", "no-return-limit", "rebuilt-mask"])
def test_control_is_noticed(report, control):
    results = {key: report["controls"][f"{key} {control}"] for key in KEYS}
    # A crash is not a detection: the comparison must run and find different candidates or sequences.
    missed = [key for key, r in results.items() if r["ok"] or not (r.get("swapCount") or "beyond" in r.get("error", ""))]
    assert not missed, {key: results[key] for key in missed}


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("region", list(official.REGIONS))
def test_other_widths_match_pytorch(report, region, width):
    result = report["widths"][f"{region}-beam{width}"]
    assert result["sameScore"] and result["sameRoute"] and result["sameSequences"], result
