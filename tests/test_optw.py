"""The exported OPTW step must reproduce the official PyTorch model."""

import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from routing import official
from routing import reference
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance
from routing.problems.optw import rules

pytestmark = pytest.mark.skipif(not official.AVAILABLE, reason="official optw_rl code not found (set OPTW_RL)")

# The probability limit follows float32 rounding: MARGIN times how far PyTorch float32 is from PyTorch float64 on the
# same run, kept between a floor and a ceiling.
PROB_FLOOR, PROB_CEILING, MARGIN = 1e-5, 1e-4, 3
STATE_ATOL = 1e-4
EXPECTED = {("pr01", None): 306, ("pr01", reference.BEAM): 308, ("t101", None): 397, ("t101", reference.BEAM): 399}
CASES = list(EXPECTED)
IDS = [f"{region}-{'greedy' if beam is None else 'beam'}" for region, beam in CASES]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("optw")
    return {region: pointer_network.export(region, out / f"{region}.onnx") for region in official.REGIONS}


def test_the_exports_declare_the_pinned_opset(exported, tmp_path):
    for path in [*exported.values(), rules.export(tmp_path / "state.onnx")]:
        versions = {entry.domain: entry.version for entry in onnx.load(str(path)).opset_import}
        assert versions[""] == 20, path.name


def shadow(reference, candidate, diffs, change=lambda inputs: inputs):
    """Return the reference outputs; record how far the candidate is on the same inputs."""

    def run(*inputs):
        expected, got = reference(*inputs), candidate(*change(inputs))
        first = inputs[-1]
        for name, a, b in zip(pointer_network.OUTPUTS, expected, got):
            if not (first and name != "enc"):  # only the encoder output means anything on the extra first pass
                diffs.setdefault(name, []).append((a - b).abs().max().item())
        return expected

    return run


def float32_noise(net_factory, data, beam, path) -> float:
    """Largest gap between float32 and float64 PyTorch probabilities, on the inputs of a float32 run."""
    single, double = reference.torch_backend(net_factory()), reference.torch_backend(net_factory().double())
    gaps = []

    def run(*inputs):
        out = single(*inputs)
        if not inputs[-1]:
            wide = [x.double() if torch.is_tensor(x) and x.is_floating_point() else x for x in inputs]
            gaps.append((out[0] - double(*wide)[0]).abs().max().item())
        return out

    reference.solve(reference.Adapter(run, *reference.initial_state(path)), *data, beam=beam)
    return max(gaps)


def probability_limit(noise: float) -> float:
    return min(max(PROB_FLOOR, MARGIN * noise), PROB_CEILING)


def beam_states(call):
    """The (lookahead mask, decoder mask) of each beam at one call, in an order that ignores beam position."""
    adj_mask, mask = call
    return sorted(torch.cat((a.flatten(), m)).numpy().tobytes() for a, m in zip(adj_mask, mask))


def recording(backend, masks):
    def run(*inputs):
        masks.append((inputs[3].clone(), inputs[7].clone()))  # lookahead mask, decoder mask
        return backend(*inputs)

    return run


@pytest.mark.parametrize(("region", "beam"), CASES, ids=IDS)
def test_every_step_matches_on_the_same_inputs(exported, region, beam):
    net = pointer_network.load_network(region)
    diffs = {}
    step = shadow(reference.torch_backend(net), reference.ort_backend(exported[region]), diffs)
    network = reference.Adapter(step, *reference.initial_state(exported[region]))

    data = instance.load(region)
    reference.solve(network, *data, beam=beam)
    noise = float32_noise(lambda: pointer_network.load_network(region), data, beam, exported[region])
    limit = probability_limit(noise)

    worst = {name: max(values) for name, values in diffs.items()}
    print(f"{region} beam={beam}: {len(diffs['enc'])} calls, worst differences {worst}, float32 noise {noise:.2e}, limit {limit:.2e}")
    assert set(worst) == set(pointer_network.OUTPUTS)
    assert worst["policy"] <= limit
    assert max(worst["h_out"], worst["c_out"], worst["enc"]) <= STATE_ATOL


@pytest.mark.parametrize(("region", "beam"), CASES, ids=IDS)
def test_free_running_onnx_gives_the_official_solution(exported, region, beam):
    net, data = pointer_network.load_network(region), instance.load(region)
    official_score, official_sequences = reference.solve(net, *data, beam=beam)  # no adapter at all

    runs = {}
    for name, backend in [("torch", reference.torch_backend(net)), ("onnx", reference.ort_backend(exported[region]))]:
        masks = []
        network = reference.Adapter(recording(backend, masks), *reference.initial_state(exported[region]))
        runs[name] = (*reference.solve(network, *data, beam=beam), masks)

    assert official_score == EXPECTED[region, beam]
    for name, (score, sequences, _) in runs.items():
        assert score == official_score, name
        assert torch.equal(sequences, official_sequences), name
    assert len(runs["onnx"][2]) == len(runs["torch"][2])
    for onnx_masks, torch_masks in zip(runs["onnx"][2], runs["torch"][2]):
        assert beam_states(onnx_masks) == beam_states(torch_masks)


def test_comparison_notices_a_missing_lookahead_mask(exported):
    net = pointer_network.load_network("pr01")
    diffs = {}

    def open_mask(inputs):
        return (*inputs[:3], torch.ones_like(inputs[3]), *inputs[4:])

    step = shadow(reference.torch_backend(net), reference.ort_backend(exported["pr01"]), diffs, change=open_mask)
    reference.solve(reference.Adapter(step, *reference.initial_state(exported["pr01"])), *instance.load("pr01"))

    assert max(diffs["policy"]) > PROB_CEILING  # fails under any limit the parity test can use


@pytest.mark.parametrize(("name", "value"), [("mask", 1), ("prev_enc", 0), ("dec_input", 0)])
def test_comparison_notices_a_wrong_input(exported, name, value):
    net = pointer_network.load_network("pr01")
    diffs, position = {}, pointer_network.INPUTS.index(name)

    def replace(inputs):
        return (*inputs[:position], torch.full_like(inputs[position], value), *inputs[position + 1 :])

    step = shadow(reference.torch_backend(net), reference.ort_backend(exported["pr01"]), diffs, change=replace)
    reference.solve(reference.Adapter(step, *reference.initial_state(exported["pr01"])), *instance.load("pr01"))

    assert max(diffs["policy"]) > PROB_CEILING


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_built_file_matches_a_fresh_export(exported, region):
    built = Path(__file__).resolve().parent.parent / "build" / f"optw_{region}.onnx"
    if not built.exists():
        pytest.skip("not built: run `uv run -m scripts.export`")
    torch.manual_seed(0)
    inputs = [*pointer_network.example_inputs(batch=4, nodes=20)[:-1], False]
    for a, b in zip(reference.ort_backend(built)(*inputs), reference.ort_backend(exported[region])(*inputs)):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


OFFICIAL_PYTHON = official.ROOT / ".venv" / "bin" / "python"
DUMP = """
import sys, numpy as np, src.utils as u, src.config as cf
nodes, dist = u.get_instance_data(sys.argv[1], cf.BENCHMARK_INSTANCES_PATH, "cpu")
np.savez(sys.argv[2], nodes=nodes.numpy(), dist=dist.numpy())
"""


@pytest.mark.skipif(not OFFICIAL_PYTHON.exists(), reason="needs the official environment (pandas) in optw_rl/.venv")
@pytest.mark.parametrize("name", ["pr01", *(f"pr{i:02d}" for i in range(2, 11)), "pr20", "t101"])
def test_loader_matches_the_official_one(tmp_path, name):
    if not (official.ROOT / "data" / "benchmark" / f"{name}.txt").exists():
        pytest.skip(f"{name} is not in the official benchmark folder")
    out = tmp_path / "official.npz"
    subprocess.run([OFFICIAL_PYTHON, "-c", DUMP, name, out], cwd=official.ROOT, check=True)

    nodes, distances = instance.load(name)

    expected = np.load(out)
    np.testing.assert_array_equal(nodes, expected["nodes"])
    np.testing.assert_array_equal(distances, expected["dist"])


def test_comparison_notices_a_zeroed_lstm_state(exported):
    net = pointer_network.load_network("pr01")
    diffs = {}

    def zero_state(inputs):
        return (*inputs[:5], torch.zeros_like(inputs[5]), torch.zeros_like(inputs[6]), *inputs[7:])

    step = shadow(reference.torch_backend(net), reference.ort_backend(exported["pr01"]), diffs, change=zero_state)
    reference.solve(reference.Adapter(step, *reference.initial_state(exported["pr01"])), *instance.load("pr01"))

    assert max(diffs["policy"]) > PROB_CEILING  # fails under any limit the parity test can use


def test_exported_files_carry_no_paths_from_this_computer(exported, tmp_path):
    files = [*exported.values(), rules.export(tmp_path / "state.onnx")]
    private = [str(Path.home()), str(Path(__file__).resolve().parent.parent), "metadata_props"]

    for path in files:
        content = path.read_bytes()
        assert not [text for text in private if text.encode() in content], path.name
        assert not onnx.load(str(path)).graph.node[0].metadata_props
