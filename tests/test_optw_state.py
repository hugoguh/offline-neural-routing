"""The state graph must equal the official mask, time and feature code exactly."""

from collections import Counter

import onnxruntime as ort
import pytest
import torch

from routing import official
from routing import reference
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance
from routing.problems.optw import rules

pytestmark = pytest.mark.skipif(not official.AVAILABLE, reason="official optw_rl code not found (set OPTW_RL)")

CASES = [("pr01", None), ("pr01", reference.BEAM), ("t101", None), ("t101", reference.BEAM)]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    path = rules.export(tmp_path_factory.mktemp("state") / "state.onnx")
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def recorded():
    """Every call the official greedy and beam runs make to the mask and feature code, per case."""
    from src.features_utils import DynamicFeatures
    from src.solution_construction import Lookahead, ModelUtils

    cache = {}

    def record(region, beam):
        if (region, beam) in cache:
            return cache[region, beam]
        calls = []
        originals = [
            (ModelUtils, "one_step_update"),
            (ModelUtils, "feasibility_control"),
            (Lookahead, "adjacency_matrix"),
            (DynamicFeatures, "make_dynamic_feat"),
        ]
        with pytest.MonkeyPatch.context() as patch:
            for owner, name in originals:

                def spy(self, *args, _name=name, _original=getattr(owner, name), **kwargs):
                    before = [a.clone() if torch.is_tensor(a) else a for a in args]
                    out = _original(self, *args, **kwargs)
                    calls.append((_name, before, kwargs, out))
                    return out

                patch.setattr(owner, name, spy)
            reference.solve(pointer_network.load_network(region), *instance.load(region), beam=beam)
        cache[region, beam] = calls
        return calls

    return record


def run(session, nodes, dist, current, chosen, time, mask, advance, mark, scale=None):
    """`scale` is (Tmax, Smax); by default the table's own, which for a benchmark is the benchmark's."""
    scale = torch.tensor(rules.scale(nodes) if scale is None else scale, dtype=torch.float32)
    values = (nodes, dist, current, chosen, time, mask, torch.tensor(advance), torch.tensor(mark), scale)
    feeds = {name: v.contiguous().numpy() for name, v in zip(rules.INPUTS, values)}
    return dict(zip(rules.OUTPUTS, map(torch.from_numpy, session.run(rules.OUTPUTS, feeds))))


def compare(session, nodes, dist, calls):
    """Return, per official function, (calls compared, calls that differ)."""
    seen, wrong = Counter(), Counter()
    for name, args, kwargs, out in calls:
        if name == "one_step_update":
            _, _, current, chosen, time, rows, _ = args
            got = run(session, nodes, dist, current, chosen, time, torch.ones(len(current), len(nodes), dtype=torch.uint8),
                      True, False)
            pairs = [(got["current_out"][rows], out[0][rows]), (got["time_out"][rows], out[1][rows])]
        elif name == "feasibility_control":
            _, mask, _, current, time, rows = args
            got = run(session, nodes, dist, current, current, time, mask[rows], False, not kwargs.get("first_step"))
            pairs = [(got["mask_out"], out[1][rows])]
        elif name == "adjacency_matrix":
            _, mask, _, current, time = args
            got = run(session, nodes, dist, current, current, time, mask, False, False)
            pairs = [(got["mask_out"], mask), (got["adj_mask"], out)]
        else:
            _, time, current, _, rows = args
            got = run(session, nodes, dist, current, current, time, torch.ones(len(rows), len(nodes), dtype=torch.uint8),
                      False, False)
            pairs = [(got["dynamic"], out)]
        seen[name] += 1
        wrong[name] += not all(a.shape == b.shape and torch.equal(a, b) for a, b in pairs)
    return seen, wrong


@pytest.mark.parametrize(("region", "beam"), CASES, ids=[f"{r}-{'greedy' if b is None else 'beam'}" for r, b in CASES])
def test_equals_the_official_functions_on_every_call(session, recorded, region, beam):
    nodes, dist = map(torch.from_numpy, instance.load(region))

    seen, wrong = compare(session, nodes, dist, recorded(region, beam))

    print(f"{region} beam={beam}: calls {dict(seen)}")
    assert len(seen) == 4
    assert not +wrong, f"calls that differ: {dict(+wrong)}"


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_static_features_equal_the_official_scaling(session, region):
    from src.sampling_norm_utils import data_scaler, instance_dependent_norm_const

    nodes, dist = map(torch.from_numpy, instance.load(region))
    tmax, smax = instance_dependent_norm_const(nodes)
    one = torch.zeros(1, dtype=torch.int64)

    got = run(session, nodes, dist, one, one, nodes[0, 3].reshape(1, 1),
              torch.ones(1, len(nodes), dtype=torch.uint8), False, False)

    assert torch.equal(got["static"], data_scaler(nodes, {"Tmax": tmax, "Smax": smax}))


def rebuilt_masks(calls):
    """The same calls with every incoming feasibility mask replaced by 'not visited', forgetting earlier closures."""
    visited = {}
    for name, args, kwargs, out in calls:
        if name == "feasibility_control" and len(args[3]) == 1:
            _, mask, dist, current, time, rows = args
            visited[int(current)] = 0
            fresh = torch.ones_like(mask)
            fresh[:, list(visited)] = 0
            args = [args[0], fresh, dist, current, time, rows]
        yield name, args, kwargs, out


# Each breaks one rule in the inputs the graph is given; the official results stay as recorded.
def test_control_missing_return_limit_is_noticed(session, recorded):
    # t101, not pr01: in pr01 no visit can overrun the return limit.
    nodes, dist = map(torch.from_numpy, instance.load("t101"))
    late = nodes.clone()
    late[0, 6] = 1e9

    _, wrong = compare(session, late, dist, recorded("t101", None))

    assert wrong["feasibility_control"] and wrong["adjacency_matrix"]


def test_control_mask_rebuilt_from_visited_is_noticed(session, recorded):
    nodes, dist = map(torch.from_numpy, instance.load("pr01"))

    _, wrong = compare(session, nodes, dist, rebuilt_masks(recorded("pr01", None)))

    assert wrong["feasibility_control"]


def test_control_open_lookahead_is_noticed(session, recorded):
    calls = recorded("pr01", None)
    assert any(name == "adjacency_matrix" and not out.all() for name, _, _, out in calls)
    opened = [(n, a, k, torch.ones_like(out) if n == "adjacency_matrix" else out) for n, a, k, out in calls]
    nodes, dist = map(torch.from_numpy, instance.load("pr01"))

    _, wrong = compare(session, nodes, dist, opened)

    assert wrong["adjacency_matrix"]


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_waiting_at_the_destination_cannot_change_the_lookahead(recorded, region):
    """The official wait uses the intermediate node's opening time, not the destination's. Both give the same mask:
    a node stays open only if opening + duration + return fits the limit, so waiting there never decides it."""
    nodes, _ = map(torch.from_numpy, instance.load(region))
    for name, args, _, out in recorded(region, None):
        if name != "adjacency_matrix":
            continue
        _, mask, dist, current, time = args
        earliest = dist[current] + time
        leave = earliest + torch.clamp(nodes[:, 3] - earliest, min=0) + nodes[:, 2]
        arrive = dist + leave.unsqueeze(2)
        start = arrive + torch.clamp(nodes[:, 3] - arrive, min=0)  # destination's opening time instead
        fixed = mask.unsqueeze(1) * (start <= nodes[:, 4]) * (start + nodes[:, 2] + dist[:, -1] <= nodes[0, 6])
        fixed[:, range(len(nodes)), range(len(nodes))] = 1
        assert torch.equal(fixed, out)


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_the_scale_is_the_official_one(region):
    from src.sampling_norm_utils import instance_dependent_norm_const

    nodes = torch.from_numpy(instance.load(region)[0])

    assert rules.scale(nodes) == [float(c) for c in instance_dependent_norm_const(nodes)]


@pytest.mark.parametrize("region", list(official.REGIONS))
def test_an_edited_day_is_scaled_with_the_scale_given_not_its_own(session, region):
    """A shorter day and lower top scores would change the table's own scale; the graph must use the one passed."""
    from src.sampling_norm_utils import data_scaler

    nodes, dist = map(torch.from_numpy, instance.load(region))
    benchmark = rules.scale(nodes)
    edited = nodes.clone()
    edited[:, 6] = edited[:, 6] * 0.6  # the end of the day, earlier
    edited[1:-1, 5] = torch.clamp(edited[1:-1, 5], max=3)  # the top score, lower
    assert rules.scale(edited) != benchmark  # the table's own scale would differ
    one = torch.zeros(1, dtype=torch.int64)
    ones = torch.ones(1, len(nodes), dtype=torch.uint8)

    got = run(session, edited, dist, one, one, edited[0, 3].reshape(1, 1), ones, False, False, scale=benchmark)

    assert torch.equal(got["static"], data_scaler(edited, {"Tmax": benchmark[0], "Smax": benchmark[1]}))
