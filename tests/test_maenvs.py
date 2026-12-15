"""A second opinion from MAEnvs4VRP, written separately from the model's code: its copy of pr01 is the same problem,
and its environment accepts the model's routes with the same scores.

Optional: skipped unless MAEnvs4VRP is installed (uv sync --group maenvs). The first run downloads the Cordeau
instances from Hugging Face.
"""

import numpy as np
import pytest
import torch

from routing import official
from routing import reference
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance

pytest.importorskip("maenvs4vrp", reason="optional: uv sync --group maenvs")

from maenvs4vrp.environments.toptw.benchmark_instances_generator import BenchmarkInstanceGenerator  # noqa: E402
from maenvs4vrp.environments.toptw.env import Environment  # noqa: E402
from maenvs4vrp.environments.toptw.env_agent_reward import DenseReward  # noqa: E402
from maenvs4vrp.environments.toptw.env_agent_selector import AgentSelector  # noqa: E402
from maenvs4vrp.environments.toptw.observations import Observations  # noqa: E402

pytestmark = pytest.mark.skipif(not official.AVAILABLE, reason="official optw_rl code not found (set OPTW_RL)")


@pytest.fixture(scope="module")
def generator():
    return BenchmarkInstanceGenerator(instance_name="Cordeau", list_of_instances=["pr01"])


def replay(generator, route) -> float:
    """Drive one vehicle along the route (start excluded, ending back at it); return the score. Raises if illegal."""
    env = Environment(generator, Observations(), AgentSelector(), DenseReward(), seed=0)
    td = env.reset_agent_select_observe(num_agents=1, instance_name="pr01", sample_type="saved")
    for node in route[1:]:
        td["next_action"] = torch.tensor([[node]])
        td = env.step_observe(td)
        if not td["done"].all():
            td = env.sample_agent(td)
    assert td["done"].all(), "the route did not finish"
    env.check_solution_validity()
    return float(env.td_state["agents"]["cum_profit"].sum())


def best_route(beam):
    """The model's route on the official copy of pr01, ending back at the start (node 0)."""
    nodes, distances = instance.load("pr01")
    score, sequences = reference.solve(pointer_network.load_network("pr01"), nodes, distances, beam=beam)
    end = len(nodes) - 1
    rows = [row[: row.index(end) + 1] for row in sequences.tolist()]
    best = max(rows, key=lambda row: float(nodes[row, 5].sum()))
    return score, best[:-1] + [0]


def test_both_sources_describe_the_same_problem(generator):
    theirs = generator.get_instance("pr01")["data"]
    nodes, distances = instance.load("pr01")
    nodes, distances = nodes[:-1], distances[:-1, :-1]  # ours ends with a copy of the start

    columns = [theirs["coords"][0, :, 0], theirs["coords"][0, :, 1], theirs["service_time"][0], theirs["tw_low"][0],
               theirs["tw_high"][0], theirs["profits"][0]]
    np.testing.assert_array_equal(torch.stack(columns, dim=1).numpy(), nodes[:, :6])
    xy = theirs["coords"][0]
    cut = torch.floor(100.0 * torch.norm(xy[:, None] - xy[None], dim=-1)) / 100.0  # as its environment does
    np.testing.assert_array_equal(cut.numpy(), distances)


@pytest.mark.parametrize(("beam", "expected"), [(None, 306), (reference.BEAM, 308)], ids=["greedy", "beam"])
def test_the_environment_accepts_the_route_with_the_same_score(generator, beam, expected):
    score, route = best_route(beam)
    assert score == expected
    assert replay(generator, route) == expected


def test_the_environment_refuses_broken_routes(generator):
    _, route = best_route(None)
    for broken in [route[:3] + route[2:], [0] + route[-2:0:-1] + [0]]:  # a stop twice; the order reversed
        with pytest.raises(AssertionError):
            replay(generator, broken)
