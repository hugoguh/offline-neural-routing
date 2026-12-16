"""The problem logic as an ONNX graph: time update, masks and features.

A tensor copy of the official `ModelUtils`, `Lookahead`, `DynamicFeatures` and `data_scaler`
(https://github.com/mustelideos/optw_rl, MIT). The float32 operations keep the official order.
"""

from pathlib import Path

import torch
from torch import nn
from torch.export import Dim

from routing.onnx_file import OPSET, strip_metadata

INPUTS = ["nodes", "dist", "current", "chosen", "time", "mask", "advance", "mark", "scale"]
OUTPUTS = ["current_out", "time_out", "mask_out", "adj_mask", "dynamic", "static"]

X, Y, DURATION, OPENING, CLOSING, SCORE, LATEST = range(7)


def scale(nodes) -> list[float]:
    """(Tmax, Smax) of an instance, as the official `instance_dependent_norm_const` computes them. The authors take them
    once from the benchmark and keep them for every day sampled from it, in training and in their own runs, so the page
    does the same for an edited day: it passes the benchmark's, not the edited table's."""
    nodes = torch.as_tensor(nodes)
    day = int(nodes[:, CLOSING].max().item())
    tmax = max(day, int(nodes[0, LATEST].item()) + int(4 / 24 * day))
    smax = int(torch.round(1.1 * nodes[1:-1, SCORE].max()).item())
    return [float(tmax), float(smax)]


class State(nn.Module):
    """Inputs: the node table (N, 7), distances (N, N) and, per beam, current node (B), chosen node (B),
    time (B, 1) and feasibility mask (B, N). `scale` is (Tmax, Smax), the constants that divide the times and the
    scores in the static features. The caller passes the benchmark's, as in training, also for an edited day
    (see `scale`).

    With `advance` the vehicle first moves from `current` to `chosen`. With `mark` the current node is then closed.
    The official two first passes are (advance=False, mark=False) and then (False, True); every later step is
    (True, True).
    """

    def forward(self, nodes, dist, current, chosen, time, mask, advance, mark, scale):
        count = nodes.shape[0]
        index = torch.arange(count)
        opening, closing, duration = nodes[:, OPENING], nodes[:, CLOSING], nodes[:, DURATION]
        latest, back = nodes[0, LATEST], dist[:, -1]

        # time update (one_step_update)
        row = dist.index_select(0, current)
        arrive = row.gather(1, chosen.unsqueeze(1)) + time
        wait = torch.clamp(opening.index_select(0, chosen).unsqueeze(1) - arrive, min=0)
        moved = arrive + wait + duration.index_select(0, chosen).unsqueeze(1)
        time = torch.where(advance, moved, time)
        current = torch.where(advance, chosen, current)

        # which nodes can still be visited (feasibility_control)
        row = dist.index_select(0, current)
        arrive = row + time
        wait = torch.clamp(opening - arrive, min=0)
        in_window = arrive + wait <= closing
        back_in_time = arrive + wait + duration + back <= latest
        closed = (index.unsqueeze(0) == current.unsqueeze(1)) & mark
        mask = torch.where(closed, torch.zeros_like(mask), mask)
        mask = mask * in_window.to(mask.dtype) * back_in_time.to(mask.dtype)

        # one step of lookahead (adjacency_matrix); the wait uses the intermediate node's opening time
        earliest = row + time
        leave = earliest + torch.clamp(opening - earliest, min=0) + duration
        arrive_next = dist.unsqueeze(0) + leave.unsqueeze(2)
        wait_next = torch.clamp(opening.unsqueeze(1).unsqueeze(0) - arrive_next, min=0)
        in_window = arrive_next + wait_next <= closing
        back_in_time = arrive_next + wait_next + duration + back <= latest
        adj = mask.unsqueeze(1) * in_window.to(mask.dtype) * back_in_time.to(mask.dtype)
        itself = index.unsqueeze(0) == index.unsqueeze(1)
        adj = torch.where(itself, torch.ones_like(adj), adj)

        # dynamic features (make_dynamic_feat)
        start = nodes[0, OPENING]
        span = latest - start
        reach = time + row
        dynamic = torch.stack(
            (
                (opening - time) / span,
                (closing - time) / span,
                (nodes[:, LATEST] - time) / span,
                ((time - start) / span).expand_as(reach),
                (reach - start) / span,
                (opening - reach) / span,
                (closing - reach) / span,
                (nodes[:, LATEST] - reach) / span,
            ),
            dim=2,
        )

        # scaled static features (data_scaler), with the constants given
        tmax, smax = scale[0], scale[1]
        static = torch.stack(
            (
                nodes[:, X] / 100.0,
                nodes[:, Y] / 100.0,
                duration / duration.max(),
                opening / tmax,
                closing / tmax,
                nodes[:, SCORE] / smax,
                nodes[:, LATEST] / tmax,
            ),
            dim=1,
        )
        return current, time, mask, adj, dynamic, static


def example_inputs(beam: int = 3, count: int = 7) -> tuple[torch.Tensor, ...]:
    nodes = torch.rand(count, 7) * 100
    return (
        nodes,
        torch.rand(count, count),
        torch.zeros(beam, dtype=torch.int64),
        torch.ones(beam, dtype=torch.int64),
        torch.rand(beam, 1),
        torch.ones(beam, count, dtype=torch.uint8),
        torch.tensor(True),
        torch.tensor(True),
        torch.tensor([100.0, 10.0]),
    )


def export(path: Path) -> Path:
    """Write the graph. It holds no weights and serves every instance."""
    beam, count = Dim("batch"), Dim("nodes")
    program = torch.onnx.export(
        State().eval(),
        example_inputs(),
        dynamo=True,
        opset_version=OPSET,
        input_names=INPUTS,
        output_names=OUTPUTS,
        dynamic_shapes={
            "nodes": {0: count},
            "dist": {0: count, 1: count},
            "current": {0: beam},
            "chosen": {0: beam},
            "time": {0: beam},
            "mask": {0: beam, 1: count},
            "advance": None,
            "mark": None,
            "scale": None,
        },
    )
    for value in program.model.graph.inputs:
        if value.name in ("current", "mask", "nodes") and isinstance(value.shape[0], int):
            raise RuntimeError(f"export froze a dimension of {value.name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path), external_data=False)
    strip_metadata(path)
    return path
