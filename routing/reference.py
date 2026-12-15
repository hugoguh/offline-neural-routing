"""PyTorch results to compare with: the authors' greedy and beam search, run on their network or on the ONNX step.

`Adapter` gives a backend the official network's interface, so the official `RunEpisode` and `BeamSearch`
(masks, state updates, beam selection) can drive it.
"""

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import onnxruntime as ort
import torch

from routing import official
from routing.models.pointer_network.export import INPUTS, OUTPUTS

BEAM = 128
N_STATIC = 7
HIDDEN = 128


def torch_backend(net):
    """The official network, unmodified."""

    def run(static, dynamic, prev_enc, adj_mask, dec_input, h, c, mask, first):
        emb = torch.cat((net.sta_emb(static), net.dyn_emb(dynamic)), dim=2)
        if first:
            enc = net(emb, emb, adj_mask, emb, (h, c), mask, first_step=True)[2]
            return None, h, c, enc
        policy, (h_out, c_out), enc = net(emb, prev_enc, adj_mask, dec_input, (h, c), mask)
        return policy, h_out, c_out, enc

    return run


def ort_backend(path: Path):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def run(*inputs):
        *tensors, first = inputs
        feeds = {name: t.contiguous().numpy() for name, t in zip(INPUTS, tensors)}
        feeds["first"] = torch.tensor(first).numpy()
        return tuple(torch.from_numpy(out) for out in session.run(OUTPUTS, feeds))

    return run


def initial_state(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    description = json.loads(path.with_suffix(".json").read_text())
    return torch.tensor([description["h0"]]), torch.tensor([description["c0"]])


class Adapter:
    def __init__(self, backend, h0: torch.Tensor, c0: torch.Tensor):
        self.backend = backend
        self.decoder = SimpleNamespace(hidden_0=(h0, c0))

    # The graph does the embedding, so the official code is handed the raw features to concatenate.
    def sta_emb(self, x):
        return x

    def dyn_emb(self, x):
        return x

    def __call__(self, features, enc_hidden, adj_mask, dec_input, dec_hidden, mask, first_step=False):
        batch, nodes = mask.shape
        if first_step:
            enc_hidden = torch.zeros(batch, nodes, HIDDEN)
            dec_input = torch.zeros(batch, HIDDEN)
        policy, h, c, enc = self.backend(
            features[..., :N_STATIC], features[..., N_STATIC:], enc_hidden, adj_mask, dec_input, *dec_hidden, mask,
            first_step,
        )
        if first_step:
            return None, None, enc
        return policy, (h, c), enc


def solve(network, nodes, distances, beam: int | None = None, scale: tuple[float, float] | None = None):
    """Return (score, visited sequences). `beam=None` is greedy.

    The sequences are one row per finished beam (greedy: one row), padded as the official code pads them. `scale` is
    (Tmax, Smax); by default the table's own, as the official code takes them for the instance it is given. For a day
    sampled from a benchmark, pass the benchmark's, which is what the official training and runs use.
    """
    from src.sampling_norm_utils import data_scaler, instance_dependent_norm_const
    from src.solution_construction import BeamSearch, RunEpisode

    nodes, distances = torch.from_numpy(nodes), torch.from_numpy(distances)
    args = Namespace(device=torch.device("cpu"))
    tmax, smax = scale if scale is not None else instance_dependent_norm_const(nodes)
    scaled = data_scaler(nodes, {"Tmax": tmax, "Smax": smax})
    inputs = (nodes.unsqueeze(0), scaled.unsqueeze(0), nodes[0, 3], distances)
    with torch.no_grad():
        if beam is None:
            steps, *_ = RunEpisode(network, args)(*inputs, "greedy")
            sequences = torch.stack(steps, dim=1)
        else:
            sequences, _ = BeamSearch(network, args)(*inputs, "greedy", beam)
    scores = nodes[:, 5][sequences].sum(dim=1)
    return scores.max().item(), sequences
