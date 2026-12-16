"""The model as one ONNX graph per decoding step: its inputs, loading the weights, exporting."""

import json
from argparse import Namespace
from pathlib import Path

import torch
from torch import nn
from torch.export import Dim

from routing import official
from routing.onnx_file import OPSET, strip_metadata

INPUTS = ["static", "dynamic", "prev_enc", "adj_mask", "dec_input", "h", "c", "mask", "first"]
OUTPUTS = ["policy", "h_out", "c_out", "enc"]


def load_network(region: str):
    """The official network with the released weights."""
    from src.neural_net import RecPointerNetwork

    weights = official.weights_path(region)
    args = json.loads((weights.parent / "model_article_training_args.txt").read_text())
    args = Namespace(**args, use_checkpoint=False)
    net = RecPointerNetwork(args.nfeatures, args.ndfeatures, args.rnn_hidden, args)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval()


class Attention(nn.Module):
    """The official multi-head attention, with the same weights, written so `torch.export` can trace it.

    Two changes: the mask is applied out of place (the original fills `attn.data`), and the heads are separated
    by indexing (the original's `split(batch_size)` freezes the batch dimension, as `chunk` does).
    """

    def __init__(self, original):
        super().__init__()
        self.w_q, self.w_k, self.w_v = original.w_q, original.w_k, original.w_v
        self.n_heads, self.d_model, self.d_k = original.n_heads, original.d_model, original.d_k
        self.scale = float(original.attention.scale_factor)

    def forward(self, q, k, v, attn_mask, is_adj=True):
        heads, batch = self.n_heads, q.shape[0]
        q, k, v = (
            torch.bmm(x.repeat(heads, 1, 1).view(heads, -1, self.d_model), w).view(-1, x.shape[1], self.d_k)
            for x, w in ((q, self.w_q), (k, self.w_k), (v, self.w_v))
        )
        attn = torch.bmm(q, k.transpose(1, 2)) / self.scale
        attn = attn.masked_fill(attn_mask.repeat(heads, 1, 1) == 0, -1e32)
        attn = torch.softmax(attn, dim=-1)
        out = torch.bmm(attn, v)
        out = out.view(heads, batch, -1, self.d_k)
        return tuple(out[i] for i in range(heads)), attn


class Step(nn.Module):
    """Embeddings, set encoder and decoder for one step.

    With `first` true the encoder uses its own input as keys (the official extra first pass); ignore the policy then.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, static, dynamic, prev_enc, adj_mask, dec_input, h, c, mask, first):
        emb = torch.cat((self.net.sta_emb(static), self.net.dyn_emb(dynamic)), dim=2)
        keys = torch.where(first, emb, prev_enc)
        enc = self.net.encoder(emb, keys, adj_mask, None)
        policy, (h_out, c_out) = self.net.decoder(dec_input, (h, c), enc, mask)
        return policy, h_out, c_out, enc


def example_inputs(batch: int = 3, nodes: int = 7, hidden: int = 128) -> tuple[torch.Tensor, ...]:
    """Inputs for tracing. Sizes are above 1 so that no dimension is hard-coded."""
    return (
        torch.rand(batch, nodes, 7),
        torch.rand(batch, nodes, 8),
        torch.rand(batch, nodes, hidden),
        torch.ones(batch, nodes, nodes, dtype=torch.uint8),
        torch.rand(batch, hidden),
        torch.rand(batch, hidden),
        torch.rand(batch, hidden),
        torch.ones(batch, nodes, dtype=torch.uint8),
        torch.tensor(False),
    )


def export(region: str, path: Path) -> Path:
    """Write the ONNX file and, beside it, a JSON with what a caller needs: the initial LSTM state."""
    net = load_network(region)
    for layer in net.encoder.layers:
        layer.enc_self_attn.attention = Attention(layer.enc_self_attn.attention)
    batch, nodes = Dim("batch"), Dim("nodes")
    per_node, per_batch = {0: batch, 1: nodes}, {0: batch}
    program = torch.onnx.export(
        Step(net).eval(),
        example_inputs(),
        dynamo=True,
        opset_version=OPSET,
        input_names=INPUTS,
        output_names=OUTPUTS,
        dynamic_shapes={
            "static": per_node,
            "dynamic": per_node,
            "prev_enc": per_node,
            "adj_mask": {0: batch, 1: nodes, 2: nodes},
            "dec_input": per_batch,
            "h": per_batch,
            "c": per_batch,
            "mask": per_node,
            "first": None,
        },
    )
    for value in program.model.graph.inputs:
        if value.name != "first" and isinstance(value.shape[0], int):
            raise RuntimeError(f"export froze the batch dimension of {value.name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path), external_data=False)
    strip_metadata(path)
    h0, c0 = net.decoder.hidden_0
    description = {"region": region, "commit": official.COMMIT, "h0": h0[0].tolist(), "c0": c0[0].tolist()}
    path.with_suffix(".json").write_text(json.dumps(description))
    return path
