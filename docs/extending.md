# How it is split, and plugging in another model or problem

## How it is split

```text
PyTorch ──export──▶ model graph ─┐
                                 ├──▶ ONNX Runtime Web ──▶ search in JavaScript ──▶ page
problem rules ────▶ rules graph ─┘
```

The model chooses one place at a time, and between two choices the rules of the problem decide what is still possible.
So two things are exported to ONNX: the network (one step of it) and the rules. The search is written in JavaScript.

Writing the rules as an ONNX graph keeps them in 32-bit arithmetic, in the same order as the original code, instead of
rewriting them in JavaScript's 64-bit numbers.

Exporting the network needed two changes to its attention layer, with the same weights: the mask is applied without
modifying a tensor in place, and the attention heads are separated by indexing, because `split` fixed the batch size in
the exported file ([export.py](../routing/models/pointer_network/export.py)).

| Path | Role |
|---|---|
| `js/search.js` | greedy and beam search; knows nothing about the problem or the network |
| `js/problems/optw.js` | the problem in the browser: state, allowed actions and score |
| `js/models/pointer-network.js` | the model in the browser: its memory and the probability of each action |
| `js/optw-pointer-network.js` | connects this problem and this model to the search |
| `js/problems/optw-edit.js` | the changes a visitor can make to an instance (scores, the day) and the random day |
| `routing/problems/optw/` | instances, and the problem rules written as an ONNX graph (`state.onnx`) |
| `routing/models/pointer_network/` | ONNX export of the network |
| `scripts/` | write the model files and the folder that works offline, and serve the demo |
| `web-demo/` | the page, the worker that runs the search (`worker.js`), `schedule.js` (the day chart) and the service worker |
| `third_party/` | ONNX Runtime Web |

## Plugging in another model or problem

The search talks to a **problem** and a **model** only through these, described at the top of `js/search.js`:

| Problem | Model |
|---|---|
| `actions`, `start` | |
| `reset()`, `step()` | `start()`, `forward()` |
| `open()`, `done()`, `score()` | |
| `keep()` | `keep()` |

- **Another model for the OPTW:** put its ONNX export in a folder of its own under `routing/models/`, and write an adapter like
  `js/models/pointer-network.js`.
- **Another problem:** write an adapter like `js/problems/optw.js`, with its rules in JavaScript or as an ONNX graph
  (as `routing/problems/optw/rules.py` does), and a model adapter that reads its state. `tests/js/search.test.js` does this with a
  small made-up problem.

**Skipping closed places** (`skipClosed` in `js/models/pointer-network.js`, on in the page) sends the network only the
places still open. It is exact, up to 32-bit rounding, only if open places never read closed ones, a closed place never
reopens, and a closed place has probability 0. That holds for this model and the OPTW. It would not hold where a place
can reopen, such as a customer who fits in the vehicle again after it returns to the depot.

What you would also have to change: a file like `js/optw-pointer-network.js`, which connects the two; the export scripts; the file list in
`scripts/build_site.py`; the list of scripts that `web-demo/worker.js` imports; and the page (`web-demo/`), whose map, day chart,
edit controls and `SCORES` (how a random day draws scores for each instance) are specific to the OPTW.

Limits of the search: one action per step from a fixed set, maximising a score, with no sampling. Environments from
libraries such as MAEnvs4VRP do not run in the browser as they are: their rules would have to be rewritten in JavaScript or as an ONNX graph, as the OPTW's were.
