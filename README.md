# Offline neural routing

A neural route planner that runs in the browser of a portable device, such as a tablet or phone, with no server doing
the solving. The model is the Transformer-based pointer network of
[*A reinforcement learning approach to the orienteering problem with time windows*](https://arxiv.org/abs/2011.03647)
(Ricardo Gama and Hugo L. Fernandes;
[code](https://github.com/mustelideos/optw_rl)), exported from PyTorch to ONNX and run with ONNX Runtime Web.

**[Try the demo](https://hugoguh.github.io/offline-neural-routing/)**: once loaded, it also works offline.

The motivation is places where connectivity is poor, where planning on the device could matter. Nothing here is a field test.

**This is a proof of concept, not a product:** it tests whether a neural routing model can run on the device, and is
written so that [another model or routing problem can be plugged in](docs/extending.md). So far it has one of each, on academic benchmarks.

It solves the Orienteering Problem with Time Windows (OPTW): plan one day, visiting places while they are open and
collecting the highest total score. There is not time for every place.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-night.gif">
  <img alt="The demo solving the pr01 benchmark: the route draws on the map as the day's visits appear beside it" src="assets/demo.gif">
</picture>

<details>
<summary><b>See how an instance can be edited</b> (four short demos)</summary>

<table>
<tr>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/edit-score-night.gif">
  <img alt="Raising the score of a place the route skipped, then solving again: the route now visits it" src="assets/edit-score.gif">
</picture>
<br><sub><b>Change a score.</b> Tap a place and raise its score; the old route stays faded until you solve again.</sub>
</td>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/edit-end-night.gif">
  <img alt="Ending the day earlier, then solving again: a shorter route" src="assets/edit-end.gif">
</picture>
<br><sub><b>End the day earlier.</b> The old day chart marks the new end.</sub>
</td>
</tr>
<tr>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/edit-start-night.gif">
  <img alt="Starting the day later, then solving again" src="assets/edit-start.gif">
</picture>
<br><sub><b>Start the day later.</b> Same for the start.</sub>
</td>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/edit-random-night.gif">
  <img alt="Drawing a random day, then solving it" src="assets/edit-random.gif">
</picture>
<br><sub><b>Draw a random day</b> (start, end, scores), checked so that it can be solved and is not trivial.</sub>
</td>
</tr>
</table>
</details>

## What it does

- Solves two benchmark regions, `pr01` and `t101`, each with its own trained model (about 2 MB each).
- Greedy search, or beam search with up to 128 beams (16 by default).
- Lets you change the score of any place and when the day starts and ends, or draw a random day (checked to be neither impossible nor cramped). The model was trained on random scores and days like these; place positions and opening hours stay as in the benchmark. The times and scores are scaled with the benchmark's constants, as in the authors' training and their runs on sampled days, so an edited day is read as such a day is. A higher score does not guarantee a visit: the place may not be worth the detour.
- Gives the same scores as the authors' PyTorch code: `pr01` 306 greedy and 308 with 128 beams; `t101` 397 and 399.

Solve times on an iPad mini 6 (iPadOS 26.4, Safari, WebAssembly, one thread), each the median of repeated back-to-back
runs. A single solve after a pause can take up to about 0.1 s longer.

| | greedy | 16 beams | 32 | 64 | 128 |
|---|---|---|---|---|---|
| `pr01` (48 places) | 0.02 s | 0.21 s | 0.38 s | 0.63 s | 1.0 s |
| `t101` (101 places) | 0.04 s | 0.58 s | 1.1 s | 2.3 s | 4.5 s |

## Offline use

On first load the page saves every file on the device (about 18 MB, mostly the ONNX runtime), and then opens and
solves without a connection. Tested in airplane mode on an iPad mini 6, on an iPhone 17 Pro and on an iPhone 11, and in
desktop Chrome.

Browsers allow this only over HTTPS, or from `127.0.0.1` on the same computer:

- To try it on your computer, run it as below, open `http://127.0.0.1:8765/`, then stop the server and reload.
- To install it on a tablet, host the folder `build/site/` (written by `uv run -m scripts.build_site`) on an HTTPS
  static host, open it there once, and on an iPad use "Add to Home Screen". Over your local network the page works but
  is not saved.

A saved copy is updated once every open copy of the page has been closed.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node.js (for the JavaScript tests) and the authors' code, with its
weights, next to this folder (or point `OPTW_RL` to it):

```bash
git clone https://github.com/mustelideos/optw_rl ../optw_rl
# the version the results here were checked against
git -C ../optw_rl checkout a21f70183b6a92bbfa71fa67b8cbb36b59888dcf

uv sync
uv run -m scripts.export         # PyTorch -> ONNX, into build/
uv run pytest
uv run -m scripts.serve_demo     # then open http://127.0.0.1:8765/
```

`scripts/serve_demo.py` serves the model weights to anyone on the network: run it on a network you trust.

## Going further

- [How it is split, and plugging in another model or problem](docs/extending.md)
- [Checking the browser version against PyTorch](docs/matching-pytorch.md)

## Limits

- Each model is trained for one region. Its routes elsewhere can be much worse.
- The instances are academic benchmarks, not real places.
- Not compared with classical methods here: the point is to run a neural model on the device, not to show that it beats other methods. The paper compares it with an iterated local search and the best-known values.

## Where this could go

The longer-term aim is one neural routing model that runs offline on the device and is reused across instances and
routing problems (foundation model), with each user bringing their own places and constraints. This repository does not
show that. It covers a first step only: a single-problem, single-location model of about 430,000 parameters (not a
foundation model), running on the device, in a layout where the model and the problem can be swapped. Whether a general
model would be small and fast enough for a phone is not tested here. The same measurements could be repeated for such a
model once its export, adapter and PyTorch checks are written: file size, solve time on the device, and agreement with
PyTorch. Memory use is not measured.

## Credits

This repository is by Hugo L. Fernandes, with Ricardo Gama, who is also an author of the paper and of the model code below;
the ONNX export, the in-browser search and the page were written for this repository.

- Model, weights and reference code: Ricardo Gama and Hugo L. Fernandes,
  [optw_rl](https://github.com/mustelideos/optw_rl) (MIT). Paper: *A reinforcement learning approach to the
  orienteering problem with time windows*, Computers & Operations Research 133, 2021
  ([arXiv:2011.03647](https://arxiv.org/abs/2011.03647)). The JavaScript search, problem and
  model code follow that code.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT), included in `third_party/ort/`.
- [MAEnvs4VRP](https://github.com/MAL4VRP/maenvs4vrp) (MIT), optional, for a [second check](docs/matching-pytorch.md#a-second-opinion-optional). Paper: Gama, Cunha,
  Fuertes, del-Blanco and Fernandes, *Multiagent environments for vehicle routing problems*, INFORMS Journal on
  Computing, 2026 ([doi:10.1287/ijoc.2025.1211](https://doi.org/10.1287/ijoc.2025.1211),
  [arXiv:2411.14411](https://arxiv.org/abs/2411.14411)).
- Benchmark instances: `pr01` is one of the orienteering instances (pr01 to pr10) that Righini and Salani made from the
  multi-depot problems of Cordeau et al. (1997); they are listed on the
  [KU Leuven test-instances page](https://www.mech.kuleuven.be/en/mim/op) (Righini and Salani, *Networks* 51(3), 2008, 155-170).
  `t101` is from the Gavalas set (Gavalas, Konstantopoulos, Mastakas and Pantziou, *Asia-Pacific Journal of Operational
  Research* 36(1), 2019). Both are used as in the paper above.

The licence notices of optw_rl and ONNX Runtime Web are in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## Licence

MIT, see [LICENSE](LICENSE).
