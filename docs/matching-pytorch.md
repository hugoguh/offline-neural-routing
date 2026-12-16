# Checking the browser version against PyTorch

The browser runs two ONNX graphs, one step of the network and the rules of the problem, and a search written in
JavaScript ([how it is split](extending.md)).

## The checks

The reference is the [authors' code](https://github.com/mustelideos/optw_rl) at a pinned commit. All checks use the two
instances of the demo, `pr01` and `t101`.

| Check | What must hold | Runs on | Test |
|---|---|---|---|
| Rules | the rules graph gives exactly the values of the authors' functions, on each call of a greedy and a 128-beam run | Python | [test_optw_state.py](../tests/test_optw_state.py) |
| Network, step by step | on the same inputs, ONNX probabilities stay within a limit of PyTorch's | Python | [test_optw.py](../tests/test_optw.py) |
| Whole solutions | with the authors' search and rules, the ONNX network gives the same score and visit sequences | Python | [test_optw.py](../tests/test_optw.py) |
| Everything in JavaScript | each step keeps the same candidates as PyTorch, and the routes match | Node | [test_optw_js.py](../tests/test_optw_js.py) |
| Skipping closed places, as the page does | the same score, route and visit sequences as with every place sent, on the benchmark and on random days | Node | [test_skip.py](../tests/test_skip.py) |

**How close is close enough?** The rules are simple arithmetic and match exactly; the network's 32-bit results differ in
the last digits between libraries. The limit on probabilities is therefore measured: three times the gap between PyTorch
in 32 and 64 bits on the same run, kept between 0.00001 and 0.0001. In one run on a Mac, the largest difference was
0.000016 (`t101`, 128 beams).

**Close calls in beam search.** A tiny difference can swap two candidates at the edge of the beam. The search ranks
candidates by the same formula as the original, in 32 bits, and breaks ties by position
([search.js](../js/search.js)). The JavaScript test accepts at most four swaps, and only between candidates whose
summed log-probabilities are within 0.0001.

**Does the check notice mistakes?** The rules, network and JavaScript comparisons are also run with something broken
on purpose, such as a missing mask or a zeroed network memory, and must notice it.

The JavaScript checks run ONNX Runtime Web under Node, not inside a browser. On the tablet and phones where the demo
ran, the scores shown were the expected ones.

## A second opinion (optional)

[MAEnvs4VRP](https://github.com/MAL4VRP/maenvs4vrp), a separate implementation (by a group that includes
both authors of the model), checks the result on `pr01`: its copy of the instance is the same problem, and its
environment accepts the model's routes with the same scores.

```bash
uv sync --group maenvs   # large: PyTorch tools and their dependencies
uv run pytest tests/test_maenvs.py   # the first run downloads the benchmark instances
```
