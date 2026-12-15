// The OPTW as a problem for search.js, run by the state graph (routing/problems/optw/rules.py).
//
// Observation, per beam: current node (B), time (B, 1), feasibility mask (B, N), lookahead mask (B, N, N) and
// dynamic features (B, N, 8). Static features (N, 7) are shared by all beams. A model for this problem reads these.
(function (root) {
  const { select } = typeof module !== "undefined" ? require("../tensors.js") : root.tensors;
  const COLUMNS = 7, OPENING = 3, SCORE = 5;
  const f = Math.fround;
  const PER_BEAM = ["current", "time", "mask", "adjacency", "dynamic"];

  // problem: {nodes: Float32Array(N*7), dist: Float32Array(N*N), scale: [Tmax, Smax]}; the last node is a copy of the start.
  // scale divides the times and scores of the static features: the benchmark's, also for an edited day, as in training.
  // intercept(out, feeds, sequences) may alter what the graph returned (used by tests).
  function optwProblem(ort, session, problem, intercept) {
    const count = problem.nodes.length / COLUMNS;
    const tensor = (type, data, dims) => new ort.Tensor(type, data, dims);
    const nodes = tensor("float32", problem.nodes, [count, COLUMNS]);
    const dist = tensor("float32", problem.dist, [count, count]);
    const flag = (value) => tensor("bool", Uint8Array.of(value ? 1 : 0), []);
    if (!problem.scale) throw new Error("the problem has no scale (Tmax, Smax)");
    const scale = tensor("float32", Float32Array.from(problem.scale), [2]);

    async function run(state, chosen, advance, mark, sequences) {
      const feeds = { nodes, dist, current: state.current, chosen, time: state.time, mask: state.mask,
        advance: flag(advance), mark: flag(mark), scale };
      let out = await session.run(feeds);
      if (intercept) out = intercept(out, feeds, sequences);
      return { current: out.current_out, time: out.time_out, mask: out.mask_out, adjacency: out.adj_mask,
        dynamic: out.dynamic, static: out.static };
    }

    return {
      actions: count,
      start: 0,
      // As the official code: one pass with the start still open (the model's warm-up), then one with it closed.
      async reset() {
        const initial = {
          current: tensor("int64", BigInt64Array.of(0n), [1]),
          time: tensor("float32", Float32Array.of(problem.nodes[OPENING]), [1, 1]),
          mask: tensor("uint8", new Uint8Array(count).fill(1), [1, count]),
        };
        const warmup = await run(initial, initial.current, false, false, [[0]]);
        const observation = await run(warmup, warmup.current, false, true, [[0]]);
        return { warmup, observation };
      },
      step(observation, parents, actions, sequences) {
        const state = {};
        for (const name of ["current", "time", "mask"]) state[name] = select(ort, observation[name], parents);
        const chosen = tensor("int64", BigInt64Array.from(actions, (a) => BigInt(a)), [actions.length]);
        return run(state, chosen, true, true, sequences);
      },
      open: (observation) => observation.mask.data,
      done: (observation, b) => !observation.mask.data[b * count + count - 1],
      keep(observation, rows) {
        const kept = { ...observation };
        for (const name of PER_BEAM) kept[name] = select(ort, observation[name], rows);
        return kept;
      },
      score: (sequence) => sequence.reduce((total, i) => f(total + problem.nodes[i * COLUMNS + SCORE]), 0),
      // The sequence as a route: the end node is the start again.
      route: (sequence) => [...sequence.slice(0, -1), 0],
      // The earliest current time among these beams; it never decreases over a search.
      clock: (observation, rows) =>
        (rows.length ? Math.min(...rows.map((b) => observation.time.data[b])) : undefined),
    };
  }

  const api = { optwProblem };
  if (typeof module !== "undefined") module.exports = api;
  else root.optwEnv = api;
})(typeof self !== "undefined" ? self : this);
