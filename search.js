// Greedy and beam search for problems that take one action per step from a fixed set, and a model that gives the
// probability of each. It knows nothing about the problem or the network.
//
// As the official OPTW code: candidates are ranked by exp of the summed log probability in float32, so below a sum of
// about -103 (very long sequences) the key is 0 and ties fall back to position. No sampling, no length normalisation.
// Greedy takes beam 0's most probable action without asking problem.open: the model must give closed actions 0.
//
// Problem:
//   actions                         number of actions, A
//   start                           the action every sequence begins with
//   reset()            -> {warmup, observation}    for one beam; warmup is what model.start needs, if anything
//   step(observation, parents, actions, sequences) -> observation; row i continues beam parents[i] with actions[i]
//                                     (sequences, the new ones, is there for problems that want it)
//   open(observation)  -> array of B*A, non-zero where the action is allowed
//   done(observation, b)            has beam b finished?
//   keep(observation, rows)         the observation of those beams only
//   score(sequence)    -> number
// Model:
//   start(warmup)      -> memory
//   forward(observation, memory) -> {probabilities (B*A), memory}
//   keep(memory, rows)              the memory of those beams, in that order
(function (root) {
  const f = Math.fround;

  // The best `width` (beam, action) pairs among the open ones. Ties go to the lowest beam, then action.
  function topPairs(probabilities, open, sums, actions, width) {
    const candidates = [];
    for (let k = 0; k < open.length; k++) {
      if (!open[k]) continue;
      const beam = Math.floor(k / actions);
      const p = probabilities[k];
      candidates.push({ beam, action: k % actions, p, key: f(Math.exp(f(sums[beam] + f(Math.log(p))))) });
    }
    candidates.sort((a, b) => b.key - a.key || a.beam - b.beam || a.action - b.action);
    return candidates.slice(0, width).map(({ beam, action, p }) => ({ beam, action, sum: f(sums[beam] + f(Math.log(p))) }));
  }

  // The single most probable action of one beam, open or not (closed actions have probability 0).
  function argmax(probabilities) {
    let best = 0;
    for (let j = 1; j < probabilities.length; j++) if (probabilities[j] > probabilities[best]) best = j;
    return [{ beam: 0, action: best, sum: 0 }];
  }

  /**
   * width: null for greedy. maxSteps guards against a problem that never finishes.
   * hooks: progress(step, observation, unfinished rows) after each step; choose(step, chosen, sequences) may replace
   * the chosen candidates (used by tests).
   * Returns {score, sequence (the best), sequences (all finished, in finishing order)}.
   */
  async function search(problem, model, width = null, hooks = {}, maxSteps = 10 * problem.actions) {
    const reset = await problem.reset();
    let observation = reset.observation;
    let memory = await model.start(reset.warmup);
    let sequences = [[problem.start]];
    let sums = [0];
    const finished = [];

    for (let k = 0; sequences.length; k++) {
      if (k >= maxSteps) throw new Error("the search did not end");
      const out = await model.forward(observation, memory);
      let chosen = width === null
        ? argmax(out.probabilities)
        : topPairs(out.probabilities, problem.open(observation), sums, problem.actions, width);
      if (hooks.choose) chosen = hooks.choose(k, chosen, sequences);
      if (!chosen.length) throw new Error("no action is open");

      const parents = chosen.map((c) => c.beam);
      sums = chosen.map((c) => c.sum);
      sequences = chosen.map((c) => [...sequences[c.beam], c.action]);
      memory = model.keep(out.memory, parents);
      observation = await problem.step(observation, parents, chosen.map((c) => c.action), sequences);

      const active = [];
      sequences.forEach((sequence, b) => {
        if (problem.done(observation, b)) finished.push(sequence);
        else active.push(b);
      });
      if (hooks.progress) hooks.progress(k + 1, observation, active);
      if (active.length && active.length < sequences.length) {
        sequences = active.map((b) => sequences[b]);
        sums = active.map((b) => sums[b]);
        memory = model.keep(memory, active);
        observation = problem.keep(observation, active);
      } else if (!active.length) {
        sequences = [];
      }
    }

    const scores = finished.map((sequence) => problem.score(sequence));
    const best = scores.indexOf(Math.max(...scores)); // the first maximum, in finishing order
    return { score: scores[best], sequence: finished[best], sequences: finished };
  }

  const api = { search, topPairs };
  if (typeof module !== "undefined") module.exports = api;
  else root.searching = api;
})(typeof self !== "undefined" ? self : this);
