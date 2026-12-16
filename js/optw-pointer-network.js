// This problem with this model: the OPTW and the recurrent pointer network, wired to the search.
// Together they follow the official RunEpisode and BeamSearch (https://github.com/mustelideos/optw_rl, MIT).
(function (root) {
  const node = typeof module !== "undefined";
  const { search } = node ? require("./search.js") : root.searching;
  const { optwProblem } = node ? require("./problems/optw.js") : root.optwEnv;
  const { pointerNetwork } = node ? require("./models/pointer-network.js") : root.pointerNet;

  /**
   * sessions: {state, model}. instance: {nodes, dist, h0, c0}. width: null for greedy.
   * hooks: progress(step, time) after each step, with the earliest current time of the unfinished beams (undefined
   * when all are finished). options: {skipClosed}, see models/pointer-network.js.
   * For tests: choose(step, chosen, sequences), state(out, feeds, sequences).
   * Returns {score, route, sequences}.
   */
  async function decode(ort, sessions, instance, width = null, hooks = {}, options = {}) {
    const problem = optwProblem(ort, sessions.state, instance, hooks.state);
    const model = pointerNetwork(ort, sessions.model, instance, options);
    const result = await search(problem, model, width, {
      choose: hooks.choose,
      progress: hooks.progress && ((k, observation, rows) => hooks.progress(k, problem.clock(observation, rows))),
    }, problem.actions + 2); // a route cannot be longer
    return { score: result.score, route: problem.route(result.sequence), sequences: result.sequences };
  }

  const api = { decode };
  if (node) module.exports = api;
  else root.optw = api;
})(typeof self !== "undefined" ? self : this);
