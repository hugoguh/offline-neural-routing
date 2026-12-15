// Edits to an OPTW instance that the model was trained for: the score of each place, and when the day starts and ends.
//
// The model saw scores, day hours and start point change during training; place positions, opening hours and visit
// durations stayed those of the benchmark instance. The hours offered are exactly the authors' sampler's
// (src/sampling_norm_utils.py and src/problem_config.py in https://github.com/mustelideos/optw_rl). The scores are
// drawn the same way (uniform, or growing with the visit's duration plus noise) but go up to the benchmark's
// highest score, not 1.1 times that as in the sampler.
//
// problem: {nodes: Float32Array(N*7), dist: Float32Array(N*N)}; the last node is a copy of the start.
// edit: {scores: {node: score}, start: time or null, end: time or null}; null keeps the benchmark's.
(function (root) {
  const COLUMNS = 7, OPENING = 3, CLOSING = 4, SCORE = 5, LATEST = 6;
  const MARGIN = 4 / 24, START_BY = 15 / 24, END_AFTER = 12 / 24, DURATION = 2, SPREAD = 10;
  const cell = (p, i, column) => p.nodes[i * COLUMNS + column];
  const places = (p) => p.nodes.length / COLUMNS - 2;

  const unedited = () => ({ scores: {}, start: null, end: null });
  const isEdited = (edit) => !!(Object.keys(edit.scores).length || edit.start !== null || edit.end !== null);

  // What may be chosen. top: the highest score of the benchmark; endMin depends on the start chosen.
  function limits(base) {
    let day = 0, top = 0;
    for (let i = 0; i < places(base) + 2; i++) day = Math.max(day, cell(base, i, CLOSING));
    for (let i = 1; i <= places(base); i++) top = Math.max(top, cell(base, i, SCORE));
    const margin = Math.trunc(MARGIN * day);
    const end = Math.trunc(cell(base, 0, LATEST));
    const endMax = end + margin - 1;
    return {
      top, margin,
      startMin: Math.trunc(cell(base, 0, OPENING)) - margin,
      startMax: Math.max(Math.min(Math.trunc(Math.min(START_BY * day, end + margin)) - 1, endMax - margin),
                       Math.trunc(cell(base, 0, OPENING))),
      endMax,
      endMin: (start) => Math.trunc(Math.max(END_AFTER * day, start + margin)),
    };
  }

  // The problem with the edit applied. Positions, opening hours and distances are shared with the original.
  function apply(base, edit) {
    const nodes = Float32Array.from(base.nodes), count = places(base) + 2;
    for (const [node, score] of Object.entries(edit.scores)) nodes[node * COLUMNS + SCORE] = score;
    for (const i of [0, count - 1]) {
      if (edit.start !== null) nodes[i * COLUMNS + OPENING] = edit.start;
      if (edit.end !== null) nodes[i * COLUMNS + CLOSING] = edit.end;
    }
    if (edit.end !== null) for (let i = 0; i < count; i++) nodes[i * COLUMNS + LATEST] = edit.end;
    return { ...base, nodes };
  }

  // Can place j be visited on its own, going from the start and back before the day ends?
  function visitable(problem, from, time, j) {
    const count = places(problem) + 2;
    const begin = Math.max(time + problem.dist[from * count + j], cell(problem, j, OPENING));
    const leave = begin + cell(problem, j, DURATION);
    const ok = begin <= cell(problem, j, CLOSING) && leave + problem.dist[j * count + count - 1] <= cell(problem, 0, LATEST);
    return { ok, leave };
  }

  // A simple plan: always the place with the best score per time spent that is still possible.
  function simpleRoute(problem) {
    const count = places(problem) + 2;
    const route = [0], seen = new Set();
    let here = 0, time = cell(problem, 0, OPENING);
    for (;;) {
      let best = null;
      for (let j = 1; j <= count - 2; j++) {
        if (seen.has(j)) continue;
        const { ok, leave } = visitable(problem, here, time, j);
        const value = cell(problem, j, SCORE) / Math.max(leave - time, 1e-6);
        if (ok && (!best || value > best.value)) best = { j, leave, value };
      }
      if (!best) return route;
      route.push(best.j); seen.add(best.j); here = best.j; time = best.leave;
    }
  }

  // Is the day neither impossible nor cramped? A simple plan must visit several places (that also means some can be
  // reached). Measured on both instances: plans visit about 14 places on the benchmark's own day.
  const MIN_STOPS = 8;
  function check(problem) {
    const start = cell(problem, 0, OPENING);
    let reachable = 0;
    for (let j = 1; j <= places(problem); j++) if (visitable(problem, 0, start, j).ok) reachable++;
    const stops = simpleRoute(problem).length - 1;
    const ok = stops >= MIN_STOPS;
    return { ok, reachable, stops };
  }

  // A random day like the authors' training days, tried until it passes the check. scores: "uniform", or "duration"
  // (a score that follows the visit's duration, as for the t101 model). rand: () => number in [0, 1).
  function random(base, rand = Math.random, scores = "uniform", tries = 50) {
    const lim = limits(base), count = places(base);
    const whole = (low, high) => low + Math.floor(rand() * (high - low + 1));
    let longest = 0;
    for (let i = 1; i <= count; i++) longest = Math.max(longest, cell(base, i, DURATION));
    const normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    for (let attempt = 0; attempt < tries; attempt++) {
      const start = whole(lim.startMin, lim.startMax);
      const edit = { scores: {}, start, end: whole(lim.endMin(start), lim.endMax) };
      for (let i = 1; i <= count; i++) {
        const raw = scores === "duration" ? (lim.top / longest) * cell(base, i, DURATION) + SPREAD * normal()
          : whole(1, lim.top);
        edit.scores[i] = Math.min(Math.max(Math.round(raw), 1), lim.top);
      }
      const result = check(apply(base, edit));
      if (result.ok) return { edit, ...result };
    }
    return null;
  }

  const api = { unedited, isEdited, limits, apply, check, random, simpleRoute };
  if (typeof module !== "undefined") module.exports = api;
  else root.optwEdit = api;
})(typeof self !== "undefined" ? self : this);
