// When each stop of a route is reached, started and left. Times are in the benchmark's own units.
(function (root) {
  const COLUMNS = 7;

  function schedule(problem, route) {
    const count = problem.nodes.length / COLUMNS;
    const at = (i, column) => problem.nodes[i * COLUMNS + column];
    let time = at(0, 3);
    return route.slice(1).map((node, k) => {
      const arrive = time + problem.dist[route[k] * count + node];
      const begin = Math.max(arrive, at(node, 3));
      time = begin + (node ? at(node, 2) : 0); // the last leg returns to the start
      return { node, arrive, begin, leave: time, open: at(node, 3), close: at(node, 4), score: at(node, 5) };
    });
  }

  // The day is taken to end when the last place closes (or at the return limit, if earlier): little can happen
  // after that.
  function dayEnd(problem) {
    const count = problem.nodes.length / COLUMNS;
    let lastClose = 0;
    for (let i = 1; i < count - 1; i++) lastClose = Math.max(lastClose, problem.nodes[i * COLUMNS + 4]);
    return Math.min(lastClose, problem.nodes[6]);
  }

  // How far through the day the search is, 0 to 1.
  function progress(problem, time) {
    const start = problem.nodes[3], end = dayEnd(problem);
    return time === undefined ? 1 : Math.min(Math.max((time - start) / (end - start), 0), 1);
  }

  const api = { schedule, progress, dayEnd };
  if (typeof module !== "undefined") module.exports = api;
  else root.routes = api;
})(typeof self !== "undefined" ? self : this);
