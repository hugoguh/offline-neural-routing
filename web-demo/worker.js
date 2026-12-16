// Decoding runs here so that the page stays responsive: one graph call can block for seconds.
importScripts("ort/ort.wasm.min.js", "tensors.js", "search.js", "optw.js", "optw-edit.js", "pointer-network.js", "optw-pointer-network.js",
  "schedule.js");
ort.env.wasm.wasmPaths = new URL("./ort/", location.href).href;
ort.env.wasm.numThreads = 1;

const sessions = {};
const problems = {};
const loadTimes = {}; // first load of each instance, in ms
const pending = {}; // each file is loaded once, even when asked for twice

const once = (key, make) => (pending[key] ??= make().catch((e) => { delete pending[key]; throw e; }));
const create = (file) => ort.InferenceSession.create(`./models/${file}`, { executionProviders: ["wasm"] });

// The three files are fetched together, not one after the other: the first visit waits for the slowest, not the sum.
async function load(region) {
  const t0 = performance.now();
  const [state, model, problem] = await Promise.all([
    once("state", () => create("state.onnx")),
    once(region, () => create(`optw_${region}.onnx`)),
    once(`problem ${region}`, async () => {
      const response = await fetch(`./models/problem_${region}.json`);
      if (!response.ok) throw new Error(`the instance file did not load (${response.status})`);
      const p = await response.json();
      return { ...p, nodes: Float32Array.from(p.nodes), dist: Float32Array.from(p.dist) };
    }),
  ]);
  sessions.state = state;
  sessions[region] = model;
  problems[region] = problem;
  loadTimes[region] ??= performance.now() - t0;
  return problem;
}

onmessage = async ({ data: { region, width, id, edit } }) => {
  try {
    const benchmark = await load(region);
    postMessage({ id, type: "problem", nodes: benchmark.nodes, dist: benchmark.dist });
    if (width === undefined) return; // only asked to show the instance
    const problem = edit ? optwEdit.apply(benchmark, edit) : benchmark; // the visitor's scores and day
    const loadMs = loadTimes[region];
    let steps = 0;
    const t1 = performance.now();
    const result = await optw.decode(ort, { state: sessions.state, model: sessions[region] }, problem, width, {
      progress: (k, time) => {
        steps = k;
        postMessage({ id, type: "progress", fraction: routes.progress(problem, time) });
      },
    }, { skipClosed: true }); // send the network only the open places: see pointer-network.js
    postMessage({ id, type: "done", score: result.score, route: result.route, steps, loadMs,
      totalMs: performance.now() - t1 });
  } catch (e) {
    postMessage({ id, type: "error", error: String(e).slice(0, 300) });
  }
};
