// Solve with and without skipping closed places, on the benchmark and on random days, under ONNX Runtime Web.
// Usage: node tests/js/skip_check.js <folder with state.onnx, <region>.onnx, <region>_problem.json> <region>
// Prints one JSON line: for each case, both results and the largest number of places the network was sent.
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");
const root = path.resolve(__dirname, "..", "..");
const ort = require(path.join(root, "third_party/ort/ort.wasm.min.js"));
const { decode } = require("../../js/optw-pointer-network.js");
const edits = require("../../js/problems/optw-edit.js");

ort.env.wasm.wasmPaths = pathToFileURL(path.join(root, "third_party/ort") + path.sep).href;
ort.env.wasm.numThreads = 1;
const [folder, region] = process.argv.slice(2);
const SCORES = { pr01: "uniform", t101: "duration" };
const seeded = (seed) => () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
const load = (name) => ort.InferenceSession.create(new Uint8Array(fs.readFileSync(path.join(folder, name))));

(async () => {
  const raw = JSON.parse(fs.readFileSync(path.join(folder, `${region}_problem.json`)));
  const base = { ...raw, nodes: Float32Array.from(raw.nodes), dist: Float32Array.from(raw.dist) };
  const state = await load("state.onnx"), network = await load(`${region}.onnx`);
  let sent = []; // places per step call, the warm-up excluded
  const model = { run: (feeds) => {
    if (!feeds.first.data[0]) sent.push(feeds.mask.dims[1]);
    return network.run(feeds);
  } };
  const solve = async (problem, width, skipClosed) => {
    sent = [];
    const out = await decode(ort, { state, model }, problem, width, {}, { skipClosed });
    return { ...out, fewest: Math.min(...sent), most: Math.max(...sent) };
  };

  const rand = seeded(5);
  const cases = [null, 16, 128].map((width) => ({ day: "benchmark", problem: base, width }));
  for (let day = 0; day < 5; day++) {
    const problem = edits.apply(base, edits.random(base, rand, SCORES[region]).edit);
    for (const width of [null, 16]) cases.push({ day, problem, width });
  }
  const out = [];
  for (const { day, problem, width } of cases) {
    out.push({ day, width, places: base.nodes.length / 7,
      full: await solve(problem, width, false), skip: await solve(problem, width, true) });
  }
  console.log(JSON.stringify(out));
})();
