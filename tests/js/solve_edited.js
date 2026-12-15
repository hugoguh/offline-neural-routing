// Solve edited days with the page's own code (the edit, the state graph, the network, the beam search) under ONNX
// Runtime Web. Usage: node tests/js/solve_edited.js <folder with state.onnx, <region>.onnx, <region>_problem.json> <region>
// Prints one JSON line: for each day, the edit, the edited node table, and the route and score found.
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
  const lim = edits.limits(base), rand = seeded(11);
  const top = Math.max(...Array.from({ length: base.nodes.length / 7 - 2 }, (_, i) => base.nodes[(i + 1) * 7 + 5]));
  const days = [
    edits.random(base, rand, SCORES[region]).edit,
    edits.random(base, rand, SCORES[region]).edit,
    { scores: {}, start: Math.round((lim.startMin + lim.startMax) / 2), end: null }, // only the start
    { scores: {}, start: null, end: lim.endMin(base.nodes[3]) + 20 },                // only the end
    { scores: { 2: top, 3: top }, start: null, end: null },                          // only scores
  ];
  const sessions = { state: await load("state.onnx"), model: await load(`${region}.onnx`) };
  const out = [];
  for (const edit of days) {
    const edited = edits.apply(base, edit);
    const result = await decode(ort, sessions, edited, 16);
    out.push({ edit, nodes: Array.from(edited.nodes), route: result.route, score: result.score });
  }
  console.log(JSON.stringify(out));
})();
