// The page's worker, run with stand-ins for ONNX Runtime and the network: each file is loaded once, a failed file is
// tried again, and an edited day reaches the search. Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "..", "web-demo", "worker.js"), "utf8");

function worker({ failModel = 0, status = 200 } = {}) {
  const created = [], fetched = [], posted = [], decoded = [];
  let modelFailures = failModel, problemStatus = status;
  const context = {
    importScripts() {},
    location: { href: "https://someone.github.io/some-repo/worker.js" },
    performance: { now: () => 0 },
    URL,
    postMessage: (message) => posted.push(message),
    ort: { env: { wasm: {} }, InferenceSession: { create: async (file) => {
      created.push(file);
      if (file.includes("optw_") && modelFailures-- > 0) throw new Error("the model did not load");
      return { file };
    } } },
    fetch: async (url) => { fetched.push(url); return { ok: problemStatus === 200, status: problemStatus,
      json: async () => ({ nodes: [0, 0, 0, 0, 100, 0, 100], dist: [0] }) }; },
    optw: { decode: async (_ort, sessions, problem, width, hooks, options) => { decoded.push({ sessions, problem, width, options });
      hooks.progress(1, 0);
      return { score: 1, route: [0], sequences: [] }; } },
    optwEdit: { apply: (base, edit) => ({ ...base, edited: edit }) },
    routes: { progress: () => 0.5 },
  };
  vm.runInNewContext(source, context);
  const ask = (message) => context.onmessage({ data: message });
  return { ask, created, fetched, posted, decoded, setStatus: (s) => (problemStatus = s) };
}

test("one instance is loaded once, even when it is asked for twice at the same time", async () => {
  const w = worker();
  await Promise.all([w.ask({ region: "pr01", id: 1 }), w.ask({ region: "pr01", id: 2 })]);
  await w.ask({ region: "pr01", id: 3 });
  assert.deepStrictEqual(w.created.sort(), ["./models/optw_pr01.onnx", "./models/state.onnx"]);
  assert.strictEqual(w.fetched.length, 1);
  assert.deepStrictEqual(w.posted.map((m) => m.type), ["problem", "problem", "problem"]); // only shown, not solved
});

test("a second instance reuses the rules graph", async () => {
  const w = worker();
  await w.ask({ region: "pr01", id: 1 });
  await w.ask({ region: "t101", id: 2 });
  assert.strictEqual(w.created.filter((f) => f.endsWith("state.onnx")).length, 1);
  assert.strictEqual(w.created.filter((f) => f.includes("optw_")).length, 2);
});

test("a file that failed is tried again by the next request, and the others are not loaded twice", async () => {
  const w = worker({ failModel: 1 });
  await w.ask({ region: "pr01", id: 1 });
  assert.strictEqual(w.posted[0].type, "error");
  assert.match(w.posted[0].error, /did not load/);
  await w.ask({ region: "pr01", id: 2 });
  assert.strictEqual(w.posted[1].type, "problem");
  assert.strictEqual(w.created.filter((f) => f.includes("optw_pr01")).length, 2);
  assert.strictEqual(w.created.filter((f) => f.endsWith("state.onnx")).length, 1);
});

test("an instance file that is missing is reported as such, not as a parsing error", async () => {
  const w = worker({ status: 404 });
  await w.ask({ region: "pr01", id: 1 });
  assert.strictEqual(w.posted[0].type, "error");
  assert.match(w.posted[0].error, /404/);
  w.setStatus(200);
  await w.ask({ region: "pr01", id: 2 });
  assert.strictEqual(w.posted[1].type, "problem");
});

test("a solve plans on the visitor's edited day, and a plain solve on the benchmark", async () => {
  const w = worker();
  const edit = { scores: { 1: 9 }, start: 10, end: null };
  await w.ask({ region: "pr01", id: 1, width: 16, edit });
  await w.ask({ region: "pr01", id: 2, width: null });
  assert.deepStrictEqual(w.decoded[0].problem.edited, edit);
  assert.strictEqual(w.decoded[0].width, 16);
  assert.strictEqual(w.decoded[1].problem.edited, undefined);
  assert.ok(w.decoded.every((d) => d.options.skipClosed), "closed places are skipped");
  assert.deepStrictEqual(w.posted.filter((m) => m.id === 1).map((m) => m.type), ["problem", "progress", "done"]);
});
