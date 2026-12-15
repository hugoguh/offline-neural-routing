// Compare optw-pointer-network.js and the state graph, under ONNX Runtime Web, with traces recorded from PyTorch.
// Usage: node tests/js/node_check.js <folder written by tests/test_optw_js.py>. Prints one JSON report.
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");
const root = path.resolve(__dirname, "..", "..");
const ort = require(path.join(root, "third_party/ort/ort.wasm.min.js"));
const { decode } = require("../../js/optw-pointer-network.js");

ort.env.wasm.wasmPaths = pathToFileURL(path.join(root, "third_party/ort") + path.sep).href;
ort.env.wasm.numThreads = 1;

const folder = process.argv[2];
const read = (name) => JSON.parse(fs.readFileSync(path.join(folder, name)));
const readProblem = (name) => {
  const p = read(name);
  return { ...p, nodes: Float32Array.from(p.nodes), dist: Float32Array.from(p.dist) };
};
const load = (name) => ort.InferenceSession.create(new Uint8Array(fs.readFileSync(path.join(folder, name))));
const TYPES = { float32: Float32Array, int64: BigInt64Array, uint8: Uint8Array, bool: Uint8Array };
const MARGIN = 1e-4;

// Point 2: every recorded call of the official code, byte for byte.
async function checkState(state, region) {
  const calls = read(`${region}_calls.json`);
  const blob = fs.readFileSync(path.join(folder, `${region}_calls.bin`));
  const bytes = (t) => blob.subarray(t.offset, t.offset + t.length);
  const make = (t) => {
    const copy = new Uint8Array(bytes(t)); // aligned
    return new ort.Tensor(t.type, new TYPES[t.type](copy.buffer), t.shape);
  };
  let compared = 0;
  const differing = [];
  for (const [i, call] of calls.entries()) {
    const out = await state.run(Object.fromEntries(Object.entries(call.feeds).map(([k, t]) => [k, make(t)])));
    for (const [name, expected] of Object.entries(call.expected)) {
      let got = out[name];
      let data = Buffer.from(got.data.buffer, got.data.byteOffset, got.data.byteLength);
      if (call.rows) { // the official code updates only some rows of a batch
        const size = data.length / got.dims[0];
        data = Buffer.concat(call.rows.map((r) => data.subarray(r * size, (r + 1) * size)));
      }
      compared++;
      if (!data.equals(bytes(expected))) differing.push([i, name]);
    }
  }
  return { compared, differing: differing.slice(0, 5), count: differing.length };
}

// Controls: break one rule inside the loop.
function tamper(control, problem) {
  if (control === "open-lookahead") {
    return [problem, { state: (out) => ({ ...out,
      adj_mask: new ort.Tensor("uint8", new Uint8Array(out.adj_mask.data.length).fill(1), out.adj_mask.dims) }) }];
  }
  if (control === "no-return-limit") {
    const nodes = Float32Array.from(problem.nodes);
    nodes[6] = 1e9; // row 0 holds the limit the masks use
    return [{ ...problem, nodes }, {}];
  }
  if (control === "rebuilt-mask") {
    const count = problem.nodes.length / 7;
    return [problem, { state: (out, feeds, prefixes) => {
      // What the mask would be if it forgot every closure except visits.
      if (!feeds.advance.data[0]) return out;
      const mask = new Uint8Array(out.mask_out.data.length).fill(1);
      prefixes.forEach((seq, b) => seq.forEach((i) => { mask[b * count + i] = 0; }));
      return { ...out, mask_out: new ort.Tensor("uint8", mask, out.mask_out.dims) };
    } }];
  }
  return [problem, {}];
}

// Point 3, step by step: each step starts from PyTorch's beams and must keep the same candidates.
async function checkSteps(sessions, problem, trace, width, control) {
  const [broken, hooks] = tamper(control, problem);
  const swaps = [];
  const kept = []; // candidates kept at each step
  let steps = 0, reordered = 0, sumGap = 0;
  const choose = (k, chosen) => {
    const expected = trace.steps[k];
    if (!expected) throw new Error(`step ${k} is beyond the recorded run`);
    steps++;
    const key = (x) => `${x.beam}:${x.action}`;
    const wanted = new Set(expected.chosen.map(key));
    const got = new Set(chosen.map(key));
    kept.push(expected.chosen.length);
    // Not part of the pass line, reported: order within the kept set, and the running sums against PyTorch's.
    if (chosen.map(key).join() !== expected.chosen.map(key).join()) reordered++;
    const sums = new Map(expected.chosen.map((x) => [key(x), x.sum]));
    for (const x of chosen) {
      if (width !== null && sums.get(key(x)) != null) sumGap = Math.max(sumGap, Math.abs(x.sum - sums.get(key(x))));
    }
    const lowest = Math.min(...expected.chosen.map((x) => x.sum).filter((s) => s !== null));
    const extra = chosen.filter((x) => !wanted.has(key(x)));
    const missing = expected.chosen.filter((x) => !got.has(key(x)));
    for (const x of [...extra, ...missing]) {
      const score = expected.scores[x.beam * expected.nodes + x.action];
      swaps.push({ step: k, gap: score === null ? null : Math.abs(score - lowest) });
    }
    if (extra.length !== missing.length) swaps.push({ step: k, gap: null });
    return expected.chosen;
  };
  try {
    const out = await decode(ort, sessions, broken, width, { ...hooks, choose });
    const bad = swaps.filter((s) => s.gap === null || (width !== null && s.gap > MARGIN) || width === null);
    const same = JSON.stringify(out.sequences) === JSON.stringify(trace.sequences);
    const ok = steps === trace.steps.length && bad.length === 0 && swaps.length <= 4 && (same || swaps.length > 0);
    return { ok, steps, swaps: swaps.slice(0, 5), swapCount: swaps.length, sameSequences: same,
      reordered, maxSumGap: sumGap, kept };
  } catch (e) {
    return { ok: false, error: String(e).slice(0, 300) };
  }
}

async function main() {
  const report = { state: {}, steps: {}, free: {}, controls: {}, widths: {} };
  const sessions = { state: await load("state.onnx") };
  for (const region of ["pr01", "t101"]) {
    report.state[region] = await checkState(sessions.state, region);
    sessions.model = await load(`${region}.onnx`);
    const problem = readProblem(`${region}_problem.json`);
    for (const width of [16, 32, 64]) {
      const trace = read(`${region}-beam${width}_trace.json`);
      const out = await decode(ort, sessions, problem, width);
      report.widths[`${region}-beam${width}`] = { score: out.score, sameScore: out.score === trace.score,
        sameRoute: JSON.stringify(out.route) === JSON.stringify(trace.route),
        sameSequences: JSON.stringify(out.sequences) === JSON.stringify(trace.sequences) };
    }
    for (const [name, width] of [["greedy", null], ["beam", 128]]) {
      const key = `${region}-${name}`;
      const trace = read(`${key}_trace.json`);
      report.steps[key] = await checkSteps(sessions, problem, trace, width);
      const clocks = [];
      const free = await decode(ort, sessions, problem, width, { progress: (_, t) => clocks.push(t) });
      const known = clocks.filter((t) => t !== undefined);
      report.free[key] = { clockForward: known.every((t, i) => i === 0 || t >= known[i - 1]) && known.length > 0,
        score: free.score, route: free.route, sameRoute: JSON.stringify(free.route) === JSON.stringify(trace.route),
        sameSequences: JSON.stringify(free.sequences) === JSON.stringify(trace.sequences) };
      for (const control of ["open-lookahead", "no-return-limit", "rebuilt-mask"]) {
        report.controls[`${key} ${control}`] = await checkSteps(sessions, problem, trace, width, control);
      }
    }
  }
  console.log(JSON.stringify(report));
}

main().catch((e) => { console.error(e); process.exit(1); });
