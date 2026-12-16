// The speed test's solves (speed.html): the demo's own solver, with and without skipping closed places.
importScripts("ort/ort.wasm.min.js", "tensors.js", "search.js", "optw.js", "pointer-network.js", "optw-pointer-network.js");
ort.env.wasm.wasmPaths = new URL("./ort/", location.href).href;
ort.env.wasm.numThreads = 1;

const PAUSE = 1500; // ms idle before the run that stands for a tap on "Solve"
const REPEATS = { greedy: 5, 16: 5, 32: 3, 64: 3, 128: 3 };
const KNOWN = { pr01: { greedy: 306, 128: 308 }, t101: { greedy: 397, 128: 399 } }; // the authors' scores

const create = (file) => ort.InferenceSession.create(`./models/${file}`, { executionProviders: ["wasm"] });
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

onmessage = async () => {
  try {
    postMessage({ type: "status", text: "Loading the files (about 18 MB on a first visit)" });
    const state = await create("state.onnx");
    for (const region of ["pr01", "t101"]) {
      const response = await fetch(`./models/problem_${region}.json`);
      if (!response.ok) throw new Error(`the instance file did not load (${response.status})`);
      const p = await response.json();
      const problem = { ...p, nodes: Float32Array.from(p.nodes), dist: Float32Array.from(p.dist) };
      const places = problem.nodes.length / 7;
      const network = await create(`optw_${region}.onnx`);
      let fewest; // the fewest places the network was sent in one solve
      const model = { run: (feeds) => {
        if (!feeds.first.data[0]) fewest = Math.min(fewest, feeds.mask.dims[1]);
        return network.run(feeds);
      } };

      const cases = [null, 16, 32, 64, 128].map((width) => ({ width, skips: [false, true] }));
      // The same setting against itself: what differs here is noise, not skipping.
      if (region === "t101") cases.push({ width: 16, skips: [false, false], control: true });

      for (const { width, skips, control = false } of cases) {
        const name = width ?? "greedy";
        postMessage({ type: "status", text: `Timing ${region}, ${width ? `${width} beams` : "greedy"}` });
        let first, same = true, applied = true;
        const solve = async (skipClosed) => {
          fewest = Infinity;
          const start = performance.now();
          const out = await optw.decode(ort, { state, model }, problem, width, {}, { skipClosed });
          const ms = performance.now() - start;
          const answer = JSON.stringify([out.score, out.route, out.sequences]);
          first ??= { answer, score: out.score };
          same &&= answer === first.answer;
          applied &&= skipClosed ? fewest < places : fewest === places;
          return ms;
        };
        const paused = [], runs = [[], []];
        for (const side of [0, 1]) {
          await sleep(PAUSE);
          paused.push(await solve(skips[side]));
        }
        // Back to back, taking turns at going first.
        for (let i = 0; i < REPEATS[name]; i++) {
          for (const side of i % 2 ? [1, 0] : [0, 1]) runs[side].push(await solve(skips[side]));
        }
        const known = KNOWN[region][name];
        postMessage({ type: "row", row: { region, width, control, paused, runs, score: first.score, same, applied,
          expected: known === undefined || first.score === known } });
      }
      await network.release();
    }
    postMessage({ type: "done" });
  } catch (e) {
    postMessage({ type: "error", text: String(e).slice(0, 300) });
  }
};
