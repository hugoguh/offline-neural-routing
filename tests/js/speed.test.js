// The speed test page (web-demo/speed.js and speed-worker.js), with stand-ins for ONNX Runtime and the solver.
// Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { median, summary, report, updatePending } = require("../../web-demo/speed.js");

const source = fs.readFileSync(path.join(__dirname, "..", "..", "web-demo", "speed-worker.js"), "utf8");
const PLACES = 4;

// decode: a solve that takes 10 ms of the fake clock with every place sent, and 5 ms when skipping.
async function run({ ignoresOption = false, changesAnswer = false } = {}) {
  const posted = [], solves = [];
  let clock = 0, released = 0;
  const context = {
    importScripts() {},
    location: { href: "https://someone.github.io/some-repo/speed-worker.js" },
    performance: { now: () => clock },
    setTimeout: (done) => done(),
    URL,
    postMessage: (message) => posted.push(message),
    ort: { env: { wasm: {} }, InferenceSession: { create: async () =>
      ({ run: async () => ({}), release: async () => released++ }) } },
    fetch: async () => ({ ok: true, json: async () => ({ nodes: Array(PLACES * 7).fill(0), dist: [] }) }),
    optw: { decode: async (_ort, sessions, _problem, width, _hooks, { skipClosed }) => {
      const skipped = skipClosed && !ignoresOption;
      await sessions.model.run({ first: { data: [0] }, mask: { dims: [1, skipped ? 2 : PLACES] } });
      clock += skipped ? 5 : 10;
      solves.push({ width, skipClosed });
      return { score: 306, route: [0], sequences: [[changesAnswer && skipClosed ? 1 : 0]] };
    } },
  };
  vm.runInNewContext(source, context);
  await context.onmessage({ data: "go" });
  return { posted, solves, released, rows: posted.filter((m) => m.type === "row").map((m) => m.row) };
}

test("every width of both regions is timed with skipping off and on, and one control with it off twice", async () => {
  const { posted, rows, released } = await run();
  assert.strictEqual(posted.at(-1).type, "done");
  assert.strictEqual(released, 2);
  assert.deepStrictEqual(rows.map((r) => `${r.region} ${r.width} ${r.control}`), [
    ...[null, 16, 32, 64, 128].map((w) => `pr01 ${w} false`),
    ...[null, 16, 32, 64, 128].map((w) => `t101 ${w} false`), "t101 16 true"]);
  for (const row of rows) {
    assert.strictEqual(row.runs[0].length, row.runs[1].length);
    assert.ok(row.same && row.applied);
    assert.strictEqual(summary(row).ratio, row.control ? 1 : 2);
  }
  // the stand-in always says 306, which is right only for pr01 greedy among the known scores
  assert.deepStrictEqual(rows.filter((r) => !r.expected).map((r) => `${r.region} ${r.width}`),
    ["pr01 128", "t101 null", "t101 128"]);
});

test("a switch that does nothing, or changes the answer, is reported", async () => {
  const ignored = (await run({ ignoresOption: true })).rows[0];
  assert.match(summary(ignored).check, /did not take effect/);
  const changed = (await run({ changesAnswer: true })).rows[0];
  assert.match(summary(changed).check, /routes differ/);
});

test("the text to copy has the device, the medians and every raw time", () => {
  const row = { region: "pr01", width: null, control: false, paused: [70, 50], runs: [[40, 44, 42], [30, 31, 29]],
    score: 306, same: true, applied: true, expected: true };
  const text = report({ device: "iPad mini 6", agent: "UA", cores: 6, relaxed: false, date: "2026-12-16" }, [row], false);
  assert.match(text, /NOT FINISHED/);
  assert.match(text, /Device: iPad mini 6/);
  assert.match(text, /pr01, greedy: off 42 ms, on 30 ms, 1\.40x, score 306/);
  assert.match(text, /on: after a pause 50; back to back 30 31 29/);
  assert.strictEqual(median([4, 1, 3, 2]), 2.5);
});

test("a version that is waiting stops the test, and no saved copy does not", async () => {
  const container = (registration) => ({ getRegistration: async () => registration });
  const update = async () => {};
  assert.strictEqual(await updatePending(undefined), false);
  assert.strictEqual(await updatePending(container(undefined)), false);
  assert.strictEqual(await updatePending(container({ update })), false);
  assert.strictEqual(await updatePending(container({ update, waiting: {} })), true);
  assert.strictEqual(await updatePending(container({ update: async () => { throw new Error("offline"); } })), false);
});

// The page itself, with stand-ins for the document, the worker and the screen lock.
function page() {
  const elements = {}, listeners = {}, locks = [];
  const element = () => ({ hidden: false, textContent: "", value: "", append() {}, appendChild: (e) => e,
    replaceChildren() {}, style: {}, scrollHeight: 300, focus() {},
    setSelectionRange(from, to) { this.selected = [from, to]; } });
  const $ = (id) => (elements[id] ??= element());
  const document = { hidden: false, getElementById: $, createElement: element,
    addEventListener: (type, listener) => (listeners[type] = listener) };
  let worker;
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "..", "..", "web-demo", "speed.js"), "utf8"), {
    document, Uint8Array, WebAssembly,
    navigator: { userAgent: "UA", wakeLock: { request: async () => {
      const lock = { released: false, release: async () => { lock.released = true; } };
      locks.push(lock);
      return lock;
    } } },
    Worker: class { constructor() { worker = this; } postMessage() {} terminate() {} },
  });
  const setHidden = (value) => { document.hidden = value; listeners.visibilitychange(); };
  return { $, locks, setHidden, send: (data) => worker.onmessage({ data }) };
}

const row = (width) => ({ region: "pr01", width, control: false, paused: [1, 1], runs: [[2], [1]], score: 1,
  same: true, applied: true, expected: true });

test("results appear only at the end, and only the rows timed while hidden are marked", async () => {
  const p = page();
  p.$("output").hidden = true;
  await p.$("run").onclick();
  p.send({ type: "row", row: row(16) });
  p.setHidden(true);
  p.setHidden(false);
  p.send({ type: "row", row: row(32) });
  p.send({ type: "row", row: row(64) });
  assert.strictEqual(p.$("output").hidden, true);
  p.send({ type: "done" });
  assert.strictEqual(p.$("output").hidden, false);
  const lines = p.$("result").value.split("\n").filter((line) => line.startsWith("pr01"));
  assert.deepStrictEqual(lines.map((line) => line.includes("hidden")), [false, true, false]);
});

test("a test that stops with an error still shows what it has", async () => {
  const p = page();
  p.$("output").hidden = true;
  await p.$("run").onclick();
  p.send({ type: "error", text: "no memory" });
  assert.strictEqual(p.$("output").hidden, false);
  assert.match(p.$("result").value, /NOT FINISHED/);
  assert.match(p.$("result").value, /Stopped by an error: no memory/);
});

test("the screen is kept on during the test, again after the page returns, and let go at the end", async () => {
  const p = page();
  await p.$("run").onclick();
  p.setHidden(true);
  p.setHidden(false);
  await new Promise((done) => setImmediate(done));
  assert.strictEqual(p.locks.length, 2);
  p.send({ type: "done" });
  assert.strictEqual(p.locks.at(-1).released, true);
});

test("without a clipboard, the whole text is selected and copied, and the box shows all of it", async () => {
  const p = page();
  await p.$("run").onclick();
  p.send({ type: "done" });
  assert.strictEqual(p.$("result").style.height, "304px");
  await p.$("copy").onclick(); // the stand-in navigator has no clipboard
  assert.deepStrictEqual([...p.$("result").selected], [0, p.$("result").value.length]);
  assert.strictEqual(p.$("copy").textContent, "Selected: now copy it");
});

test("a browser that will not say whether a copy is saved does not stop the test", async () => {
  assert.strictEqual(await updatePending({ getRegistration: async () => { throw new Error("refused"); } }), false);
});
