// The search alone, on a made-up problem small enough to enumerate. Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert");
const { search, topPairs } = require("../../js/search.js");
const { select } = require("../../js/tensors.js");

// Visit items, each at most once, within a budget; the last action ends. Sequences differ in length.
function toyProblem({ cost = [0, 4, 3, 2, 0], value = [0, 5, 4, 3, 0], budget = 7 } = {}) {
  const actions = cost.length;
  const END = actions - 1;
  const observe = (beams) => ({
    beams, // {used: Set, spent, sequence, over}
    open: beams.flatMap((b) =>
      cost.map((c, a) => Number(!b.over && a !== 0 && (a === END || (!b.used.includes(a) && b.spent + c <= budget))))),
  });
  return {
    actions,
    start: 0,
    reset: async () => {
      const observation = observe([{ used: [], spent: 0, sequence: [0], over: false }]);
      return { warmup: observation, observation };
    },
    step: async (observation, parents, chosen) => observe(parents.map((p, i) => {
      const b = observation.beams[p], a = chosen[i];
      return { used: [...b.used, a], spent: b.spent + cost[a], sequence: [...b.sequence, a], over: a === END };
    })),
    open: (o) => o.open,
    done: (o, b) => o.beams[b].over,
    keep: (o, rows) => observe(rows.map((r) => o.beams[r])),
    score: (sequence) => sequence.reduce((total, a) => total + value[a], 0),
  };
}

// Prefers low item numbers. Its memory is, per beam, the sequence it saw at the previous step, so each new sequence
// must extend the remembered one: it fails if the search hands a beam another beam's memory.
function toyModel(weights = [0, 8, 4, 2, 1]) {
  const actions = weights.length;
  return {
    start: async () => [null],
    forward: async (observation, memory) => {
      assert.strictEqual(memory.length, observation.beams.length);
      observation.beams.forEach((beam, b) => {
        if (memory[b] !== null) assert.strictEqual(beam.sequence.slice(0, -1).join(), memory[b], "another beam's memory");
      });
      const probabilities = [];
      observation.beams.forEach((beam, b) => {
        const open = observation.open.slice(b * actions, (b + 1) * actions);
        const total = weights.reduce((sum, w, a) => sum + w * open[a], 0);
        probabilities.push(...weights.map((w, a) => (w * open[a]) / total));
      });
      return { probabilities, memory: observation.beams.map((b) => b.sequence.join()) };
    },
    keep: (memory, rows) => rows.map((r) => memory[r]),
  };
}

const wired = (options) => ({ problem: toyProblem(options), model: toyModel() });

function enumerate(problem, observation) {
  const out = [];
  return (async function walk(o) {
    if (o.beams[0].over) return void out.push(o.beams[0].sequence);
    for (let a = 0; a < problem.actions; a++) if (o.open[a]) await walk(await problem.step(o, [0], [a]));
  })(observation).then(() => out);
}

test("a wide enough beam finds every sequence and the best score", async () => {
  const { problem, model } = wired();
  const all = await enumerate(toyProblem(), (await toyProblem().reset()).observation);

  const result = await search(problem, model, 100);

  assert.deepStrictEqual(result.sequences.map(String).sort(), all.map(String).sort());
  assert.strictEqual(result.score, Math.max(...all.map((s) => problem.score(s))));
  assert.ok(new Set(all.map((s) => s.length)).size > 1, "beams should finish at different steps");
});

test("the memory check catches a model that does not reorder its memory", async () => {
  const model = { ...toyModel(), keep: (memory, rows) => rows.map((_, i) => memory[i % memory.length]) };
  await assert.rejects(search(toyProblem(), model, 100), /another beam's memory/);
});

test("greedy follows the most probable action", async () => {
  const { problem, model } = wired();
  const result = await search(problem, model);
  assert.deepStrictEqual(result.sequence, [0, 1, 2, 4]);
  assert.strictEqual(result.score, 9);
});

test("a narrow beam keeps the most probable candidates, and beats greedy when greedy misleads", async () => {
  const options = { cost: [0, 4, 3, 3, 0], value: [0, 1, 5, 5, 0], budget: 6 };
  const greedy = wired(options), beam = wired(options);
  assert.strictEqual((await search(greedy.problem, greedy.model)).score, 1);
  assert.strictEqual((await search(beam.problem, beam.model, 3)).score, 10);
});

test("topPairs ranks by the summed log probability, skips closed actions and breaks ties by position", () => {
  const sums = [Math.log(0.5), Math.log(0.5)];
  const probabilities = [0.2, 0.4, 0.4, 0.4, 0.9, 0.1];
  const open = [1, 1, 1, 1, 0, 1];
  const picked = topPairs(probabilities, open, sums, 3, 3).map((c) => [c.beam, c.action]);
  assert.deepStrictEqual(picked, [[0, 1], [0, 2], [1, 0]]);
  assert.strictEqual(topPairs(probabilities, open, sums, 3, 100).length, 5);
});

// A beam search written the slow, obvious way: whole sequences and their probabilities, no memory, no tensors.
async function referenceBeam(problem, weights, width) {
  let beam = [{ observation: (await problem.reset()).observation, sum: 0 }];
  const finished = [];
  while (beam.length) {
    const children = [];
    beam.forEach(({ observation, sum }, b) => {
      const total = weights.reduce((t, w, a) => t + w * observation.open[a], 0);
      weights.forEach((w, a) => {
        if (observation.open[a]) children.push({ observation, b, a, sum: sum + Math.log(w / total) });
      });
    });
    children.sort((x, y) => y.sum - x.sum || x.b - y.b || x.a - y.a);
    const next = [];
    for (const { observation, a, sum } of children.slice(0, width)) {
      const after = await problem.step(observation, [0], [a]);
      if (after.beams[0].over) finished.push(after.beams[0].sequence);
      else next.push({ observation: after, sum });
    }
    beam = next;
  }
  return finished;
}

test("narrow beams keep the same sequences as the slow reference, as beams finish at different steps", async () => {
  let state = 7;
  const random = (n) => (state = (state * 48271) % 2147483647) % n; // fixed seed
  for (let trial = 0; trial < 40; trial++) {
    const cost = [0, ...Array.from({ length: 5 }, () => 1 + random(6)), 0];
    const weights = [0, ...Array.from({ length: 6 }, () => 1 + random(97))];
    const options = { cost, value: cost.map(() => random(9)), budget: 8 + random(8) };
    for (const width of [2, 3, 5, 9]) {
      const result = await search(toyProblem(options), toyModel(weights), width);
      const expected = await referenceBeam(toyProblem(options), weights, width);
      assert.deepStrictEqual(result.sequences, expected, `trial ${trial}, width ${width}`);
    }
  }
});

test("a problem that never finishes is stopped", async () => {
  const stuck = { actions: 2, start: 0, reset: async () => ({}), step: async () => ({}), open: () => [1, 1],
    done: () => false, keep: (o) => o, score: () => 0 };
  const model = { start: async () => null, forward: async () => ({ probabilities: [0.5, 0.5] }), keep: () => null };
  await assert.rejects(search(stuck, model, null, {}, 5), /did not end/);
});

test("select takes rows in the order asked, repeats included", () => {
  const ort = { Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } } };
  const tensor = new ort.Tensor("float32", Float32Array.of(1, 2, 3, 4, 5, 6), [3, 2]);
  const out = select(ort, tensor, [2, 0, 2]);
  assert.deepStrictEqual(Array.from(out.data), [5, 6, 1, 2, 5, 6]);
  assert.deepStrictEqual(out.dims, [3, 2]);
});
