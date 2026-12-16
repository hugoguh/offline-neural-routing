// Skipping closed places (js/models/pointer-network.js), with a stand-in for the network: what it is sent, and that
// each result returns to its beam and place. Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert");
const { pointerNetwork } = require("../../js/models/pointer-network.js");

const HIDDEN = 128;
const ort = { Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } } };
const floats = (dims, value) =>
  new ort.Tensor("float32", Float32Array.from({ length: dims.reduce((a, b) => a * b) }, (_, i) => value(i)), dims);

// 20 beams over 5 places, so two groups. Static holds the place's number and dynamic the beam's, so that the stand-in
// can say which beam and place each row is.
const BEAMS = 20, NODES = 5;
const openPlaces = (b) => [...Array(NODES).keys()].filter((i) => i <= (b * 7) % NODES);

function inputs() {
  const mask = new Uint8Array(BEAMS * NODES);
  for (let b = 0; b < BEAMS; b++) for (const i of openPlaces(b)) mask[b * NODES + i] = 1;
  const observation = {
    static: floats([NODES, 7], (k) => Math.floor(k / 7)),
    dynamic: floats([BEAMS, NODES, 8], (k) => Math.floor(k / (NODES * 8))),
    adjacency: new ort.Tensor("uint8", new Uint8Array(BEAMS * NODES * NODES).fill(1), [BEAMS, NODES, NODES]),
    mask: new ort.Tensor("uint8", mask, [BEAMS, NODES]),
    current: { data: new BigInt64Array(BEAMS) },
  };
  const memory = {
    h: floats([BEAMS, HIDDEN], (k) => Math.floor(k / HIDDEN)),
    c: floats([BEAMS, HIDDEN], (k) => -Math.floor(k / HIDDEN)),
    encoded: floats([BEAMS, NODES, HIDDEN], (k) => Math.floor(k / HIDDEN)),
  };
  return { observation, memory };
}

// Answers, per row, a number naming its beam and place: 1000 * (beam + 1) + place.
function standIn(calls) {
  return { run: async (feeds) => {
    calls.push(feeds);
    const [size, places] = feeds.mask.dims;
    const name = (at) => 1000 * (feeds.dynamic.data[at * 8] + 1) + feeds.static.data[at * 7];
    return {
      policy: floats([size, places], name),
      enc: floats([size, places, HIDDEN], (k) => name(Math.floor(k / HIDDEN))),
      h_out: feeds.h,
      c_out: feeds.c,
    };
  } };
}

test("only open places are sent, in groups of similar size, padded so that padding is inert", async () => {
  const calls = [], { observation, memory } = inputs();
  await pointerNetwork(ort, standIn(calls), {}, { skipClosed: true }).forward(observation, memory);

  assert.deepStrictEqual(calls.map((f) => f.mask.dims[0]), [16, 4]);
  const counts = [];
  for (const feeds of calls) {
    const [size, places] = feeds.mask.dims;
    for (let x = 0; x < size; x++) {
      const open = Array.from(feeds.mask.data.subarray(x * places, (x + 1) * places)).filter(Boolean).length;
      const beam = feeds.h.data[x * HIDDEN];
      assert.strictEqual(open, openPlaces(beam).length);
      counts.push(open);
      for (let k = 0; k < places; k++) {
        for (let l = 0; l < places; l++) {
          const expected = k < open && l < open ? 1 : Number(k === l);
          assert.strictEqual(feeds.adj_mask.data[(x * places + k) * places + l], expected, `row ${x}, ${k}, ${l}`);
        }
      }
    }
  }
  assert.deepStrictEqual(counts, [...counts].sort((a, b) => a - b));
});

test("each result returns to its beam and place, and closed places have probability 0", async () => {
  const { observation, memory } = inputs();
  const out = await pointerNetwork(ort, standIn([]), {}, { skipClosed: true }).forward(observation, memory);

  for (let b = 0; b < BEAMS; b++) {
    assert.strictEqual(out.memory.h.data[b * HIDDEN], b);
    assert.strictEqual(out.memory.c.data[b * HIDDEN], -b);
    for (let i = 0; i < NODES; i++) {
      const expected = openPlaces(b).includes(i) ? 1000 * (b + 1) + i : 0;
      assert.strictEqual(out.probabilities[b * NODES + i], expected, `beam ${b}, place ${i}`);
      assert.strictEqual(out.memory.encoded.data[(b * NODES + i) * HIDDEN + HIDDEN - 1], expected);
    }
  }
});
