// Edits to an instance: what changes, what is allowed, and that a random day is neither impossible nor cramped.
const test = require("node:test");
const assert = require("node:assert");
const { unedited, isEdited, limits, apply, check, random } = require("../../js/problems/optw-edit.js");

// Start, five places on a line (visits of 10, windows 0-1000, scores 1-5) and the start again. Day 0 to 1000.
const COLUMNS = 7;
function line(count = 5) {
  const rows = [[0, 0, 0, 0, 1000, 0, 1000]];
  for (let i = 1; i <= count; i++) rows.push([10 * i, 0, 10, 0, 1000, i, 1000]);
  rows.push(rows[0]);
  const n = rows.length, dist = new Float32Array(n * n);
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) dist[a * n + b] = Math.abs(rows[a][0] - rows[b][0]);
  return { nodes: Float32Array.from(rows.flat()), dist };
}
// An independent check of "enough places can be visited": a simple route, always to the place that can be finished
// soonest, using only the rules of the problem (open until the visit has begun; back at the start by the end).
function stopsOfASimpleRoute(p) {
  const n = p.nodes.length / COLUMNS, row = (i) => p.nodes.subarray(i * COLUMNS, (i + 1) * COLUMNS), last = n - 1;
  const dist = (a, b) => p.dist[a * n + b];
  let here = 0, time = row(0)[3], stops = 0;
  const left = new Set(Array.from({ length: n - 2 }, (_, k) => k + 1));
  for (;;) {
    let best = null;
    for (const j of left) {
      const [, , duration, open, close] = row(j);
      const begin = Math.max(time + dist(here, j), open), end = begin + duration;
      if (begin <= close && end + dist(j, last) <= row(0)[6] && (best === null || end < best.end)) best = { j, end };
    }
    if (best === null) return stops;
    left.delete(best.j); here = best.j; time = best.end; stops += 1;
  }
}
const seeded = (seed) => () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);

test("an edit changes the scores and the day, in the start rows and the latest-return column, and nothing else", () => {
  const base = line(), before = Float32Array.from(base.nodes);
  const edited = apply(base, { scores: { 2: 9 }, start: 100, end: 800 });
  assert.deepStrictEqual(base.nodes, before); // the original is untouched
  assert.strictEqual(edited.dist, base.dist);
  const changed = [];
  edited.nodes.forEach((v, k) => { if (v !== before[k]) changed.push([Math.floor(k / COLUMNS), k % COLUMNS, v]); });
  const last = 6;
  assert.deepStrictEqual(changed.sort((a, b) => a[0] - b[0] || a[1] - b[1]), [
    [0, 3, 100], [0, 4, 800], [0, 6, 800], [1, 6, 800], [2, 5, 9], [2, 6, 800], [3, 6, 800], [4, 6, 800], [5, 6, 800],
    [last, 3, 100], [last, 4, 800], [last, 6, 800],
  ]);
});

test("nothing is edited until something differs", () => {
  assert.ok(!isEdited(unedited()));
  assert.ok(isEdited({ ...unedited(), end: 900 }));
  assert.ok(isEdited({ ...unedited(), scores: { 1: 3 } }));
});

test("the limits follow the authors' sampler: a sixth of the day around the benchmark's hours", () => {
  const lim = limits(line()); // day 1000: margin 166, start from -166 to 624, end up to 1165
  assert.deepStrictEqual([lim.margin, lim.startMin, lim.startMax, lim.endMax, lim.top], [166, -166, 624, 1165, 5]);
  assert.strictEqual(lim.endMin(0), 500); // at least half a day
  assert.strictEqual(lim.endMin(600), 766); // and a sixth of a day after the start
});

test("a day with no place within reach is impossible, one with few is cramped", () => {
  const base = line(30);
  assert.ok(check(base).ok);
  const late = apply(base, { scores: {}, start: 995, end: 1000 });
  assert.deepStrictEqual([check(late).ok, check(late).reachable, check(late).stops], [false, 0, 0]);
  const short = apply(base, { scores: {}, start: 0, end: 60 }); // only the nearest places fit
  assert.ok(!check(short).ok && check(short).reachable === 2, check(short));
});

test("random days stay within the limits, differ, and pass the check", () => {
  const base = line(30), lim = limits(base), rand = seeded(1), seen = new Set();
  for (let k = 0; k < 200; k++) {
    const day = random(base, rand);
    assert.ok(day, "a day was found");
    const { edit } = day;
    assert.ok(edit.start >= lim.startMin && edit.start <= lim.startMax, edit.start);
    assert.ok(edit.end >= lim.endMin(edit.start) && edit.end <= lim.endMax, edit.end);
    for (const score of Object.values(edit.scores)) assert.ok(Number.isInteger(score) && score >= 1 && score <= lim.top);
    assert.strictEqual(Object.keys(edit.scores).length, 30);
    assert.ok(stopsOfASimpleRoute(apply(base, edit)) >= 8, "a simple route visits at least 8 places");
    seen.add(`${edit.start}:${edit.end}`);
  }
  assert.ok(seen.size > 100);
});

test("when no day passes, random says so", () => {
  const far = line(30);
  for (let i = 1; i <= 30; i++) far.nodes[i * COLUMNS + 4] = 5; // every place closes at 5: none can be visited
  assert.strictEqual(random(far, seeded(2)), null);
});

test("changing only the start, or only the end, leaves the other as it was", () => {
  const base = line(), edited = (edit) => apply(base, { scores: {}, start: null, end: null, ...edit });
  const start = edited({ start: 100 }), end = edited({ end: 800 });
  const row = (p, i) => Array.from(p.nodes.subarray(i * COLUMNS, (i + 1) * COLUMNS));
  assert.deepStrictEqual([row(start, 0)[3], row(start, 0)[4], row(start, 0)[6], row(start, 3)[6]], [100, 1000, 1000, 1000]);
  assert.deepStrictEqual([row(end, 0)[3], row(end, 0)[4], row(end, 0)[6], row(end, 3)[6]], [0, 800, 800, 800]);
  assert.deepStrictEqual(edited({}).nodes, base.nodes); // nothing asked, nothing changed
});

test("random days with scores that grow with the visit's duration stay within the scores allowed", () => {
  const base = line(30);
  for (let i = 1; i <= 30; i++) base.nodes[i * COLUMNS + 2] = 5 + (i % 7) * 6; // visits of different lengths
  const lim = limits(base), rand = seeded(3), byDuration = [];
  for (let k = 0; k < 100; k++) {
    const day = random(base, rand, "duration");
    assert.ok(day);
    for (const score of Object.values(day.edit.scores)) assert.ok(Number.isInteger(score) && score >= 1 && score <= lim.top);
    byDuration.push(day.edit.scores);
  }
  // longer visits score higher on average, which uniform scores would not show
  const mean = (d) => byDuration.reduce((sum, scores) => sum + Object.entries(scores).filter(([i]) => base.nodes[i * COLUMNS + 2] === d).reduce((a, [, v]) => a + v, 0) / 4, 0) / 100;
  assert.ok(mean(41) > mean(5) + 3, [mean(5), mean(41)]);
});
