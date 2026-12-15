const $ = (id) => document.getElementById(id);
const COLUMNS = 7;
const SCORES = { pr01: "uniform", t101: "duration" }; // how the model's training drew scores
let worker = null;
let job = 0; // messages from earlier requests are ignored
let solving = false;
let base = null; // the benchmark instance, as the worker loaded it
let problem = null; // what is on screen and is solved: the benchmark with the visitor's changes
let edit = optwEdit.unedited();
let limits = null;
let loadFailed = false; // the instance could not be loaded
let route = null;
let previous = null; // the route from before an edit, shown faded as a reference: {problem, route, tiles}
let selected = null;
let saved = false; // every file is on this device

const set = (id, text) => { $(id).textContent = text; };
const esc = (v) => Number(v).toFixed(0);
const width = () => Number($("search").value) || null; // beams; null for greedy
const seconds = (ms) => (ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(1)} s`);

function startWorker() {
  worker?.terminate();
  job += 1; // anything still queued from the old worker is ignored
  worker = new Worker("worker.js");
  worker.onmessage = ({ data }) => { if (data.id === job) receive(data); };
  worker.onerror = (e) => { // a file of the worker itself did not load
    finish();
    if (!problem) { loadFailed = true; draw(); }
    set("status", `Failed: ${e.message || "a file of the page did not load"}. Pick the instance again, or reload the page, to try again.`);
  };
}

function ask(message) {
  job += 1;
  worker.postMessage({ ...message, id: job });
}

function clearResult(redraw = true, fade = false) {
  // Keep the chart's height until the next result, so that the page does not shrink and scroll under the finger
  // that is dragging a slider.
  if (route) $("day").style.minHeight = `${$("day").offsetHeight}px`;
  const tiles = ["score", "visited", "total", "per-step"];
  if (fade && route) previous = { problem, route, tiles: tiles.map((id) => $(id).textContent) };
  else if (!fade) previous = null;
  route = null;
  selected = null;
  tiles.forEach((id, k) => set(id, previous ? previous.tiles[k] : "–"));
  $("tiles").classList.toggle("stale", !!previous);
  if (redraw) { showEdit(); draw(); }
}

function finish() {
  solving = false;
  $("bar").hidden = true;
  set("solve", "Solve");
  set("solve-again", "Solve");
}

function show() {
  if (solving || loadFailed) startWorker(); // a running solve cannot be interrupted from outside, and a worker that failed to start stays failed
  finish();
  base = problem = limits = null;
  loadFailed = false;
  edit = optwEdit.unedited();
  clearResult();
  $("day").style.minHeight = ""; // a new instance: its own height
  showEdit();
  set("status", "Loading the instance and its model...");
  ask({ region: $("region").value });
}

function solve() {
  if (!problem) return; // still loading the instance
  if (solving) { startWorker(); finish(); set("status", "Stopped."); drawDay(); return; }
  clearResult(); // also unselects the place
  solving = true;
  $("bar").value = 0;
  $("bar").hidden = false;
  set("solve", "Stop");
  set("solve-again", "Stop");
  drawDay();
  set("status", "Loading the model...");
  ask({ region: $("region").value, width: width(), edit: optwEdit.isEdited(edit) ? edit : undefined });
}

function receive(message) {
  if (message.type === "problem") {
    base = message;
    if (!saving) { saving = true; setTimeout(saveForOffline, 0); }
    limits = optwEdit.limits(base);
    problem = optwEdit.apply(base, edit);
    if (!solving) set("status", "");
    showEdit();
    draw();
  } else if (message.type === "progress") {
    $("bar").value = message.fraction;
    set("status", `Solving: ${Math.floor(100 * message.fraction)}% of the day planned`);
  } else if (message.type === "error") {
    finish();
    if (!saving) { saving = true; setTimeout(saveForOffline, 0); } // the files may still be kept for later
    if (!problem) { loadFailed = true; draw(); }
    else drawDay(); // no more "Planning..."
    set("status", `Failed: ${message.error}.${problem ? "" : " Pick the instance again, or reload the page, to try again."}`);
  } else {
    finish();
    previous = null;
    $("tiles").classList.remove("stale");
    route = message.route;
    showEdit(); // the note no longer asks for a Solve
    const count = problem.nodes.length / COLUMNS;
    set("score", message.score);
    set("visited", `${route.length - 2} of ${count - 2}`);
    set("total", seconds(message.totalMs));
    set("per-step", seconds(message.totalMs / message.steps));
    const how = width() ? `Beam search, ${width()} beams` : "Greedy search";
    set("status", `${how}: done in ${message.steps} steps (model loading: ${seconds(message.loadMs)}).`);
    if (route.length === 2) set("status", "No place can be visited in this day: change the start or the end.");
    $("day").style.minHeight = "";
    draw();
    $("route-line").classList.add("draw"); // once per solve: taps redraw without it
    $("day").querySelector("svg").classList.add("draw");
  }
}

function draw() {
  drawMap();
  drawDay();
  drawCard();
}

function drawMap() {
  const svg = $("map");
  if (!problem) { // nothing to draw yet: say why
    const box = svg.getBoundingClientRect();
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    svg.innerHTML = `<text x="${box.width / 2}" y="${box.height / 2}" text-anchor="middle" font-size="15" style="fill:var(--muted)">${loadFailed ? "The instance could not be loaded." : "Loading the instance and its model..."}</text>`;
    return;
  }
  const count = problem.nodes.length / COLUMNS;
  const xs = Array.from({ length: count }, (_, i) => problem.nodes[i * COLUMNS]);
  const ys = Array.from({ length: count }, (_, i) => problem.nodes[i * COLUMNS + 1]);
  const box = svg.getBoundingClientRect();
  const w = box.width, h = box.height, pad = 18;
  const minX = Math.min(...xs), minY = Math.min(...ys);
  const spanX = Math.max(...xs) - minX, spanY = Math.max(...ys) - minY;
  const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
  const ox = (w - scale * spanX) / 2, oy = (h - scale * spanY) / 2;
  const at = (i) => [ox + scale * (xs[i] - minX), h - oy - scale * (ys[i] - minY)];
  // A dot's area follows its score.
  const scores = Array.from({ length: count }, (_, i) => problem.nodes[i * COLUMNS + 5]);
  const top = Math.max(...scores);
  const size = (i) => Math.sqrt(scores[i] / top);
  const zoom = Math.min(Math.max(w / 600, 0.65), 1); // smaller marks on a narrow screen
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const parts = [];
  const order = new Map(route ? route.slice(1, -1).map((node, k) => [node, k + 1]) : []);
  if (route) {
    const line = route.map((i) => at(i).join(",")).join(" ");
    parts.push(`<polyline points="${line}" fill="none" style="stroke:var(--bg)" stroke-width="6" stroke-linejoin="round"/>`,
      `<polyline id="route-line" pathLength="1" points="${line}" fill="none" style="stroke:var(--route)" stroke-width="2.5" stroke-linejoin="round"/>`);
    route.slice(1).forEach((b, k) => {
      const [x1, y1] = at(route[k]), [x2, y2] = at(b);
      if (Math.hypot(x2 - x1, y2 - y1) < 30) return;
      const angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
      parts.push(`<path d="M-5,-5L5,0L-5,5z" style="fill:var(--route)" transform="translate(${(x1 + x2) / 2},${(y1 + y2) / 2}) rotate(${angle})"/>`);
    });
  }
  if (!route && previous) {
    parts.push(`<polyline points="${previous.route.map((i) => at(i).join(",")).join(" ")}" fill="none" style="stroke:var(--muted)" stroke-width="2" stroke-dasharray="5 4" stroke-linejoin="round" opacity="0.6"/>`);
  }
  // Unvisited first, so that they never cover a visited stop's number.
  for (let i = 1; i < count - 1; i++) {
    if (order.has(i)) continue;
    const [x, y] = at(i);
    parts.push(`<g data-node="${i}"><circle cx="${x}" cy="${y}" r="12" fill="transparent"/><circle cx="${x}" cy="${y}" r="${zoom * (2.5 + 5.5 * size(i))}" style="fill:var(--dot);stroke:var(--bg)" stroke-width="1.5"/></g>`);
  }
  if (!route && previous) {
    for (const node of previous.route.slice(1, -1)) {
      const [x, y] = at(node);
      parts.push(`<circle cx="${x}" cy="${y}" r="8" fill="none" style="stroke:var(--muted)" stroke-width="1.5" opacity="0.7"/>`);
    }
  }
  for (const [node, position] of order) {
    const [x, y] = at(node);
    parts.push(`<g data-node="${node}"><circle cx="${x}" cy="${y}" r="12" fill="transparent"/><circle cx="${x}" cy="${y}" r="${zoom * (8.5 + 4 * size(node))}" style="fill:var(--route);stroke:var(--bg)" stroke-width="2"/><text x="${x}" y="${y + 3.5}" text-anchor="middle" font-size="${zoom * 10}" fill="#fff">${position}</text></g>`);
  }
  if (selected !== null) {
    const [x, y] = at(selected);
    parts.push(`<circle cx="${x}" cy="${y}" r="15" fill="none" style="stroke:var(--ink)" stroke-width="2"/>`);
  }
  const [sx, sy] = at(0);
  parts.push(`<rect x="${sx - 9}" y="${sy - 9}" width="18" height="18" style="fill:var(--ink);stroke:var(--bg)" stroke-width="2"/><text x="${sx}" y="${sy + 3.5}" text-anchor="middle" font-size="10" style="fill:var(--bg)">S</text>`);
  svg.innerHTML = parts.join("");
}

function drawDay() {
  const day = $("day");
  const view = route ? { p: problem, r: route } : previous ? { p: previous.problem, r: previous.route, stale: true } : null;
  day.classList.toggle("stale", !!view?.stale);
  if (!view) { day.innerHTML = problem ? `<p class="muted">${solving ? "Planning..." : "Press Solve to plan a route."}</p>` : ""; return; } // nothing to plan while the instance loads
  const { p, r, stale } = view;
  const visits = routes.schedule(p, r).slice(0, -1);
  // While the old route is shown, the day being edited (problem) is marked on this chart's own axis, which then
  // reaches as far as either day does.
  const [newStart, newEnd] = stale ? [problem.nodes[3], problem.nodes[6]] : [p.nodes[3], p.nodes[6]];
  const startMoved = stale && newStart !== p.nodes[3], endMoved = stale && newEnd !== p.nodes[6];
  const moved = startMoved || endMoved;
  const start = startMoved ? Math.min(p.nodes[3], newStart) : p.nodes[3];
  const end = Math.max(routes.dayEnd(p), ...visits.map((v) => v.leave), endMoved ? newEnd : 0);
  const top = moved ? 16 : 0; // room for the labels of the new start and end
  const w = day.clientWidth || 600, row = 18, left = 30, right = 14;
  // Opening hours can run past the day's limits: clip them to the day.
  const x = (t) => left + ((w - left - right) * (Math.min(Math.max(t, start), end) - start)) / (end - start);
  const h = row * visits.length + 20 + top;
  const parts = [`<svg viewBox="0 0 ${w} ${h}" height="${h}">`];
  for (let k = 0; k <= 4; k++) {
    const t = start + ((end - start) * k) / 4;
    parts.push(`<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${h - 16}" style="stroke:var(--line)"/><text x="${x(t)}" y="${h - 3}" text-anchor="middle" font-size="11" style="fill:var(--muted)">${esc(t)}</text>`);
  }
  // How far along the route line each stop is, from 0 to 1: its bar appears when the line gets there.
  const xy = r.map((i) => [p.nodes[i * COLUMNS], p.nodes[i * COLUMNS + 1]]);
  let length = 0;
  const along = xy.slice(1).map(([px, py], k) => (length += Math.hypot(px - xy[k][0], py - xy[k][1])));
  visits.forEach((v, k) => {
    const y = k * row + 2 + top;
    const at = (1.6 * along[k]) / length || 0; // visits[k] is the stop r[k + 1]
    parts.push(`<g ${stale ? "" : `data-node="${v.node}"`} style="--at:${at}s"><rect x="0" y="${y - 2}" width="${w}" height="${row}" style="fill:${!stale && v.node === selected ? "var(--mark)" : "transparent"}"/>`,
      `<text x="${left - 8}" y="${y + 10}" text-anchor="end" font-size="11" style="fill:var(--muted)">${k + 1}</text>`,
      `<rect x="${x(v.open)}" y="${y}" width="${Math.max(x(v.close) - x(v.open), 2)}" height="12" rx="3" style="fill:var(--window)"/>`,
      `<rect x="${x(v.begin)}" y="${y + 2}" width="${Math.max(x(v.leave) - x(v.begin), 3)}" height="8" rx="2" style="fill:var(--route)"/></g>`);
  });
  if (moved) { // the hours outside the new day are shaded, its start and end marked
    const shade = (from, to) => `<rect x="${x(from)}" y="${top}" width="${x(to) - x(from)}" height="${h - top - 16}" style="fill:var(--muted)" opacity="0.25"/>`;
    if (startMoved && newStart > start) parts.push(shade(start, newStart));
    if (endMoved && newEnd < end) parts.push(shade(newEnd, end));
    const mark = (t, anchor, text) => `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 3}" y2="${h - 16}" style="stroke:var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/><text x="${x(t) + (anchor === "start" ? 3 : -3)}" y="11" text-anchor="${anchor}" font-size="11" style="fill:var(--ink)">${text} ${esc(t)}</text>`;
    if (startMoved) parts.push(mark(newStart, "start", "new start"));
    if (endMoved) parts.push(mark(newEnd, "end", "new end"));
  }
  day.innerHTML = (stale ? `<p class="muted">Before your change:</p>` : "") + parts.join("") + "</svg>";
}

function drawCard() {
  if (!problem || selected === null) { set("card", route ? "Tap a stop for its details." : ""); return; }
  const [, , duration, open, close, score] = problem.nodes.subarray(selected * COLUMNS, (selected + 1) * COLUMNS);
  const position = route ? route.indexOf(selected) : -1;
  const benchmark = base.nodes[selected * COLUMNS + 5];
  const was = benchmark === score ? "" : ` (benchmark ${esc(benchmark)})`;
  let text = `${position > 0 ? `Stop ${position}` : "Not visited"} · score ${esc(score)}${was} · window ${esc(open)}–${esc(close)}`;
  if (position > 0) {
    const v = routes.schedule(problem, route)[position - 1];
    text += ` · arrive ${esc(v.arrive)}, start ${esc(v.begin)}, leave ${esc(v.leave)}`;
  } else {
    text += ` · visit takes ${esc(duration)}`;
  }
  set("card", text);
}

// Night mode: the system's setting until the button is used; the choice is then remembered.
const stored = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
const night = matchMedia("(prefers-color-scheme: dark)");
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  set("theme", theme === "dark" ? "Day" : "Night");
  $("theme").setAttribute("aria-label", theme === "dark" ? "Day mode" : "Night mode");
}
applyTheme(stored() ?? (night.matches ? "dark" : "light"));
night.addEventListener("change", (e) => { if (!stored()) applyTheme(e.matches ? "dark" : "light"); });
$("theme").onclick = () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", theme); } catch { /* not remembered */ }
  applyTheme(theme);
};

// Keep a copy of every file for use without a connection. Browsers allow it only over HTTPS or from this computer.
function saveForOffline() {
  const failed = (why) => set("offline", `Not saved for offline use: ${why}.`);
  if (!("serviceWorker" in navigator)) return failed("that needs HTTPS");
  set("offline", "Saving for offline use...");
  navigator.serviceWorker.register("sw.js").then((registration) => {
    const worker = registration.installing;
    worker?.addEventListener("statechange", () => {
      if (worker.state === "redundant" && !registration.active) failed("a file could not be stored");
    });
  }).catch((e) => failed(e.message));
  navigator.serviceWorker.ready.then(() => { saved = true; showConnection(); });
}
let saving = false; // started once, when the first instance is on screen, so that it does not compete with its files

$("search").onchange = () => { // the result on screen belongs to the previous choice
  if (solving) { startWorker(); finish(); }
  clearResult();
  set("status", "");
  if (!problem) show();
};
for (const id of ["map", "day"]) {
  $(id).addEventListener("click", (e) => {
    const target = e.target.closest("[data-node]");
    if (!target) return;
    selected = Number(target.dataset.node);
    showEdit();
    draw();
  });
}
// onLine false means no network for sure; true only means the device is on some network
function showConnection() {
  set("connection", navigator.onLine ? "Online" : "Offline");
  $("connection").classList.toggle("off", !navigator.onLine);
  if (saved) set("offline", navigator.onLine ? "Saved on this device. Try airplane mode: planning still works."
    : "No connection needed.");
}
addEventListener("online", showConnection);
addEventListener("offline", showConnection);
showConnection();

// Changing the scores or the day. The model was trained on such changes (js/problems/optw-edit.js).
let queued = false;
// drag: a slider sends many changes; draw once per frame, the last one. Buttons draw at once.
function changed(drag = false) { // the route on screen no longer fits
  if (solving) { startWorker(); finish(); }
  const keep = selected;
  clearResult(false, true); // before the problem changes: the route on screen is kept, faded
  problem = optwEdit.apply(base, edit);
  selected = keep;
  set("status", previous ? "Faded: the route from before your change. Press Solve to plan again." : "");
  if (!drag) { showEdit(); draw(); return; }
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; showEdit(); draw(); });
}

// Set only what differs: rewriting a slider's value or range during a drag can interrupt the drag on some browsers.
function put(element, values) {
  for (const [name, value] of Object.entries(values)) if (Number(element[name]) !== value) element[name] = value;
}

function showEdit() {
  const ready = !!limits;
  for (const id of ["start", "end", "random", "score-input", "solve", "solve-again"]) $(id).disabled = !ready; // all need the instance
  const open = ready && selected !== null && selected >= 1 && selected <= problem.nodes.length / COLUMNS - 2;
  $("score-edit").hidden = !open;
  $("reset").hidden = !optwEdit.isEdited(edit);
  if (!ready) { set("edit-note", ""); return; }
  const start = edit.start ?? base.nodes[3], end = edit.end ?? base.nodes[6];
  put($("start"), { min: limits.startMin, max: limits.startMax, value: start });
  put($("end"), { min: limits.endMin(start), max: limits.endMax, value: end });
  set("start-value", esc(start));
  set("end-value", esc(end));
  if (open) {
    put($("score-input"), { max: limits.top, value: problem.nodes[selected * COLUMNS + 5] });
    set("score-value", esc(problem.nodes[selected * COLUMNS + 5]));
  }
  drawBand(start, end);
  const scores = Object.keys(edit.scores).length;
  const changed = [scores ? `${scores} score${scores === 1 ? "" : "s"}` : "", edit.start !== null ? "the start" : "", edit.end !== null ? "the end" : ""].filter(Boolean);
  set("edit-note", optwEdit.isEdited(edit) ? `Changed: ${changed.join(", ")}.${route ? "" : " Press Solve."}` : "");
}

// The hours that can be picked, on one axis: where the start can be, where the end can be, and the day chosen
// (dashed: the benchmark's own day).
function drawBand(start, end) {
  const svg = $("band"), w = svg.clientWidth || 300, left = 40, right = 8;
  const low = limits.startMin, high = limits.endMax;
  const x = (t) => left + ((w - left - right) * (t - low)) / (high - low);
  const span = (a, b) => `x="${x(a)}" width="${Math.max(x(b) - x(a), 2)}"`;
  const label = (y, text) => `<text x="${left - 6}" y="${y + 8}" text-anchor="end" font-size="11" style="fill:var(--muted)">${text}</text>`;
  const tick = (t, anchor) => `<text x="${x(t)}" y="70" text-anchor="${anchor}" font-size="11" style="fill:var(--muted)">${esc(t)}</text>`;
  svg.setAttribute("viewBox", `0 0 ${w} 74`);
  svg.innerHTML = [
    label(4, "start"), `<rect ${span(limits.startMin, limits.startMax)} y="4" height="10" rx="3" style="fill:var(--window)"/>`,
    label(22, "end"), `<rect ${span(limits.endMin(start), limits.endMax)} y="22" height="10" rx="3" style="fill:var(--window)"/>`,
    label(42, "day"), `<rect ${span(base.nodes[3], base.nodes[6])} y="42" height="10" rx="3" fill="none" style="stroke:var(--muted)" stroke-dasharray="3 2"/>`,
    `<rect ${span(start, end)} y="42" height="10" rx="3" style="fill:var(--route)"/>`,
    tick(low, "start"), tick(high, "end"),
  ].join("");
}
$("edit").addEventListener("toggle", () => { if (limits) showEdit(); }); // it has no width while closed

$("start").oninput = () => {
  const value = Number($("start").value);
  edit.start = value === base.nodes[3] ? null : value;
  const low = limits.endMin(value); // a day is at least a few hours long
  if ((edit.end ?? base.nodes[6]) < low) edit.end = low;
  changed(true);
};
$("end").oninput = () => {
  const value = Number($("end").value);
  edit.end = value === base.nodes[6] ? null : value;
  changed(true);
};
$("score-input").oninput = () => {
  if (selected === null) return; // the slider is hidden then
  const value = Number($("score-input").value);
  if (value === base.nodes[selected * COLUMNS + 5]) delete edit.scores[selected]; else edit.scores[selected] = value;
  changed(true);
};
$("random").onclick = () => {
  const day = optwEdit.random(base, Math.random, SCORES[$("region").value]);
  if (!day) { set("edit-note", "No good random day was found: try again."); return; }
  edit = day.edit;
  selected = null; // a new day: no place stays selected
  changed();
  set("edit-note", `Random day: ${day.reachable} of ${problem.nodes.length / COLUMNS - 2} places can be reached. Press Solve.`);
};
$("reset").onclick = () => { edit = optwEdit.unedited(); selected = null; changed(); set("status", "Back to the benchmark."); };
$("region").onchange = show;
$("solve").onclick = solve;
$("solve-again").onclick = solve; // the same button, beside the edit controls, so that nobody has to scroll up
addEventListener("resize", () => { draw(); if (limits) showEdit(); });
startWorker();
show();
