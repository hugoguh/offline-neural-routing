// The speed test page (speed.html): runs speed-worker.js, shows the times and makes the text to send back.
// Nothing is sent from here. scripts/build_site.py writes the site's version in place of the word below.
(function (root) {
  const VERSION = "38c9ebd59a0c";

  const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b), mid = sorted.length >> 1;
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  };
  const time = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`);
  const name = (row) => `${row.region}, ${row.width ? `${row.width} beams` : "greedy"}${row.control ? " (control)" : ""}`;
  const labels = (row) => (row.control ? ["off", "off again"] : ["off", "on"]);

  /** What to show for one row: both medians, their ratio, and anything wrong with it. */
  function summary(row) {
    const [a, b] = row.runs.map(median);
    const problems = [];
    if (!row.same) problems.push("the routes differ");
    if (!row.expected) problems.push("unexpected score");
    if (!row.applied) problems.push("skipping did not take effect as set");
    if (row.hidden) problems.push("page was hidden, times unreliable");
    return { name: name(row), a, b, ratio: a / b, check: problems.join(", ") || `score ${row.score}` };
  }

  /** The text to copy. info: {device, agent, cores, relaxed, date, error}. */
  function report(info, rows, finished) {
    const lines = [
      `Speed test, version ${VERSION}, ${info.date}${finished ? "" : " (NOT FINISHED)"}`,
      `Device: ${info.device || "unknown"}`, `Browser: ${info.agent}`,
      `Cores: ${info.cores ?? "unknown"}, relaxed SIMD: ${info.relaxed ? "yes" : "no"}`,
    ];
    if (info.error) lines.push(`Stopped by an error: ${info.error}`);
    for (const row of rows) {
      const s = summary(row), [a, b] = labels(row);
      lines.push("", `${s.name}: ${a} ${time(s.a)}, ${b} ${time(s.b)}, ${s.ratio.toFixed(2)}x, ${s.check}`);
      [a, b].forEach((label, side) => {
        lines.push(`  ${label}: after a pause ${Math.round(row.paused[side])}; back to back ` +
          `${row.runs[side].map(Math.round).join(" ")}`);
      });
    }
    return lines.join("\n");
  }

  // A downloaded but waiting version means this page may mix old stored files with new ones.
  async function updatePending(container) {
    // Some browsers refuse the question, for example with storage turned off: then there is no saved copy to mix with.
    const registration = await container?.getRegistration().catch(() => undefined);
    if (!registration) return false;
    await registration.update().catch(() => {}); // offline: the stored copy is all there is
    return Boolean(registration.installing || registration.waiting);
  }

  function start() {
    const $ = (id) => document.getElementById(id);
    // A tiny module with one relaxed multiply-add: does this browser accept it?
    const relaxed = WebAssembly.validate(Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0,
      10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11));
    const rows = [];
    let info, finished = false;
    let running = false, hidden = false; // hidden: at any time since the last row arrived
    let lock = null; // keeps the screen on; browsers offer it over HTTPS only

    const keepAwake = async () => {
      try {
        lock = await navigator.wakeLock?.request("screen");
        if (!running) release(); // the test ended while we were asking
      } catch { /* refused, for example on low battery: the page asks for the screen to stay on */ }
    };
    const release = () => {
      lock?.release().catch(() => {});
      lock = null;
    };

    // The box grows to show all of its text, so that there is nothing to scroll inside it.
    const show = () => {
      const box = $("result");
      box.value = report({ ...info, device: $("device").value }, rows, finished);
      box.style.height = "auto";
      box.style.height = `${box.scrollHeight + 4}px`;
    };
    const stop = (text, worker) => {
      worker?.terminate();
      running = false;
      release();
      $("status").textContent = text;
      $("run").disabled = false;
    };
    document.addEventListener("visibilitychange", () => {
      hidden ||= document.hidden;
      if (!document.hidden && running) keepAwake(); // the lock is dropped when the page is hidden
    });
    $("version").textContent = VERSION;
    $("device").oninput = () => { if (info) show(); };

    $("run").onclick = async () => {
      $("run").disabled = true;
      if (await updatePending(navigator.serviceWorker)) {
        return stop("A newer version is waiting. Close every tab and Home Screen copy of this site, then open this page again.");
      }
      rows.length = 0;
      finished = false;
      hidden = document.hidden;
      running = true;
      keepAwake();
      info = { agent: navigator.userAgent, cores: navigator.hardwareConcurrency, relaxed,
        date: new Date().toISOString().slice(0, 10) };
      $("rows").replaceChildren();
      $("output").hidden = true;
      const worker = new Worker("speed-worker.js");
      const end = () => {
        $("output").hidden = false;
        $("copy").textContent = "Copy results";
        show();
      };
      const fail = (text) => {
        info.error = text;
        stop(`The test stopped: ${text}`, worker);
        end();
      };
      worker.onerror = (e) => fail(e.message || "the worker did not start");
      worker.onmessage = ({ data }) => {
        if (data.type === "status") $("status").textContent = data.text;
        if (data.type === "error") fail(data.text);
        if (data.type === "row") {
          const row = { ...data.row, hidden };
          hidden = document.hidden;
          rows.push(row);
          const s = summary(row);
          const cells = [s.name, time(s.a), time(s.b), `${s.ratio.toFixed(1)}×`, s.check].map((text) => {
            const cell = document.createElement("td");
            cell.textContent = text;
            return cell;
          });
          $("rows").appendChild(document.createElement("tr")).append(...cells);
          $("table").hidden = false;
        }
        if (data.type === "done") {
          finished = true;
          stop("Finished. Please copy the results below and send them back.", worker);
        }
        if (data.type === "done") end();
      };
      worker.postMessage("go");
    };

    $("copy").onclick = async () => {
      try {
        await navigator.clipboard.writeText($("result").value);
        $("copy").textContent = "Copied";
      } catch {
        // Over plain HTTP there is no clipboard API: select all of the text and copy the selection the older way.
        const box = $("result");
        box.focus();
        box.setSelectionRange(0, box.value.length);
        $("copy").textContent = document.execCommand?.("copy") ? "Copied" : "Selected: now copy it";
      }
    };
  }

  const api = { median, summary, report, updatePending };
  if (typeof module !== "undefined") module.exports = api;
  else start();
})(typeof self !== "undefined" ? self : this);
