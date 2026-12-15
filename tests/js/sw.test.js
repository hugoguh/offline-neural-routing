// The service worker, run with stand-ins for the browser's cache and network. Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const template = fs.readFileSync(path.join(__dirname, "..", "..", "web-demo", "sw.js"), "utf8");

// The page lives under a sub-path, as on GitHub Pages: the worker's file names are resolved against its own address.
const HOME = "https://someone.github.io/some-repo/";
const at = (name) => new URL(name, HOME).href;

function load(assets, stores = new Map()) {
  const handlers = {};
  const open = async (name) => {
    if (!stores.has(name)) stores.set(name, new Map());
    const store = stores.get(name);
    return {
      addAll: async (requests) => requests.forEach((r) => {
        assert.strictEqual(r.cache, "reload", "files must come from the server");
        store.set(r.url, `stored ${r.url}`);
      }),
      // As the browser: the query string matters unless ignoreSearch is set.
      match: async (request, options) => store.get(options?.ignoreSearch ? request.url.split("?")[0] : request.url),
    };
  };
  vm.runInNewContext(template.replace("__VERSION__", "v2").replace("__ASSETS__", JSON.stringify(assets)), {
    self: { registration: { scope: "/here/" }, addEventListener: (type, handler) => (handlers[type] = handler), clients: { claim() {} } }, // no skipWaiting: a new version waits for the old one to close
    caches: { open, keys: async () => [...stores.keys()], delete: async (name) => stores.delete(name) },
    Request: class { constructor(url, options) { this.url = at(url); this.cache = options?.cache; } },
    fetch: async (request) => `network ${request.url}`,
  });
  const fire = async (type, request) => {
    let answer;
    handlers[type]({ request, waitUntil: (p) => (answer = p), respondWith: (p) => (answer = p) });
    return answer;
  };
  return { fire, stores };
}

test("stored files are answered without the network, other requests go to it", async () => {
  const { fire } = load(["./", "app.js"]);
  await fire("install");
  assert.strictEqual(await fire("fetch", { method: "GET", url: at("app.js") }), `stored ${at("app.js")}`);
  assert.strictEqual(await fire("fetch", { method: "GET", url: at("app.js?device=a") }), `stored ${at("app.js")}`);
  assert.strictEqual(await fire("fetch", { method: "GET", url: at("./") }), `stored ${at("./")}`);
  assert.strictEqual(await fire("fetch", { method: "GET", url: at("results") }), `network ${at("results")}`);
  // a file of the same name elsewhere on the site is not ours
  assert.strictEqual(await fire("fetch", { method: "GET", url: "https://someone.github.io/other/app.js" }),
    "network https://someone.github.io/other/app.js");
  assert.strictEqual(await fire("fetch", { method: "POST", url: at("app.js") }), undefined);
});

test("a new version removes this copy's old cache and leaves others", async () => {
  const others = ["routing /there/ v1", "someone-else"];
  const stores = new Map(["routing /here/ v1", ...others].map((name) => [name, new Map()]));
  const { fire } = load(["./"], stores);
  await fire("install");
  await fire("activate");
  assert.deepStrictEqual([...stores.keys()].sort(), ["routing /here/ v2", ...others].sort());
});
