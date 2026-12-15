// The demo worker loads plain scripts, with no modules: check they load in its order and find each other.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "..", "..");

test("the worker's scripts load in its order and define what it uses", () => {
  const worker = fs.readFileSync(path.join(root, "web-demo", "worker.js"), "utf8");
  const [, list] = worker.match(/importScripts\(([^)]*)\)/);
  const names = [...list.matchAll(/"([^"]+)"/g)].map((m) => m[1]).filter((n) => !n.startsWith("ort/"));
  const context = vm.createContext({});
  context.self = context;
  for (const name of names) {
    const at = ["js", "js/problems", "js/models", "web-demo"].map((d) => path.join(root, d, name)).find((p) => fs.existsSync(p));
    vm.runInContext(fs.readFileSync(at, "utf8"), context, { filename: name });
  }
  for (const name of ["tensors", "searching", "optwEnv", "optwEdit", "pointerNet"]) assert.ok(context[name], name);
  assert.strictEqual(typeof context.optw.decode, "function");
});
