// Service worker: stores every file of the demo, so that it opens and solves without a connection.
// scripts/build_site.py fills in the list and a version that changes whenever any file does.
//
// A new version waits until every open copy of the page is closed, so that one page never mixes two versions.
const PREFIX = `routing ${self.registration.scope} `; // other sites, and other copies, keep their own caches
const CACHE = `${PREFIX}38c9ebd59a0c`;
const ASSETS = ["./", "THIRD_PARTY_NOTICES.txt", "app.js", "icons/icon-180.png", "icons/icon-192.png", "icons/icon-512.png", "index.html", "manifest.webmanifest", "models/optw_pr01.onnx", "models/optw_t101.onnx", "models/problem_pr01.json", "models/problem_t101.json", "models/state.onnx", "optw-edit.js", "optw-pointer-network.js", "optw.js", "ort/ThirdPartyNotices.txt", "ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.wasm", "ort/ort.wasm.min.js", "pointer-network.js", "schedule.js", "search.js", "speed-worker.js", "speed.html", "speed.js", "tensors.js", "worker.js"];

self.addEventListener("install", (event) => {
  // "reload": take each file from the server, not from the browser's ordinary cache.
  const requests = () => ASSETS.map((name) => new Request(name, { cache: "reload" }));
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(requests())));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k.startsWith(PREFIX) && k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

// Stored files first. Anything else, and every POST, goes to the network as usual.
self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(caches.open(CACHE)
    .then((cache) => cache.match(event.request, { ignoreSearch: true }))
    .then((stored) => stored ?? fetch(event.request)));
});
