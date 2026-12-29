// Bump when the shell changes. A new worker waits for open windows to close
// so an active client never mixes modules from two versions.
const SHELL = "opentracer-shell-v25";
const BASE = new URL("./", self.location.href);
const BASE_PATH = BASE.pathname;
const paths = new Set([
  "./",
  "./manifest.webmanifest",
  "./css/tracer.css",
  "./js/tracer.js",
  "./js/clipRecorder.js",
  "./js/shotTracker.js",
  "./js/lumaGrabber.js",
  "./js/mp4Demux.js",
  "./js/webcodecsTracer.js",
  "./js/traceWorker.js",
  "./js/pwa.js",
  "./icons/golf-180.png",
  "./icons/golf-192.png",
  "./icons/golf-512.png",
  "./assets/sample-tee-bg.jpg",
]);

self.addEventListener("install", (event) => {
  const requests = [...paths].map((path) => new Request(new URL(path, BASE), {
    cache: "reload", credentials: "omit", redirect: "error",
  }));
  event.waitUntil(caches.open(SHELL).then((cache) => cache.addAll(requests)));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys().then((names) => Promise.all(
    names.filter((name) => (name.startsWith("opentracer-shell-") || name.startsWith("opengolf-shell-")) && name !== SHELL)
      .map((name) => caches.delete(name))
  )));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin || url.search ||
      request.headers.has("range") || request.headers.has("authorization") ||
      !url.pathname.startsWith(BASE_PATH)) return;
  const tail = url.pathname.slice(BASE_PATH.length);
  const key = (tail === "" || tail === "index.html" || (BASE_PATH === "/" && tail === "tracer"))
    ? "./"
    : `./${tail}`;
  if (!paths.has(key)) return;
  const cacheKey = new URL(key, BASE);

  // Network-first with a short timeout so online updates arrive promptly while
  // offline phones never stall waiting on an unreachable LAN host.
  event.respondWith((async () => {
    const cache = await caches.open(SHELL);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 2000);
    try {
      const response = await fetch(request, { signal: controller.signal });
      if (response && response.ok) return response;
    } catch { /* Offline or timed out — serve precached snapshot. */ }
    finally { clearTimeout(timer); }
    return (await cache.match(cacheKey)) || Response.error();
  })());
});
