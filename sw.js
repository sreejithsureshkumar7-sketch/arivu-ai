/* Black Panther v65 service worker — light app shell only.
 *
 * Cache rules (stale-cache bug must not return):
 * - ONLY the shell is cached: arivu-app.html, manifest, icon-192.
 *   Never notes, chat, API or brain responses (those are cross-origin
 *   or non-GET and are left completely untouched below).
 * - arivu-app.html is NETWORK-FIRST: online always gets the newest
 *   build and refreshes the cached copy; the cache is only an
 *   offline fallback that opens straight into chat (no login).
 * - Cache name is versioned (arivu-v60). On activate every other
 *   cache is deleted, so an old shell can never linger.
 * - Bump CACHE on every release that changes the shell files.
 * Scope: this file must sit next to arivu-app.html; its scope is
 * that folder (GitHub Pages project path included). Relative URLs
 * only — no absolute "/" paths.
 */
"use strict";

var CACHE = "arivu-v65.1";
var SHELL = ["./arivu-app.html", "./manifest.webmanifest", "./icon.svg", "./rag-pack-v60/manifest.json"];
var SHELL_FILES = ["arivu-app.html", "manifest.webmanifest", "icon.svg", "rag-pack-v60/manifest.json"];

self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(CACHE).then(function (cache) {
      // cache:"reload" bypasses the HTTP cache so install never
      // precaches a stale shell.
      return Promise.all(SHELL.map(function (url) {
        return fetch(new Request(url, { cache: "reload" })).then(function (res) {
          if (res && res.ok) return cache.put(url, res);
        }).catch(function () { /* one missing file must not block install */ });
      }));
    }).then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (names) {
      return Promise.all(names.map(function (name) {
        return name === CACHE ? null : caches.delete(name);
      }));
    }).then(function () { return self.clients.claim(); })
  );
});

function shellFileOf(url) {
  var path = url.pathname;
  for (var i = 0; i < SHELL_FILES.length; i++) {
    if (path.slice(-(SHELL_FILES[i].length + 1)) === "/" + SHELL_FILES[i]) {
      return SHELL_FILES[i];
    }
  }
  return null;
}

self.addEventListener("fetch", function (event) {
  var req = event.request;
  if (req.method !== "GET") return;                 // brain/API posts: untouched
  var url;
  try { url = new URL(req.url); } catch (e) { return; }
  if (url.origin !== self.location.origin) return;  // brain/CDN/images: untouched

  var file = shellFileOf(url);
  var isNavigation = req.mode === "navigate";

  if (isNavigation || file === "arivu-app.html") {
    // Network-first: newest build online, cached shell offline.
    event.respondWith(
      fetch(req).then(function (res) {
        if (res && res.ok && file === "arivu-app.html") {
          var copy = res.clone();
          caches.open(CACHE).then(function (cache) {
            cache.put("./arivu-app.html", copy);
          }).catch(function () {});
        }
        return res;
      }).catch(function () {
        return caches.match("./arivu-app.html", { ignoreSearch: true });
      })
    );
    return;
  }

  if (file) {
    // Manifest + icon: cache-first (they only change with a release,
    // and a release bumps CACHE + deletes the old cache on activate).
    event.respondWith(
      caches.match(req, { ignoreSearch: true }).then(function (hit) {
        return hit || fetch(req).then(function (res) {
          if (res && res.ok) {
            var copy = res.clone();
            caches.open(CACHE).then(function (cache) {
              cache.put(req, copy);
            }).catch(function () {});
          }
          return res;
        });
      })
    );
  }
  if (url.pathname.indexOf("/rag-pack-v60/") !== -1 && url.pathname.slice(-5) === ".json") {
    event.respondWith(
      caches.match(req, { ignoreSearch: true }).then(function (hit) {
        return hit || fetch(req).then(function (res) {
          if (res && res.ok) {
            var copy = res.clone();
            caches.open(CACHE).then(function (cache) { cache.put(req, copy); }).catch(function () {});
          }
          return res;
        });
      })
    );
    return;
  }
  // Everything else same-origin: default network handling, never cached.
});
