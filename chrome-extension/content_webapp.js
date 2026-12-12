// Runs on the POD Extractor web app (localhost / 127.0.0.1, any port).
// The page posts {type: "POD_START_BATCH"} when images are queued; this
// script passes it to the extension, which resumes (even if paused) and
// checks the queue right away. It answers the page so the page knows the
// extension is installed.
(() => {
  if (window.__podWebappBridge) return;
  window.__podWebappBridge = true;
  const version = chrome.runtime.getManifest().version;

  const ready = () => window.postMessage({ type: "POD_EXTENSION_READY", version }, location.origin);
  window.addEventListener("message", (event) => {
    if (event.source !== window || !event.data) return;
    if (event.data.type === "POD_PING") return ready();
    if (event.data.type !== "POD_START_BATCH") return;
    try {
      chrome.runtime.sendMessage({ action: "WAKE_UP_WORKERS", webAppUrl: location.origin })
        .then((reply) => window.postMessage({ type: "POD_WORKERS_AWAKE", version, ok: !!(reply && reply.ok) }, location.origin))
        .catch(() => {});
    } catch (_) { /* this copy was cut off by an extension reload; the new copy answers */ }
  });
  // Tell the extension of THIS Chrome profile where the web app tab is (its
  // window gets the worker tabs, right next to it). background.js reads the
  // tab id / window id from the message sender.
  const here = () => {
    try { chrome.runtime.sendMessage({ action: "POD_WEBAPP_HERE" }).catch(() => {}); } catch (_) { /* cut off */ }
  };
  here();
  window.addEventListener("focus", here);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) here(); });

  // The page's own script may not listen yet at document_start.
  ready();
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready, { once: true });
  window.addEventListener("load", ready, { once: true });
})();
