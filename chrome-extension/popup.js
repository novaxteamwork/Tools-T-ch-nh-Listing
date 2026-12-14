// Popup: Start / Pause the ChatGPT worker pool, counters, per-tab status and
// settings (tabs in parallel, web app URL, prompt).
const $ = (id) => document.getElementById(id);

function setStatus(name, level, text) {
  $(`dot-${name}`).className = `dot ${level}`;
  $(`st-${name}`).textContent = text;
}

function normalizeUrl(raw) {
  const url = raw.trim().replace(/\/+$/, "");
  const parsed = new URL(url); // throws on invalid input
  if (!/^https?:$/.test(parsed.protocol)) throw new Error("URL phải bắt đầu bằng http:// hoặc https://");
  return url;
}

const clampTabs = () => POD_MAX_CHATGPT_TABS; // ChatGPT tabs are fixed at 1
const clampQa = (v) => { const n = parseInt(v, 10); return Math.min(4, Math.max(0, Number.isNaN(n) ? POD_DEFAULTS.qaTabCount : n)); };

async function loadSettings() {
  const s = await chrome.storage.local.get(POD_DEFAULTS);
  $("web-app-url").value = s.webAppUrl;
  $("qa-tab-count").value = clampQa(s.qaTabCount);
  $("auto-close").checked = !!s.autoCloseTabs;
  $("qa-window").checked = s.qaSeparateWindow !== false;
  $("prompt").value = s.prompt;
}

async function save() {
  let webAppUrl;
  try {
    webAppUrl = normalizeUrl($("web-app-url").value);
  } catch (err) {
    setStatus("webapp", "err", "URL không hợp lệ");
    return;
  }
  const tabCount = POD_MAX_CHATGPT_TABS;
  await chrome.storage.local.set({
    webAppUrl,
    tabCount,
    qaTabCount: clampQa($("qa-tab-count").value),
    autoCloseTabs: $("auto-close").checked,
    qaSeparateWindow: $("qa-window").checked,
    prompt: $("prompt").value.trim(),
  });
  $("web-app-url").value = webAppUrl;
  $("qa-tab-count").value = clampQa($("qa-tab-count").value);
  $("saved").style.visibility = "visible";
  setTimeout(() => ($("saved").style.visibility = "hidden"), 1500);
  refresh();
}

// ---- status ----------------------------------------------------------------
async function checkWebApp() {
  const { webAppUrl, running } = await chrome.storage.local.get(POD_DEFAULTS);
  const base = webAppUrl.replace(/\/+$/, "");
  try {
    const ctrl = new AbortController();
    setTimeout(() => ctrl.abort(), 3000);
    const res = await fetch(`${base}/api/health`, { signal: ctrl.signal, cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setStatus("webapp", "ok", `Đã kết nối (${data.app || "Web App"} v${data.version || "?"})`);
    if (!running) setStatus("pool", "warn", "Đang TẠM DỪNG — tự chạy lại khi bấm nút trên Web App (hoặc bấm ▶ Tiếp tục)");
    const status = await (await fetch(`${base}/api/extension/status`, {
      cache: "no-store", headers: { "X-Extension-Version": chrome.runtime.getManifest().version },
    })).json();
    const q = status.queue || {};
    $("c-queue").textContent = q.PENDING ?? "–";
    $("c-queue").title = `Đang chờ ${q.PENDING || 0} · đang tách ${q.PROCESSING || 0} (mọi profile) · ` +
      `${(status.workers || []).length} tab đang kết nối`;
  } catch (err) {
    setStatus("webapp", "err", "Không kết nối được — Web App đã chạy chưa?");
    $("c-queue").textContent = "–";
  }
}

const STATE_TEXT = {
  idle: "rảnh", opening: "đang mở tab", cleaning: "đang mở chat mới", claiming: "đang chờ việc", busy: "đang tách",
};

async function checkPool() {
  const { running, tabCount } = await chrome.storage.local.get(POD_DEFAULTS);
  const pool = (await chrome.storage.session.get("pool")).pool || { slots: {}, stats: {} };
  const slots = Object.values(pool.slots).sort((a, b) => a.n - b.n);
  const busy = slots.filter((s) => s.state === "busy").length;
  $("c-running").textContent = busy;
  $("c-done").textContent = pool.stats.done || 0;
  $("c-failed").textContent = pool.stats.failed || 0;
  $("start").disabled = !!running;
  $("pause").disabled = !running;

  const pending = (pool.queue && pool.queue.pending) || 0;
  if (running && pool.lock) {
    setStatus("pool", "err", `Profile Chrome khác (${pool.lock.activeProfile}) đang chạy lô — chỉ 1 profile được nhận việc. ` +
      "Bấm nút “Tách Design qua ChatGPT” trên Web App mở trong profile này để chuyển quyền chạy về đây.");
  } else if (running) {
    setStatus("pool", "ok", `Đang chạy · ${slots.length} tab mở (tối đa ${clampTabs(tabCount)})` +
      (busy ? ` · ${busy} tab đang tách` : "") + (pending ? ` · ${pending} ảnh chờ` : " · chờ ảnh mới"));
  } else {
    setStatus("pool", "warn", busy ? `Tạm dừng — chờ ${busy} tab làm xong job đang dở`
      : "Đang TẠM DỪNG — tự chạy lại khi bấm nút trên Web App (hoặc bấm ▶ Tiếp tục)");
  }
  if (pool.webApp && pool.webApp.ok === false) setStatus("pool", "err", `Lỗi gọi Web App: ${pool.webApp.error}`);

  // Gemini QA pool
  const { qaTabCount } = await chrome.storage.local.get(POD_DEFAULTS);
  const qaSlots = Object.values(pool.qaSlots || {}).sort((a, b) => a.n - b.n);
  const qaBusy = qaSlots.filter((s) => s.state === "busy").length;
  const qaStats = pool.qaStats || {};
  const qaPending = (pool.queue && pool.queue.qaPending) || 0;
  if (!clampQa(qaTabCount)) setStatus("qa", "", "Đã tắt (số tab QA = 0)");
  else setStatus("qa", qaSlots.length ? "ok" : "", `${qaSlots.length} tab mở (tối đa ${clampQa(qaTabCount)})` +
    (qaBusy ? ` · ${qaBusy} đang chấm` : "") + ` · ${qaPending} cặp chờ · đã chấm ${qaStats.done || 0}, lỗi ${qaStats.failed || 0}`);
  renderSlots("qa-slots", qaSlots, "Q");

  renderSlots("slots", slots, "#");
}

function renderSlots(boxId, slots, prefix) {
  const now = Date.now();
  $(boxId).innerHTML = "";
  for (const s of slots) {
    const div = document.createElement("div");
    let text = `${prefix}${s.n} ${s.workerId || ""} — ${STATE_TEXT[s.state] || s.state}`;
    if (s.state === "busy") {
      text += ` ${s.fileName || ""} (${Math.round((now - s.startedAt) / 1000)}s): ${s.step || ""}`;
    } else if (s.pausedUntil > now) {
      text += ` · nghỉ ${Math.ceil((s.pausedUntil - now) / 1000)}s${s.note ? " — " + s.note : ""}`;
    } else if (s.lastJob && !s.lastJob.ok && now - s.lastJob.at < 5 * 60 * 1000) {
      text += ` · job trước lỗi: ${s.lastJob.error}`;
    }
    div.textContent = text;
    div.title = text;
    $(boxId).appendChild(div);
  }
}

function refresh() {
  checkWebApp();
  checkPool();
}

// ---- wiring ----------------------------------------------------------------
$("save").addEventListener("click", save);
$("start").addEventListener("click", async () => {
  await save();
  await chrome.runtime.sendMessage({ type: "POD_POOL_START" });
  checkPool();
});
$("pause").addEventListener("click", async () => {
  await chrome.runtime.sendMessage({ type: "POD_POOL_PAUSE" });
  checkPool();
});
$("reset-stats").addEventListener("click", async () => {
  await chrome.runtime.sendMessage({ type: "POD_POOL_RESET_STATS" });
  checkPool();
});
$("reset-prompt").addEventListener("click", () => {
  $("prompt").value = POD_DEFAULTS.prompt;
});

$("version").textContent = "v" + chrome.runtime.getManifest().version;
loadSettings().then(refresh);
setInterval(checkPool, 1000);
setInterval(checkWebApp, 4000);
