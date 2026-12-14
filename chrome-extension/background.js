// Background worker: a pool of ChatGPT tabs ("slots") working the web app's
// batch queue in parallel.
//
// Each slot owns one ChatGPT tab (in its own window by default, so Chrome
// keeps it rendering) and a workerId "<profile id>-<slot>"; several Chrome
// profiles (several ChatGPT accounts) can work the same web app at once.
// A slot loops:
//   fresh chat (https://chatgpt.com/) → GET next-job?workerId → hand the job
//   to the tab's content script → result: download the image here (no page
//   CORS limits) and POST it → navigate back to a fresh chat (clean context:
//   nothing of the previous image is left in the page) → next job.
// One job per tab at a time. Slots start 2–3 s apart; a slot that hits
// ChatGPT's rate limit gives its job back and rests 30 s.
//
// State lives in memory and is mirrored to chrome.storage.session, so it
// survives Chrome stopping and restarting this service worker.
importScripts("defaults.js");

const CHATGPT_URL = "https://chatgpt.com/";
const TAB_PATTERNS = ["https://chatgpt.com/*", "https://chat.openai.com/*"];
const LOOP_MS = 1000;
const POLL_MS = 2500;               // per idle slot: how often to ask for work
const TICK_MS = 2000;               // wake-up message to busy tabs (timers in background tabs are throttled)
const API_TIMEOUT_MS = 60 * 1000;       // any call to the web app (a result upload is a few MB)
const DOWNLOAD_TIMEOUT_MS = 30 * 1000;  // ChatGPT's result image
const JOB_TIMEOUT_MS = 320 * 1000;  // 2 messages (tailored prompt + image); the web app requeues after 330 s
const TAB_LOAD_TIMEOUT_MS = 45000;
const RATE_LIMIT_PAUSE_MS = 30000;
const ERROR_PAUSE_MS = 5000;        // after a tab-level failure (tab crashed, not logged in...)
const MANUAL_RESCUE_MS = 15 * 60 * 1000;
const HEARTBEAT_MS = 5000;          // "this extension is here" to the web app, while paused
const HEARTBEAT_RUNNING_MS = 2000;  // while running: also how the pool learns the queue size
const STAGGER_MS = [2000, 3000];    // new tabs start 2–3 s apart
const VERSION = chrome.runtime.getManifest().version;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (...args) => console.log(`[POD pool ${new Date().toLocaleTimeString()}]`, ...args);
const secs = (t) => `${Math.round((Date.now() - t) / 1000)}s`;

// ---- settings --------------------------------------------------------------
async function getSettings() {
  const s = await chrome.storage.local.get(POD_DEFAULTS);
  s.webAppUrl = String(s.webAppUrl || POD_DEFAULTS.webAppUrl).trim().replace(/\/+$/, "");
  s.tabCount = POD_MAX_CHATGPT_TABS; // a single ChatGPT tab, even if 2–6 was saved by an older version
  const qa = parseInt(s.qaTabCount, 10);
  s.qaTabCount = Math.min(4, Math.max(0, Number.isNaN(qa) ? POD_DEFAULTS.qaTabCount : qa));
  // An unedited old default (white background) = no custom prompt.
  if (POD_OLD_DEFAULT_PROMPTS.includes(String(s.prompt || "").trim())) s.prompt = "";
  return s;
}

// One id per Chrome profile (per install of the extension): the
// profileInstanceId of the server's single-profile lock.
async function profileId() {
  let { profileId: id } = await chrome.storage.local.get("profileId");
  if (!id) {
    id = Array.from(crypto.getRandomValues(new Uint8Array(3)), (b) => b.toString(16).padStart(2, "0")).join("");
    await chrome.storage.local.set({ profileId: id });
  }
  return id;
}

// ---- pool state ------------------------------------------------------------
// pool.slots[n] = { n, workerId, tabId, windowId, state, jobId, fileName,
//                   step, startedAt, pausedUntil, notBefore, lastPoll, fresh,
//                   lastJob {jobId, ok, error, at}, note }
// state: "idle" | "opening" | "cleaning" | "claiming" | "busy"
// pool.stats = { done, failed, released }; pool.webApp = { ok, error }
// pool.queue = { pending, at }: images waiting on the server (sizes the pool)
// pool.lock = null | { activeProfile }: another Chrome profile is running
// Slots (tabs) are created on demand: min(busy + pending, tabCount).
let pool = null;
const slotLocks = new Set();   // slots whose async step is running (memory only)

async function loadPool() {
  if (pool) return pool;
  const saved = (await chrome.storage.session.get("pool")).pool;
  pool = saved || { slots: {}, stats: { done: 0, failed: 0, released: 0 }, webApp: {} };
  pool.queue = pool.queue || { pending: 0, qaPending: 0, at: 0 };
  pool.qaSlots = pool.qaSlots || {};
  pool.qaStats = pool.qaStats || { done: 0, failed: 0 };
  for (const s of Object.values(pool.qaSlots)) {
    if (s.state !== "busy" && s.state !== "idle") { s.state = "idle"; s.fresh = false; }
  }
  pool.nextOpenAt = pool.nextOpenAt || 0;
  // Steps interrupted by a service-worker restart start over.
  for (const s of Object.values(pool.slots)) {
    if (s.state !== "busy" && s.state !== "idle") {
      s.state = "idle";
      s.fresh = false;
    }
  }
  return pool;
}

let saveTimer = null;
function savePool() {
  if (saveTimer) return;
  saveTimer = setTimeout(async () => {
    saveTimer = null;
    await chrome.storage.session.set({ pool });
  }, 200);
}

function slotByTab(tabId) {
  return Object.values(pool.slots).find((s) => s.tabId === tabId) || null;
}

function setSlot(s, patch) {
  if (patch.state && patch.state !== s.state) patch.stateSince = Date.now();
  Object.assign(s, patch);
  savePool();
}

// A frozen (throttled) tab may never answer a message: every wait on a tab
// is bounded so no slot can hang forever.
function withTimeout(promise, ms, label) {
  let timer;
  return Promise.race([
    promise,
    new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${label}: không phản hồi sau ${ms / 1000}s`)), ms); }),
  ]).finally(() => clearTimeout(timer));
}

// ---- web app API -----------------------------------------------------------
// Every call carries the extension version (header + query/body), so the
// web app always knows which build is talking to it.
async function api(settings, path, init = {}) {
  const headers = { ...(init.headers || {}), "X-Extension-Version": VERSION };
  // Bounded: a hung request must never keep a slot "busy" / "cleaning" forever.
  const res = await fetch(`${settings.webAppUrl}${path}`, {
    cache: "no-store", signal: AbortSignal.timeout(API_TIMEOUT_MS), ...init, headers,
  });
  let data = null;
  try { data = await res.json(); } catch (_) { /* not JSON */ }
  if (!res.ok) {
    const err = new Error((data && data.error && data.error.message) || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

async function fetchNextJob(settings, workerId) {
  const query = new URLSearchParams({
    version: VERSION,
    workerId,
    providers: "chatgpt",
    profileInstanceId: await profileId(),
  });
  const reply = await api(settings, `/api/extension/next-job?${query}`);
  if (typeof reply.pending === "number") pool.queue = { ...pool.queue, pending: reply.pending, at: Date.now() };
  pool.lock = reply.locked ? { activeProfile: reply.activeProfile } : null;
  return reply.job; // null when empty (or locked)
}

const postJson = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// ---- tabs ------------------------------------------------------------------
const onChatGPT = (url) => TAB_PATTERNS.some((p) => (url || "").startsWith(p.replace(/\*$/, "")));

async function tabAlive(tabId) {
  if (!tabId) return null;
  try {
    return await chrome.tabs.get(tabId);
  } catch (_) {
    return null;
  }
}

async function waitForTabLoaded(tabId, isSite = onChatGPT, siteName = "ChatGPT") {
  const started = Date.now();
  let url = "";
  await sleep(700); // let the navigation start so we don't see the old page's "complete"
  while (Date.now() - started < TAB_LOAD_TIMEOUT_MS) {
    const tab = await tabAlive(tabId);
    if (!tab) throw new Error(`tab ${siteName} đã bị đóng`);
    url = tab.url || tab.pendingUrl || "";
    if (tab.status === "complete" && isSite(url)) return tab;
    await sleep(300);
  }
  if (/accounts\.google\.com|auth\.openai\.com|\/auth\/login/.test(url)) {
    throw new Error(`Chưa đăng nhập ${siteName} trong Chrome này (tab đang ở trang đăng nhập)`);
  }
  throw new Error(`tab ${siteName} tải quá lâu`);
}

// ---- the web app tab of THIS Chrome profile ------------------------------------
// Worker tabs (ChatGPT and Gemini) always open right next to it, in its
// window; a profile without the web app open never polls the web app.
const sameOrigin = (u) => String(u || "").replace("://localhost", "://127.0.0.1").replace(/\/+$/, "");
async function findWebAppTab(settings) {
  let tabs = [];
  try {
    tabs = await chrome.tabs.query({ url: ["http://localhost/*", "http://127.0.0.1/*"] });
  } catch (_) { return null; }
  const want = sameOrigin(settings.webAppUrl);
  tabs = tabs.filter((t) => { try { return sameOrigin(new URL(t.url).origin) === want; } catch (_) { return false; } });
  if (!tabs.length) return null;
  // The tab that last reported itself (content_webapp.js), else the most recent one.
  return tabs.find((t) => t.id === pool.webAppTabId)
    || tabs.sort((a, b) => (b.active - a.active) || ((b.lastAccessed || 0) - (a.lastAccessed || 0)))[0];
}

async function openBesideWebApp(url) {
  const settings = await getSettings();
  const webTab = await findWebAppTab(settings);
  if (!webTab) throw new Error("Không thấy tab Web App trong Chrome này — mở Web App trước");
  pool.webAppWindowId = webTab.windowId;
  return chrome.tabs.create({ url, active: false, windowId: webTab.windowId, index: webTab.index + 1 });
}

// A new background tab right next to the web app tab, in its window.
async function openSlotTab(s) {
  const tab = await openBesideWebApp(CHATGPT_URL);
  setSlot(s, { tabId: tab.id, windowId: tab.windowId });
  try { await chrome.tabs.update(tab.id, { autoDiscardable: false }); } catch (_) { /* older Chrome */ }
  await waitForTabLoaded(tab.id);
  log(`slot ${s.n} (${s.workerId}): mở tab ${tab.id}`);
}

// Clean context: a brand-new chat, so nothing of the previous job (images,
// DOM, memory) is left in the page.
async function freshChat(s) {
  await chrome.tabs.update(s.tabId, { url: CHATGPT_URL });
  await waitForTabLoaded(s.tabId);
}

async function pingContentScript(tabId) {
  try {
    const reply = await withTimeout(chrome.tabs.sendMessage(tabId, { type: "POD_PING" }), 3000, "ping tab");
    return reply && reply.ready ? reply : null;
  } catch (_) { // "Receiving end does not exist": no content script listening yet
    return null;
  }
}

// The manifest injects the content script on page load; if it doesn't answer
// (tab opened before the extension was reloaded), inject it directly.
async function ensureContentScript(tabId, file = "content_chatgpt.js") {
  for (let i = 0; i < 4; i++) {
    if (await pingContentScript(tabId)) return;
    await sleep(500);
  }
  log(`tab ${tabId}: ${file} chưa phản hồi → tiêm trực tiếp`);
  await chrome.scripting.executeScript({ target: { tabId }, files: [file] });
  for (let i = 0; i < 10; i++) {
    if (await pingContentScript(tabId)) return;
    await sleep(500);
  }
  throw new Error(`${file} không phản hồi sau khi tiêm`);
}

// Removed from the pool first (synchronously), then its tab is closed.
async function closeSlot(s, why) {
  delete pool.slots[s.n];
  savePool();
  log(`slot ${s.n}: đóng tab (${why})`);
  if (s.tabId) {
    try { await chrome.tabs.remove(s.tabId); } catch (_) { /* already closed */ }
  }
}

// ---- on-demand sizing ------------------------------------------------------
// Tabs wanted: one per busy tab plus one per waiting image, at most tabCount;
// when nothing is left, keep one tab (or none with "auto close").
function allowedSlots(settings) {
  const slots = Object.values(pool.slots);
  const busy = slots.filter((s) => s.state === "busy").length;
  const target = Math.min(busy + (pool.queue.pending || 0), settings.tabCount);
  return { target, allowed: Math.max(target, settings.autoCloseTabs ? 0 : 1) };
}

// Idle slots beyond what is wanted, highest number first. ``also`` is a slot
// that just finished its job and counts as idle.
function surplusSlots(settings, also = null) {
  const slots = Object.values(pool.slots);
  const extra = slots.length - allowedSlots(settings).allowed;
  if (extra <= 0) return [];
  return slots
    .filter((s) => s === also || (s.state === "idle" && !slotLocks.has(s.n)))
    .sort((a, b) => (a === also ? -1 : b === also ? 1 : b.n - a.n))
    .slice(0, extra);
}

// New slots (lowest free numbers) up to the wanted count, 2–3 s apart.
function growSlots(settings, id) {
  const { target } = allowedSlots(settings);
  let n = 1;
  while (Object.keys(pool.slots).length < target) {
    while (pool.slots[n]) n++;
    const notBefore = Math.max(Date.now(), pool.nextOpenAt || 0);
    pool.nextOpenAt = notBefore + STAGGER_MS[0] + Math.round(Math.random() * (STAGGER_MS[1] - STAGGER_MS[0]));
    pool.slots[n] = { n, workerId: `${id}-${n}`, state: "idle", fresh: false, lastJob: null, notBefore };
    log(`slot ${n}: thêm tab (${pool.queue.pending} ảnh đang chờ)`);
  }
  savePool();
}

// ---- one slot's step -------------------------------------------------------
async function runSlot(s, settings) {
  const now = Date.now();
  if (s.state === "busy") {
    const limit = JOB_TIMEOUT_MS;
    if (now - s.startedAt > limit) {
      await endJob(s, { error: `Quá ${Math.round(limit / 1000)}s chưa có ảnh kết quả từ ChatGPT` });
    }
    return;
  }
  // endJob (started by the tab's result message, outside slotLocks) keeps the
  // slot in "cleaning" while it reports and opens a new chat: claiming a job
  // then would let endJob navigate the tab away from it and flip the slot back
  // to idle, losing the job (the stuck "Đang tách… 273s" designs).
  if (s.state !== "idle") return;
  if (!settings.running || pool.lock || now < (s.pausedUntil || 0) || now < (s.notBefore || 0)) return;
  if (!(pool.queue.pending > 0)) return; // nothing waiting: don't open a tab or poll
  if (now - (s.lastPoll || 0) < POLL_MS) return;

  // Have a live tab with a fresh chat before taking a job.
  if (!(await tabAlive(s.tabId))) {
    setSlot(s, { state: "opening", tabId: null, fresh: false, note: "Đang mở tab ChatGPT..." });
    await openSlotTab(s, settings);
    setSlot(s, { fresh: true });
  } else if (!s.fresh) {
    setSlot(s, { state: "cleaning", note: "Đang mở đoạn chat mới..." });
    await freshChat(s);
    setSlot(s, { fresh: true });
  }

  setSlot(s, { state: "claiming", lastPoll: Date.now(), note: "Đang chờ việc" });
  if (pool.lock) { setSlot(s, { state: "idle" }); return; }
  let job;
  try {
    job = await fetchNextJob(settings, s.workerId);
    pool.webApp = { ok: true, error: null };
  } catch (err) {
    pool.webApp = { ok: false, error: err.message };
    setSlot(s, { state: "idle" });
    return;
  }
  if (!job) {
    setSlot(s, { state: "idle" });
    return;
  }

  // Custom popup prompt: the job's background rule (chroma key) is appended,
  // so ChatGPT never gets a white-background instruction alone.
  const custom = (settings.prompt || "").trim();
  const prompt = !custom ? job.prompt
    : job.backgroundInstruction ? `${custom}\n\n${job.backgroundInstruction}` : custom;
  // Chế độ Prompt 2 (the web app sends the stage prompts only for it): ChatGPT
  // first writes a JSON spec + tailored_prompt for this photo, then draws from
  // it. Prompt 1, and any job while a custom popup prompt is set: one message.
  const twoStage = !custom && job.analysisPrompt && job.imagePromptTemplate;
  log(`slot ${s.n} (${s.workerId}) nhận job ${job.jobId} [${job.image.filename}] ` +
    `${job.image.width}x${job.image.height}, ${Math.round((job.image.base64.length * 3) / 4 / 1024)} KB`);
  setSlot(s, {
    state: "busy", jobId: job.jobId, fileName: job.image.filename, startedAt: Date.now(),
    step: "Đã nhận job", stepSince: Date.now(), fresh: false, note: null,
  });
  try {
    await ensureContentScript(s.tabId);
    const reply = await chrome.tabs.sendMessage(s.tabId, {
      type: "POD_RUN_JOB",
      job: {
        jobId: job.jobId, prompt, image: job.image,
        analysisPrompt: twoStage ? job.analysisPrompt : null,
        imagePromptTemplate: twoStage ? job.imagePromptTemplate : null,
        tailoredPlaceholder: job.tailoredPlaceholder || "{{TAILORED_IMAGE_PROMPT}}",
        kind: "DESIGN", workerId: s.workerId, fileName: job.image.filename,
        webAppUrl: settings.webAppUrl,
      },
    });
    if (!reply || !reply.accepted) throw new Error((reply && reply.reason) || "tab ChatGPT từ chối tác vụ");
  } catch (err) {
    await endJob(s, { error: `Không giao được việc cho tab ChatGPT: ${err.message}` }, ERROR_PAUSE_MS);
  } finally {
    job = null; // drop the base64 photo right away (RAM)
  }
}

// Report a job's outcome, then clean the tab for the next one.
async function endJob(s, { image, error, rateLimited }, pauseMs = 0) {
  const jobId = s.jobId;
  if (!jobId) return;
  const settings = await getSettings();
  setSlot(s, { state: "cleaning", jobId: null, submittingJobId: jobId, step: "Đang gửi kết quả về Web App",
    stepSince: Date.now(), note: "Đang gửi kết quả..." });
  let ok = false;
  let message = error || null;
  try {
    if (rateLimited) {
      await api(settings, "/api/extension/release", postJson({ jobId, workerId: s.workerId, reason: error }));
      pool.stats.released++;
      log(`slot ${s.n}: ChatGPT giới hạn tốc độ → trả job ${jobId} về hàng đợi, nghỉ ${RATE_LIMIT_PAUSE_MS / 1000}s`);
    } else {
      const reply = await api(
        settings, "/api/extension/submit-result",
        postJson(image ? { jobId, workerId: s.workerId, image } : { jobId, workerId: s.workerId, error })
      );
      ok = !!image;
      if (ok) pool.stats.done++;
      else pool.stats.failed++;
      log(`slot ${s.n}: job ${jobId} sau ${secs(s.startedAt)} →`, image ? "COMPLETED" : `lỗi (${error}) → web app: ${reply.status}`);
    }
  } catch (err) {
    message = `Không gửi được kết quả về Web App: ${err.message}`;
    pool.stats.failed++;
    log(`slot ${s.n}: job ${jobId}: ${message}`);
  }
  image = null;
  setSlot(s, {
    submittingJobId: null,
    lastJob: { jobId, ok, error: message, at: Date.now() },
    pausedUntil: Date.now() + (rateLimited ? RATE_LIMIT_PAUSE_MS : pauseMs),
    note: rateLimited ? "ChatGPT giới hạn tốc độ — nghỉ 30s" : null,
  });
  // Queue empty (or fewer images than tabs): close this tab instead of
  // preparing it for a next job that won't come.
  await heartbeat(settings, await profileId(), true);
  if (pool.slots[s.n] === s && surplusSlots(settings, s).includes(s)) {
    await closeSlot(s, pool.queue.pending ? "đủ tab cho số ảnh còn lại" : "hết ảnh trong hàng đợi");
    return;
  }
  try {
    if (await tabAlive(s.tabId)) await freshChat(s);
    setSlot(s, { fresh: true });
  } catch (err) {
    log(`slot ${s.n}: không mở được đoạn chat mới: ${err.message}`);
    setSlot(s, { fresh: false });
  }
  // Only this endJob's own "cleaning" turns back to idle (never a newer state).
  if (pool.slots[s.n] === s && s.state === "cleaning" && !s.jobId) setSlot(s, { state: "idle", step: null });
}

// ---- result image download -------------------------------------------------
function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

// The original file ChatGPT serves (full resolution), with the user's
// cookies first, then without.
async function downloadImage(url) {
  let lastError = "không rõ";
  for (const credentials of ["include", "omit"]) {
    try {
      const res = await fetch(url, { credentials, signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS) });
      const type = (res.headers.get("content-type") || "").split(";")[0];
      if (!res.ok) { lastError = `HTTP ${res.status}`; continue; }
      if (!type.startsWith("image/")) { lastError = `không phải ảnh (${type})`; continue; }
      const buffer = await res.arrayBuffer();
      log(`tải ảnh kết quả ${Math.round(buffer.byteLength / 1024)} KB: ${url.slice(0, 100)}`);
      return `data:${type};base64,${arrayBufferToBase64(buffer)}`;
    } catch (err) {
      lastError = err.message;
    }
  }
  throw new Error(`Không tải được ảnh kết quả (${lastError})`);
}

// The result as a data URL: inline from the page, downloaded here, or read
// by the tab itself (same origin, with its login) when that fails.
async function resultImage(msg, tabId) {
  if (msg.dataUrl) return msg.dataUrl;
  try {
    return await downloadImage(msg.imageUrl);
  } catch (err) {
    log(`${err.message} → nhờ tab ${tabId} tự đọc ảnh`);
    const reply = await withTimeout(chrome.tabs.sendMessage(tabId, { type: "POD_READ_IMAGE", url: msg.imageUrl }),
      DOWNLOAD_TIMEOUT_MS, "tab đọc ảnh kết quả").catch((e) => ({ error: e.message }));
    if (reply && reply.dataUrl) return reply.dataUrl;
    throw new Error(`${err.message}; tab cũng không đọc được (${(reply && reply.error) || "không phản hồi"})`);
  }
}

// A finished image for a job this slot no longer holds (it timed out, or the
// slot lost track of it): still hand it in — the web app accepts a late
// result for any design not completed yet, so ChatGPT's work is not lost.
async function rescueResult(msg, tabId, s) {
  const workerId = msg.workerId || (s && s.workerId) || null;
  log(`job ${msg.jobId}: ảnh về sau khi slot đã thôi giữ job → vẫn nộp cho Web App (${workerId || "?"})`);
  try {
    const image = await resultImage(msg, tabId);
    const reply = await api(await getSettings(), "/api/extension/submit-result",
      postJson({ jobId: msg.jobId, workerId, image, late: true }));
    log(`job ${msg.jobId}: đã nộp ảnh muộn → ${reply && reply.status}`);
  } catch (err) {
    log(`job ${msg.jobId}: không nộp được ảnh muộn: ${err.message}`);
  }
}

// 📤 on a tab: the image goes to that tab's running job, or to its last job
// if that failed in the past 15 minutes (the web app accepts a late result).
async function manualSubmit(msg, tabId) {
  const s = slotByTab(tabId);
  if (s && s.state === "busy" && s.jobId) {
    const jobId = s.jobId;
    await endJob(s, { image: await resultImage(msg, tabId) });
    return s.lastJob.ok ? { ok: true, jobId } : { ok: false, error: s.lastJob.error };
  }
  const last = s && s.lastJob;
  if (!last || last.ok || Date.now() - last.at > MANUAL_RESCUE_MS) {
    return { ok: false, error: "Tab này không có job nào đang chờ ảnh" };
  }
  const settings = await getSettings();
  await api(settings, "/api/extension/submit-result",
    postJson({ jobId: last.jobId, workerId: s.workerId, image: await resultImage(msg, tabId) }));
  setSlot(s, { lastJob: { ...last, ok: true, error: null } });
  log(`job ${last.jobId} → COMPLETED (gửi muộn bằng 📤)`);
  return { ok: true, jobId: last.jobId };
}

// ---- messages from content scripts and the popup ---------------------------
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    await loadPool();
    if (msg && msg.type === "POD_POOL_START") return sendResponse(await startPool());
    if (msg && msg.action === "POD_WEBAPP_HERE") {
      if (sender.tab) { pool.webAppTabId = sender.tab.id; pool.webAppWindowId = sender.tab.windowId; savePool(); }
      return sendResponse({ ok: true });
    }
    if (msg && msg.action === "WAKE_UP_WORKERS") {
      if (sender.tab) { pool.webAppTabId = sender.tab.id; pool.webAppWindowId = sender.tab.windowId; }
      return sendResponse(await wakeUp(msg.webAppUrl));
    }
    if (msg && msg.type === "POD_POOL_PAUSE") return sendResponse(await pausePool());
    if (msg && msg.type === "POD_POOL_RESET_STATS") {
      pool.stats = { done: 0, failed: 0, released: 0 };
      savePool();
      return sendResponse({ ok: true });
    }
    const tabId = sender.tab && sender.tab.id;
    if (msg && msg.type === "POD_MANUAL_SUBMIT") {
      try {
        sendResponse(await manualSubmit(msg, tabId));
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
      return;
    }
    if (msg && msg.type === "POD_TAILORED_PROMPT") {
      // Prompt 2, stage A done: the web app parses ChatGPT's reply (JSON spec +
      // tailored_prompt), stores it for review and sends the prompt back.
      const s = tabId ? slotByTab(tabId) : null;
      try {
        const data = await api(await getSettings(), "/api/extension/tailored-prompt", postJson({
          jobId: msg.jobId, workerId: s ? s.workerId : null, reply: msg.reply || null,
          tailoredPrompt: msg.tailoredPrompt || null, spec: msg.spec || null,
        }));
        log(`job ${msg.jobId}: đã lưu tailored_prompt (${data.chars} ký tự, JSON đặc tả: ${data.hasSpec ? "có" : "không"})`);
        if (s) setSlot(s, { step: "Chặng B: ChatGPT tạo Design theo prompt riêng" });
        return sendResponse({ ok: true, tailoredPrompt: data.tailoredPrompt });
      } catch (err) {
        log(`job ${msg.jobId}: không lưu được tailored_prompt: ${err.message}`);
        return sendResponse({ ok: false, error: err.message });
      }
    }
    sendResponse({ ok: true });
    if (msg && /^POD_QA_/.test(msg.type)) return onQaMessage(msg, tabId);
    const s = tabId ? slotByTab(tabId) : null;
    if (!msg || !msg.jobId || !s || s.jobId !== msg.jobId || s.state !== "busy") {
      if (msg && msg.type === "POD_JOB_RESULT" && msg.jobId) return rescueResult(msg, tabId, s);
      if (msg && msg.jobId) log(`bỏ qua tin nhắn ${msg.type} của job ${msg.jobId} (không còn chạy ở tab ${tabId})`);
      return;
    }
    if (msg.type === "POD_JOB_PROGRESS") {
      if (msg.conversationId && (s.convJob !== msg.jobId || s.conversationId !== msg.conversationId)) {
        setSlot(s, { conversationId: msg.conversationId, convJob: msg.jobId });
        log(`slot ${s.n}: job ${msg.jobId} chạy trong chat ${msg.conversationId}`);
      }
      if (msg.step !== s.step) setSlot(s, { step: msg.step, stepSince: Date.now() });
    } else if (msg.type === "POD_JOB_RESULT") {
      setSlot(s, { step: "Đang tải ảnh kết quả từ ChatGPT", stepSince: Date.now() });
      try {
        const image = await resultImage(msg, tabId);
        await endJob(s, { image });
      } catch (err) {
        await endJob(s, { error: err.message });
      }
    } else if (msg.type === "POD_JOB_ERROR") {
      await endJob(s, { error: msg.error || "Lỗi không rõ trên tab ChatGPT" }, ERROR_PAUSE_MS);
    } else if (msg.type === "POD_RATE_LIMITED") {
      await endJob(s, { error: msg.reason || "ChatGPT giới hạn tốc độ", rateLimited: true });
    }
  })();
  return true; // reply asynchronously
});

// A worker tab closed by hand: its job goes back to the queue.
chrome.tabs.onRemoved.addListener(async (tabId) => {
  await loadPool();
  const q = qaSlotByTab(tabId);
  if (q) {
    if (q.state === "busy" && q.jobId) await qaEndJob(q, { error: "Tab Gemini bị đóng giữa chừng" });
    if (pool.qaSlots[q.n] === q) setSlot(q, { tabId: null, fresh: false });
    return;
  }
  const s = slotByTab(tabId);
  if (!s) return;
  log(`slot ${s.n}: tab ${tabId} bị đóng`);
  if (s.state === "busy" && s.jobId) {
    await endJob(s, { error: "Tab ChatGPT bị đóng giữa chừng" });
  }
  setSlot(s, { tabId: null, windowId: null, fresh: false });
});

// ---- Gemini QA pool ----------------------------------------------------------
// A second, independent pool: Gemini tabs that grade finished designs
// (original mockup vs design on grey) and send the JSON verdict back.
// Tabs open only while pairs wait for QA (at most qaTabCount, default 2) and
// all close when none are left. Worker ids: "<profile>-q<n>".
const GEMINI_URL = "https://gemini.google.com/app";
const onGemini = (url) => (url || "").startsWith("https://gemini.google.com/");
// A pair normally takes 15–30 s (upload + answer). After 45 s the tab is
// taken as stuck: closed, replaced by a new one, the pair requeued (the web
// app gives up after 2 requeues; its own safety net is 50 s).
const QA_JOB_TIMEOUT_MS = 170 * 1000;  // upload + 2 answers of up to 75 s (strict QA JSON)
const QA_STEP_TIMEOUT_MS = 60 * 1000;    // opening / cleaning / claiming stuck this long → new tab
const QA_ROTATE_MS = 4000;               // active tab rotation in the QA window
const QA_FRESH_SETTLE_MS = 2500;         // after loading /app, before checking the chat is empty
const QA_RATE_LIMIT_PAUSE_MS = 60000;
const QA_LOGIN_PAUSE_MS = 60000;
const qaLocks = new Map();   // slot n → token of the running step (a replaced slot's late step can't unlock the new one)

function qaSlotByTab(tabId) {
  return Object.values(pool.qaSlots || {}).find((s) => s.tabId === tabId) || null;
}

function qaWanted(settings) {
  const busy = Object.values(pool.qaSlots).filter((s) => s.state === "busy").length;
  return Math.min(busy + (pool.queue.qaPending || 0), settings.qaTabCount);
}

// While ChatGPT still has photos waiting or in progress, more pairs will
// come soon: keep one Gemini tab open instead of closing and reopening it.
// Everything closes once the whole batch is through.
function qaAllowed(settings) {
  const designsComing = (pool.queue.pending || 0) + (pool.queue.processing || 0) > 0;
  return Math.max(qaWanted(settings), designsComing && settings.qaTabCount ? 1 : 0);
}

function surplusQaSlots(settings, also = null) {
  const slots = Object.values(pool.qaSlots);
  const extra = slots.length - qaAllowed(settings);
  if (extra <= 0) return [];
  return slots
    .filter((s) => s === also || (s.state === "idle" && !qaLocks.has(s.n)))
    .sort((a, b) => (a === also ? -1 : b === also ? 1 : b.n - a.n))
    .slice(0, extra);
}

function growQaSlots(settings, id) {
  const target = qaWanted(settings);
  let n = 1;
  while (Object.keys(pool.qaSlots).length < target) {
    while (pool.qaSlots[n]) n++;
    const notBefore = Math.max(Date.now(), pool.qaNextOpenAt || 0);
    pool.qaNextOpenAt = notBefore + 1500 + Math.round(Math.random() * 1000);
    pool.qaSlots[n] = { n, workerId: `${id}-q${n}`, state: "idle", fresh: false, lastJob: null, notBefore };
    log(`QA ${n}: thêm tab Gemini (${pool.queue.qaPending} cặp ảnh chờ chấm)`);
  }
  savePool();
}

async function closeQaSlot(s, why) {
  delete pool.qaSlots[s.n];
  savePool();
  log(`QA ${s.n}: đóng tab Gemini (${why})`);
  if (s.tabId) {
    try { await chrome.tabs.remove(s.tabId); } catch (_) { /* already closed */ }
  }
}

// Gemini tabs live in one small "POD QA" window of their own (unless turned
// off in the popup): there they are the visible tab of a visible window, so
// Gemini renders its answer, the image previews and the sent message. Behind
// the web app tab they are hidden and Gemini stalls ('{ "score":' only,
// "không đính kèm được ảnh", "hết thời gian gửi tin nhắn").
async function qaWindowAlive(id) {
  if (!id) return false;
  try { const w = await chrome.windows.get(id); return w && w.type === "normal"; } catch (_) { return false; }
}
async function openQaTabInWindow(url) {
  if (await qaWindowAlive(pool.qaWindowId)) {
    return chrome.tabs.create({ url, active: true, windowId: pool.qaWindowId });
  }
  let left, top;
  try {
    const main = pool.webAppWindowId ? await chrome.windows.get(pool.webAppWindowId) : null;
    if (main) { left = Math.max(0, main.left + main.width - 560); top = main.top + 60; }
  } catch (_) { /* default position */ }
  let win;
  try {
    win = await chrome.windows.create({ url, focused: false, type: "normal", width: 540, height: 760, left, top });
  } catch (_) {
    win = await chrome.windows.create({ url, focused: false, type: "normal", width: 540, height: 760 }); // position refused
  }
  pool.qaWindowId = win.id;
  savePool();
  log(`QA: mở cửa sổ riêng ${win.id} cho tab Gemini (để cửa sổ này hiện trên màn hình)`);
  return win.tabs[0];
}

async function openQaTab(s) {
  const settings = await getSettings();
  const tab = settings.qaSeparateWindow === false ? await openBesideWebApp(GEMINI_URL) : await openQaTabInWindow(GEMINI_URL);
  setSlot(s, { tabId: tab.id });
  try { await chrome.tabs.update(tab.id, { autoDiscardable: false }); } catch (_) { /* older Chrome */ }
  await qaChatReady(s);
  log(`QA ${s.n} (${s.workerId}): mở tab Gemini ${tab.id}`);
}

// Clean context: a new Gemini chat for every pair, at the plain
// https://gemini.google.com/app (never a Gem, whose instructions would force
// their own answer format).
const GEMINI_CLEAN_PATH = /^\/(u\/\d+\/)?app\/?$/;
async function qaFresh(s) {
  await chrome.tabs.update(s.tabId, { url: GEMINI_URL });
  await qaChatReady(s);
}

// After (re)loading /app: wait 2.5 s, then until the input box is there and
// the chat shows 0 messages (checked by the content script). Signed out
// (landing page, "Sign in" button) → fails at once with a clear message.
const QA_LOGIN_MSG = "Tài khoản Google chưa đăng nhập Gemini trên trình duyệt này";
async function qaChatReady(s, attempt = 1) {
  const tab = await waitForTabLoaded(s.tabId, onGemini, "Gemini");
  await sleep(QA_FRESH_SETTLE_MS);
  await ensureContentScript(s.tabId, "content_gemini_qa.js");
  const started = Date.now();
  let state = null;
  while (Date.now() - started < 20000) {
    chrome.tabs.sendMessage(s.tabId, { type: "POD_TICK" }).catch(() => {});
    state = await withTimeout(chrome.tabs.sendMessage(s.tabId, { type: "POD_QA_STATE" }), 3000, "tab Gemini").catch(() => null);
    if (state && state.login) throw new Error(QA_LOGIN_MSG);
    if (state && !GEMINI_CLEAN_PATH.test(state.path || "")) break;
    if (state && state.editor && state.messages === 0) return;
    await sleep(500);
  }
  const path = (state && state.path) || new URL(tab.url).pathname;
  const problem = !state ? "tab Gemini không phản hồi"
    : !GEMINI_CLEAN_PATH.test(path) ? `Gemini mở ${path} thay vì đoạn chat mới`
    : !state.editor ? "ô nhập Gemini chưa sẵn sàng" : `đoạn chat còn ${state.messages} tin nhắn cũ`;
  log(`QA ${s.n}: ${problem} (lần ${attempt})`);
  if (attempt >= 2) throw new Error(problem);
  await chrome.tabs.update(s.tabId, { url: GEMINI_URL });
  return qaChatReady(s, attempt + 1);
}

// Signed out of Gemini: one waiting pair gets the clear error on the web
// app (no retry), the tab pauses 60 s before trying again.
async function qaReportLogin(s, settings) {
  try {
    const job = await fetchNextQa(settings, s.workerId);
    if (!job) return;
    await api(settings, "/api/extension/qa-result", postJson({
      jobId: job.jobId, workerId: s.workerId, error: QA_LOGIN_MSG, fatal: true,
    }));
    log(`QA ${s.n}: ${QA_LOGIN_MSG} → báo lỗi cho cặp ${job.jobId}`);
  } catch (err) {
    log(`QA ${s.n}: không báo được lỗi đăng nhập: ${err.message}`);
  }
}

async function fetchNextQa(settings, workerId) {
  const query = new URLSearchParams({ version: VERSION, workerId, profileInstanceId: await profileId() });
  const reply = await api(settings, `/api/extension/next-qa-job?${query}`);
  if (typeof reply.qaPending === "number") pool.queue.qaPending = reply.qaPending;
  if (reply.locked) pool.lock = { activeProfile: reply.activeProfile };
  return reply.job;
}

async function qaRunSlot(s, settings) {
  const now = Date.now();
  if (s.state === "busy") return; // timeouts: qaWatchdog
  if (!settings.running || pool.lock || now < (s.pausedUntil || 0) || now < (s.notBefore || 0)) return;
  if (!(pool.queue.qaPending > 0)) return;
  if (now - (s.lastPoll || 0) < POLL_MS) return;

  if (!(await tabAlive(s.tabId))) {
    setSlot(s, { state: "opening", tabId: null, fresh: false, note: "Đang mở tab Gemini..." });
    await openQaTab(s);
    setSlot(s, { fresh: true });
  } else if (!s.fresh) {
    setSlot(s, { state: "cleaning", note: "Đang mở đoạn chat Gemini mới..." });
    await qaFresh(s);
    setSlot(s, { fresh: true });
  }

  if (pool.qaSlots[s.n] !== s) return; // replaced by qaFailover meanwhile
  setSlot(s, { state: "claiming", lastPoll: Date.now(), note: "Đang chờ cặp ảnh" });
  let job;
  try {
    job = await fetchNextQa(settings, s.workerId);
  } catch (err) {
    pool.webApp = { ok: false, error: err.message };
    setSlot(s, { state: "idle" });
    return;
  }
  if (!job) { setSlot(s, { state: "idle" }); return; }
  if (pool.qaSlots[s.n] !== s) {
    api(settings, "/api/extension/qa-result", postJson({ jobId: job.jobId, workerId: s.workerId, rateLimited: true,
      error: "tab đã được thay" })).catch(() => {}); // straight back to QA_PENDING, no retry used
    return;
  }
  log(`QA ${s.n} (${s.workerId}) nhận cặp ảnh ${job.jobId} [${job.fileName}]`);
  setSlot(s, { state: "busy", jobId: job.jobId, fileName: job.fileName, startedAt: Date.now(),
    step: "Đã nhận cặp ảnh", stepAt: Date.now(), fresh: false, note: null });
  try {
    await ensureContentScript(s.tabId, "content_gemini_qa.js");
    const reply = await withTimeout(
      chrome.tabs.sendMessage(s.tabId, { type: "POD_RUN_QA", job: { ...job, workerId: s.workerId } }), 5000, "giao cặp ảnh");
    if (!reply || !reply.accepted) throw new Error((reply && reply.reason) || "tab Gemini từ chối");
  } catch (err) {
    await qaEndJob(s, { error: `Không giao được cặp ảnh cho tab Gemini: ${err.message}` }, ERROR_PAUSE_MS);
  } finally {
    job = null; // free the two base64 images
  }
}

async function qaEndJob(s, { result, raw, error, rateLimited, fatal }, pauseMs = 0) {
  const jobId = s.jobId;
  if (!jobId) return;
  const settings = await getSettings();
  setSlot(s, { state: "cleaning", jobId: null, step: null, note: "Đang gửi kết quả QA..." });
  let ok = false;
  let message = error || null;
  try {
    const reply = await api(settings, "/api/extension/qa-result", postJson({
      jobId, workerId: s.workerId, result: result || null, raw: raw || null, error: error || null, rateLimited: !!rateLimited,
      fatal: !!fatal,
    }));
    ok = reply.qa === "QA_DONE";
    if (ok) pool.qaStats.done++; else if (!rateLimited) pool.qaStats.failed++;
    log(`QA ${s.n}: ${jobId} sau ${secs(s.startedAt)} →`, ok ? `${reply.verdict}${reply.regenerated ? " → ChatGPT tách lại" : ""}` : `${reply.qa} (${error || "không đọc được JSON"})`);
  } catch (err) {
    message = `Không gửi được kết quả QA về Web App: ${err.message}`;
    pool.qaStats.failed++;
    log(`QA ${s.n}: ${jobId}: ${message}`);
  }
  const login = /đăng nhập/i.test(error || "");
  setSlot(s, {
    lastJob: { jobId, ok, error: message, at: Date.now() },
    pausedUntil: Date.now() + (rateLimited ? QA_RATE_LIMIT_PAUSE_MS : login ? QA_LOGIN_PAUSE_MS : pauseMs),
    note: rateLimited ? "Gemini giới hạn — nghỉ 60s" : login ? "Chưa đăng nhập Gemini" : null,
  });
  await heartbeat(settings, await profileId(), true);
  if (pool.qaSlots[s.n] === s && surplusQaSlots(settings, s).includes(s)) {
    await closeQaSlot(s, pool.queue.qaPending ? "đủ tab cho số cặp còn lại" : "hết ảnh chờ chấm");
    return;
  }
  try {
    if (await tabAlive(s.tabId)) await qaFresh(s);
    setSlot(s, { fresh: true });
  } catch (err) {
    setSlot(s, { fresh: false });
  }
  setSlot(s, { state: "idle" });
}

async function onQaMessage(msg, tabId) {
  const s = tabId ? qaSlotByTab(tabId) : null;
  if (!s || !msg.jobId || s.jobId !== msg.jobId || s.state !== "busy") {
    if (msg.jobId) log(`bỏ qua ${msg.type} của cặp ${msg.jobId} (không còn chạy ở tab ${tabId})`);
    return;
  }
  if (msg.type === "POD_QA_PROGRESS") setSlot(s, { step: msg.step, stepAt: Date.now() });
  else if (msg.type === "POD_QA_RESULT") await qaEndJob(s, { result: msg.result, raw: msg.raw });
  else if (msg.type === "POD_QA_ERROR") {
    await qaEndJob(s, { error: msg.error || "Lỗi không rõ trên tab Gemini", rateLimited: !!msg.rateLimited,
      fatal: !!msg.login }, ERROR_PAUSE_MS);
  }
}

// Fast failover: a tab stuck on a pair (or on opening / cleaning) is closed
// and replaced by a fresh slot; the pair goes back to QA_PENDING. Runs every
// loop pass, independent of the slot's lock, so a hung step can't stop it.
async function qaFailover(s, reason) {
  if (pool.qaSlots[s.n] !== s) return;
  const jobId = s.state === "busy" ? s.jobId : null;
  pool.qaSlots[s.n] = { n: s.n, workerId: s.workerId, state: "idle", fresh: false, lastJob: s.lastJob,
    notBefore: Date.now() + 1000, stateSince: Date.now() };
  qaLocks.delete(s.n);
  savePool();
  log(`QA ${s.n}: ${reason} → đóng tab ${s.tabId}, mở tab mới${jobId ? `, trả cặp ${jobId} về hàng chờ` : ""}`);
  if (s.tabId) chrome.tabs.remove(s.tabId).catch(() => {});
  if (!jobId) return;
  pool.qaStats.failed++;
  try {
    const settings = await getSettings();
    const reply = await api(settings, "/api/extension/qa-result", postJson({
      jobId, workerId: s.workerId, result: null, raw: null, error: `Tab Gemini ${s.workerId}: ${reason}`, rateLimited: false,
    }));
    log(`QA ${s.n}: cặp ${jobId} → ${reply.qa}`);
  } catch (err) {
    log(`QA ${s.n}: không trả được cặp ${jobId} về hàng chờ: ${err.message}`);
  }
}

function qaWatchdog() {
  const now = Date.now();
  for (const s of Object.values(pool.qaSlots)) {
    if (s.state === "busy" && s.startedAt && now - s.startedAt > QA_JOB_TIMEOUT_MS) {
      qaFailover(s, `quá ${QA_JOB_TIMEOUT_MS / 1000}s không trả kết quả QA`);
    } else if (["opening", "cleaning", "claiming"].includes(s.state) && now - (s.stateSince || now) > QA_STEP_TIMEOUT_MS) {
      qaFailover(s, `kẹt ở bước "${s.note || s.state}" quá ${QA_STEP_TIMEOUT_MS / 1000}s`);
    }
  }
}

// Tab rotation: a background Gemini tab can be starved by Chrome (frozen
// timers, no animation frames). Every 4 s, a busy Gemini tab with no new step
// for 4 s is made the active tab for 300 ms, then the previous tab comes back.
// Only while the user looks at the web app or a worker tab (never while they
// browse something else in that window).
let lastRotate = 0;
let rotateIndex = 0;
const QA_FLICK_MS = 300;
async function qaRotate() {
  if (Date.now() - lastRotate < QA_ROTATE_MS) return;
  lastRotate = Date.now();
  const stalled = Object.values(pool.qaSlots).filter((s) => s.tabId && s.state === "busy"
    && Date.now() - (s.stepAt || s.startedAt || 0) >= QA_ROTATE_MS);
  if (!stalled.length) return;
  // Own QA window: show the busy tab that waited longest (stays shown until
  // the next turn; the user's own window is never touched).
  if (await qaWindowAlive(pool.qaWindowId)) {
    const inWindow = [];
    for (const q of stalled) {
      try { const tab = await chrome.tabs.get(q.tabId); if (tab.windowId === pool.qaWindowId) inWindow.push({ q, tab }); } catch (_) { /* gone */ }
    }
    const hidden = inWindow.filter((x) => !x.tab.active)
      .sort((a, b) => (a.q.stepAt || a.q.startedAt || 0) - (b.q.stepAt || b.q.startedAt || 0));
    if (hidden.length) {
      await chrome.tabs.update(hidden[0].q.tabId, { active: true }).catch(() => {});
      return;
    }
    if (inWindow.length) return;
  }
  if (!pool.webAppWindowId) return;
  const s = stalled[rotateIndex++ % stalled.length];
  try {
    const [current] = await chrome.tabs.query({ active: true, windowId: pool.webAppWindowId });
    const workerTabs = new Set(Object.values(pool.slots).concat(Object.values(pool.qaSlots)).map((x) => x.tabId));
    if (!current || !(current.id === pool.webAppTabId || workerTabs.has(current.id) || /^http:\/\/(localhost|127\.0\.0\.1)/.test(current.url || ""))) return;
    const tab = await chrome.tabs.get(s.tabId);
    if (tab.windowId !== pool.webAppWindowId || tab.active) return;
    await chrome.tabs.update(s.tabId, { active: true });
    await sleep(QA_FLICK_MS);
    await chrome.tabs.update(current.id, { active: true });
  } catch (_) { /* tab gone */ }
}

function qaLoopOnce(settings, id) {
  qaWatchdog();
  qaRotate().catch(() => {});
  if (pool.lock) {
    for (const s of Object.values(pool.qaSlots)) {
      if (s.state === "idle" && !qaLocks.has(s.n)) closeQaSlot(s, `profile ${pool.lock.activeProfile} đang chạy lô`);
    }
  } else if (settings.running) {
    growQaSlots(settings, id);
    for (const s of surplusQaSlots(settings)) closeQaSlot(s, pool.queue.qaPending ? "nhiều tab hơn số cặp ảnh" : "hết ảnh chờ chấm");
  }
  for (const s of Object.values(pool.qaSlots)) {
    if (qaLocks.has(s.n)) continue;
    const token = {};
    qaLocks.set(s.n, token);
    qaRunSlot(s, settings)
      .catch((err) => {
        log(`QA ${s.n}: ${err.message}`);
        const login = err.message === QA_LOGIN_MSG;
        setSlot(s, { state: s.state === "busy" ? "busy" : "idle", fresh: false, note: err.message,
          pausedUntil: Date.now() + (login ? QA_LOGIN_PAUSE_MS : ERROR_PAUSE_MS) });
        if (login && s.state !== "busy") qaReportLogin(s, settings);
      })
      .finally(() => { if (qaLocks.get(s.n) === token) qaLocks.delete(s.n); });
  }
}

// ---- start / pause ---------------------------------------------------------
async function startPool() {
  const id = await profileId();
  await chrome.storage.local.set({ running: true });
  for (const s of Object.values(pool.slots)) s.pausedUntil = 0;
  pool.nextOpenAt = 0;
  savePool();
  lastHeartbeat = 0; // learn the queue size right away
  log(`bắt đầu: tab mở theo số ảnh đang chờ (tối đa ${(await getSettings()).tabCount}), profile ${id}`);
  loop();
  return { ok: true };
}

// From the web app page (content_webapp.js): new images were queued. Resume
// even if paused, take the single-profile lock for this Chrome profile, and
// look at the queue now instead of at the next poll.
async function wakeUp(webAppUrl) {
  const settings = await getSettings();
  const same = (u) => String(u || "").replace("://localhost", "://127.0.0.1").replace(/\/+$/, "");
  if (webAppUrl && same(webAppUrl) !== same(settings.webAppUrl)) {
    log(`đánh thức từ ${webAppUrl}, nhưng Web App URL trong cài đặt là ${settings.webAppUrl} — bỏ qua`);
    return { ok: false, reason: "web_app_url_mismatch" };
  }
  const wasRunning = settings.running;
  await chrome.storage.local.set({ running: true });
  log(wasRunning ? "Web App báo có ảnh mới → kiểm tra hàng đợi ngay" : "Web App báo có ảnh mới → tự chạy lại (đang tạm dừng)");
  await heartbeat({ ...settings, running: true }, await profileId(), true, true);
  loop();
  loopOnce().catch((err) => log("wake:", err.message));
  return { ok: true, running: true, pending: pool.queue.pending, locked: !!pool.lock };
}

async function pausePool() {
  await chrome.storage.local.set({ running: false });
  log("tạm dừng: không nhận job mới (job đang chạy vẫn làm xong)");
  return { ok: true };
}

// ---- "📥 Lấy lại ảnh" ----------------------------------------------------------
// The web app asks for the finished image of a design straight from the
// ChatGPT chat(s) it ran in. Any ChatGPT tab of this profile reads it through
// ChatGPT's own data API (same origin, its login) — no new generation — and
// the image is handed in as a late result.
const REFETCH_TIMEOUT_MS = 60 * 1000;
const refetchInFlight = new Set();

async function refetchTab() {
  const slotTabs = Object.values(pool.slots).map((s) => s.tabId).filter(Boolean);
  const tabs = await chrome.tabs.query({ url: ["https://chatgpt.com/*", "https://chat.openai.com/*"] });
  const ordered = [...tabs.filter((t) => slotTabs.includes(t.id)), ...tabs.filter((t) => !slotTabs.includes(t.id))];
  for (const tab of ordered) {
    if (tab.discarded) continue;
    try {
      await ensureContentScript(tab.id);
      return tab.id;
    } catch (_) { /* next tab */ }
  }
  return null;
}

async function runRefetches(settings, list) {
  const id = await profileId();
  const workerId = `${id}-r`;
  for (const req of list) {
    if (refetchInFlight.has(req.jobId)) continue;
    refetchInFlight.add(req.jobId);
    (async () => {
      const report = (state, error) => api(settings, "/api/extension/refetch-status",
        postJson({ jobId: req.jobId, workerId, state, error: error || null })).catch(() => {});
      try {
        await report("running");
        const tabId = await refetchTab();
        if (!tabId) throw new Error("Không có tab ChatGPT nào mở để đọc lại ảnh (hãy mở chatgpt.com)");
        log(`lấy lại ảnh job ${req.jobId}: đọc ${req.conversations.length} chat qua tab ${tabId}`);
        const reply = await withTimeout(chrome.tabs.sendMessage(tabId, {
          type: "POD_REFETCH", jobId: req.jobId, conversations: req.conversations,
        }), REFETCH_TIMEOUT_MS, "tab đọc lại ảnh");
        if (!reply || (!reply.dataUrl && !reply.imageUrl)) throw new Error((reply && reply.error) || "tab không trả ảnh");
        const image = await resultImage(reply, tabId);
        const done = await api(settings, "/api/extension/submit-result",
          postJson({ jobId: req.jobId, workerId, image, late: true }));
        log(`lấy lại ảnh job ${req.jobId}: OK (chat ${reply.conversationId}) → ${done && done.status}`);
      } catch (err) {
        log(`lấy lại ảnh job ${req.jobId} lỗi: ${err.message}`);
        await report("failed", err.message);
      } finally {
        refetchInFlight.delete(req.jobId);
      }
    })();
  }
}

// ---- a new batch paused the old designs: tabs still on them stop at once ----
function stopPausedJobs(jobIds) {
  for (const s of Object.values(pool.slots)) {
    if (s.state === "busy" && jobIds.includes(s.jobId)) {
      log(`slot ${s.n}: Design ${s.jobId} đã bị tạm dừng (lô mới) → đóng tab, mở tab sạch cho lô mới`);
      closeSlot(s, "Design bị tạm dừng vì lô mới");
    }
  }
  for (const q of Object.values(pool.qaSlots)) {
    if (q.state === "busy" && jobIds.includes(q.jobId)) {
      log(`QA ${q.n}: cặp ${q.jobId} đã bị tạm dừng (lô mới) → đóng tab Gemini`);
      qaLocks.delete(q.n);
      closeQaSlot(q, "cặp QA bị tạm dừng vì lô mới");
    }
  }
}

// ---- heartbeat -------------------------------------------------------------
let lastHeartbeat = 0;

// Tells the web app this extension is here (also while paused); the reply
// carries the queue size (sizes the pool) and the single-profile lock.
async function heartbeat(settings, id, force = false, takeover = false) {
  const every = settings.running ? HEARTBEAT_RUNNING_MS : HEARTBEAT_MS;
  if (!force && Date.now() - lastHeartbeat < every) return;
  lastHeartbeat = Date.now();
  const slots = Object.values(pool.slots);
  try {
    const reply = await api(settings, "/api/extension/heartbeat", postJson({
      profileId: id,
      profileInstanceId: id,
      version: VERSION,
      running: !!settings.running,
      tabCount: settings.tabCount,
      busyTabs: slots.concat(Object.values(pool.qaSlots || {})).filter((s) => s.state === "busy").length,
      takeover,
      // The designs this profile's tabs really hold, and the step each is on:
      // the web app logs step timings and hands an abandoned design to
      // another tab right away instead of after the 5.5 min timeout.
      qaJobs: Object.values(pool.qaSlots || {}).filter((q) => q.state === "busy" && q.jobId).map((q) => q.jobId),
      activeJobs: slots.flatMap((s) => {
        const jobId = s.state === "busy" ? s.jobId : s.submittingJobId;
        return jobId ? [{ jobId, workerId: s.workerId, step: s.step || null,
          stepSeconds: s.stepSince ? Math.round((Date.now() - s.stepSince) / 1000) : null,
          conversationId: s.convJob === jobId ? s.conversationId || null : null }] : [];
      }),
    }));
    pool.webApp = { ok: true, error: null };
    if (typeof reply.pending === "number") pool.queue = { ...pool.queue, pending: reply.pending, at: Date.now() };
    if (typeof reply.qaPending === "number") pool.queue.qaPending = reply.qaPending;
    if (typeof reply.processing === "number") pool.queue.processing = reply.processing;
    if (Array.isArray(reply.refetch) && reply.refetch.length) runRefetches(settings, reply.refetch);
    if (Array.isArray(reply.stop) && reply.stop.length) stopPausedJobs(reply.stop);
    const wasLocked = !!pool.lock;
    pool.lock = reply.locked ? { activeProfile: reply.activeProfile } : null;
    if (pool.lock && !wasLocked) log(`profile Chrome khác (${reply.activeProfile}) đang chạy lô → profile này không nhận việc`);
  } catch (err) {
    pool.webApp = { ok: false, error: err.message };
  }
  savePool();
}

// ---- main loop -------------------------------------------------------------
let loopRunning = false;
let lastTick = 0;

async function loopOnce() {
  await loadPool();
  const settings = await getSettings();
  const id = await profileId();
  // No web app tab in this profile: no polling at all (another profile may
  // be the one in use). Work already running is only watched until done.
  const webTab = await findWebAppTab(settings);
  if (!webTab) {
    if (!pool.noWebApp) log("không có tab Web App trong Chrome này → không nhận việc");
    pool.noWebApp = true;
    pool.webApp = { ok: false, error: "Chưa mở tab Web App trong Chrome này" };
    qaWatchdog();
    tickBusyTabs();
    savePool();
    return;
  }
  if (pool.noWebApp) log(`tab Web App ${webTab.id} đang mở → nhận việc`);
  pool.noWebApp = false;
  pool.webAppWindowId = webTab.windowId;
  await heartbeat(settings, id);
  if (pool.lock) {
    // Another Chrome profile runs the pool: close this profile's idle tabs.
    for (const s of Object.values(pool.slots)) {
      if (s.state === "idle" && !slotLocks.has(s.n)) closeSlot(s, `profile ${pool.lock.activeProfile} đang chạy lô`);
    }
  } else if (settings.running) {
    growSlots(settings, id);
    for (const s of surplusSlots(settings)) {
      closeSlot(s, pool.queue.pending ? "nhiều tab hơn số ảnh" : "hết ảnh trong hàng đợi");
    }
  }
  for (const s of Object.values(pool.slots)) {
    if (slotLocks.has(s.n)) continue;
    slotLocks.add(s.n);
    runSlot(s, settings)
      .catch((err) => {
        log(`slot ${s.n}: ${err.message}`);
        setSlot(s, { state: s.state === "busy" ? "busy" : "idle", fresh: false, note: err.message,
          pausedUntil: Date.now() + ERROR_PAUSE_MS });
      })
      .finally(() => slotLocks.delete(s.n));
  }
  qaLoopOnce(settings, id);
  tickBusyTabs();
}

// Wake the busy tabs up: their own timers may be throttled.
function tickBusyTabs() {
  if (Date.now() - lastTick >= TICK_MS) {
    lastTick = Date.now();
    // Every Gemini tab (busy or not) is pinged: keeps it from being frozen.
    for (const s of Object.values(pool.slots).concat(Object.values(pool.qaSlots))) {
      if ((s.state === "busy" || (s.tabId && pool.qaSlots[s.n] === s)) && s.tabId) {
        chrome.tabs.sendMessage(s.tabId, { type: "POD_TICK" }).catch(() => {});
      }
    }
  }
}

// MV3 service workers stop after ~30 s without extension events. Each pass
// calls chrome.storage, which keeps the worker alive while the loop runs;
// the 30 s alarm restarts the loop if Chrome stopped the worker anyway.
async function loop() {
  if (loopRunning) return;
  loopRunning = true;
  try {
    while (true) {
      try {
        await loopOnce();
      } catch (err) {
        log("vòng lặp lỗi:", err);
      }
      await chrome.storage.session.set({ lastTick: Date.now() });
      await sleep(LOOP_MS);
    }
  } finally {
    loopRunning = false;
  }
}

chrome.alarms.create("pod-keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === "pod-keepalive") loop();
});
// Always on after a browser restart (a Pause doesn't outlive the session).
chrome.runtime.onStartup.addListener(async () => {
  await chrome.storage.local.set({ running: true });
  loop();
});
// Extension installed / updated / reloaded: the scripts in the ChatGPT and
// Gemini tabs already open are now cut off ("Extension context
// invalidated"). Their jobs go back to the queue, then every such tab is
// reloaded so it gets the new script.
const WORKER_SITES = ["https://chatgpt.com/*", "https://chat.openai.com/*", "https://gemini.google.com/*"];
async function refreshOldTabs() {
  await loadPool();
  const settings = await getSettings();
  for (const s of Object.values(pool.slots)) {
    if (s.state === "busy" && s.jobId) {
      await api(settings, "/api/extension/release", postJson({ jobId: s.jobId, workerId: s.workerId, reason: "Extension vừa reload" }))
        .catch(() => {});
      log(`slot ${s.n}: job ${s.jobId} trả về hàng đợi (Extension reload)`);
    }
    setSlot(s, { state: "idle", jobId: null, step: null, fresh: false, note: null });
  }
  for (const q of Object.values(pool.qaSlots)) {
    if (q.state === "busy" && q.jobId) {
      await api(settings, "/api/extension/qa-result", postJson({
        jobId: q.jobId, workerId: q.workerId, error: "Extension vừa reload", rateLimited: true,
      })).catch(() => {});
    }
    setSlot(q, { state: "idle", jobId: null, step: null, fresh: false, note: null });
  }
  savePool();
  // The pool state may be gone with the reload: the server knows which
  // jobs this profile's tabs held.
  try {
    const reply = await api(settings, "/api/extension/release-profile",
      postJson({ profileInstanceId: await profileId(), reason: "Extension vừa reload" }));
    const n = reply.released.length + (reply.qaReleased || []).length;
    if (n) log(`Extension reload: trả ${n} job đang làm dở về hàng đợi`);
  } catch (err) {
    log("không báo được Web App để trả job:", err.message);
  }
  // Tabs the pool still knows: reloaded and kept. Worker tabs it lost track
  // of (the pool state goes with a reload): closed — the pool opens fresh
  // ones next to the web app. Any other ChatGPT / Gemini tab: reloaded.
  const known = new Set([...Object.values(pool.slots), ...Object.values(pool.qaSlots)].map((s) => s.tabId).filter(Boolean));
  let reloaded = 0, closed = 0;
  for (const tab of await chrome.tabs.query({ url: WORKER_SITES })) {
    if (!known.has(tab.id) && await isWorkerTab(tab.id)) {
      await chrome.tabs.remove(tab.id).catch(() => {});
      closed++;
    } else {
      await chrome.tabs.reload(tab.id).catch(() => {});
      reloaded++;
    }
  }
  if (reloaded + closed) log(`Extension reload: tải lại ${reloaded} tab ChatGPT / Gemini, đóng ${closed} tab worker cũ`);
}

// A tab the extension's pool opened: marked by its content script, or (older
// builds) the "🤖 POD Worker <id> v…" status bar of a tab that ran a job.
async function isWorkerTab(tabId) {
  try {
    const [res] = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => !!document.documentElement.dataset.podWorker ||
        [...document.querySelectorAll("body > div")].some((el) => /POD Worker \S+-q?\d+ v/.test(el.textContent || "")),
    });
    return !!(res && res.result);
  } catch (_) {
    return false; // cannot look inside (discarded tab…): treat as the user's own tab
  }
}

chrome.runtime.onInstalled.addListener(async (details) => {
  await chrome.storage.local.set({ lastInstalled: { reason: details.reason, at: Date.now() } });
  if (details.reason === "install" || details.reason === "update") {
    await refreshOldTabs().catch((err) => {
      log("tải lại tab cũ lỗi:", err.message);
      chrome.storage.local.set({ lastRefreshError: err.message });
    });
  }
  const { webAppUrl: savedUrl } = await chrome.storage.local.get("webAppUrl");
  if (POD_OLD_DEFAULT_WEBAPP_URLS.includes(String(savedUrl || "").trim().replace(/\/+$/, ""))) {
    await chrome.storage.local.remove("webAppUrl");
    log(`đã chuyển Web App URL sang ${POD_DEFAULTS.webAppUrl}`);
  }
  const { prompt } = await chrome.storage.local.get("prompt");
  if (POD_OLD_DEFAULT_PROMPTS.includes(prompt)) {
    await chrome.storage.local.remove("prompt");
    log("đã cập nhật prompt mặc định mới");
  }
  // Settings of earlier builds that no longer exist.
  await chrome.storage.local.remove(["autoWorker", "separateWindows"]);
  // Install, update or reload: always on.
  await chrome.storage.local.set({ running: true });
  // Web app pages already open get the bridge without a page reload.
  for (const tab of await chrome.tabs.query({ url: ["http://localhost/*", "http://127.0.0.1/*"] })) {
    chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content_webapp.js"] }).catch(() => {});
  }
  loop();
});
loop();
