// Gemini QA worker: content script on gemini.google.com.
//
// For each QA pair from background.js (POD_RUN_QA):
//   1. attach BOTH images at once (1_mockup_goc.jpg + 2_design_da_tach.png)
//      by paste → drop → file input, type the QA prompt and send;
//   2. wait until Gemini's answer is finished (Stop button gone, the copy /
//      thumbs buttons under it, no JSON brace left open);
//   3. extract the JSON object {"score", "status", "textNote", "visualNote",
//      "summaryVi"} from the last answer and report it (POD_QA_RESULT).
//
// Gemini's markup changes over time: every element is found through the
// selector lists in SEL (first match wins). Every step is logged as
// "[POD Gemini QA]" in this tab's console (Cmd+Option+J).

(() => {
  if (window.__podGeminiQa) return; // injected twice (manifest + executeScript)
  window.__podGeminiQa = true;

  const SEL = {
    editor: [
      'rich-textarea .ql-editor[contenteditable="true"]',
      'rich-textarea [contenteditable="true"]',
      'div.ql-editor[contenteditable="true"]',
      '[contenteditable="true"][role="textbox"]',
    ],
    sendButton: [
      'button.send-button:not(.stop)',
      'button[data-test-id="send-button"]',
      'button[aria-label="Send message"]',
      'button[aria-label*="Send" i]',
      'button[aria-label*="Gửi"]',
    ],
    stopButton: [
      'button.send-button.stop',
      'button[aria-label="Stop response"]',
      'button[aria-label*="Stop" i]',
      'button[aria-label*="Dừng"]',
    ],
    fileInput: ['input[type="file"]'],
    uploadPreview: [
      'uploader-file-preview',
      '[data-test-id="file-preview"]',
      '.file-preview-container',
      'img[src^="blob:"]',
      'img[src^="data:image"]',
    ],
    uploadBusy: ['mat-progress-bar', '[role="progressbar"]', '.uploading', '.loading-spinner'],
    userQuery: ['user-query', '[data-test-id="user-query"]'],
    response: ['model-response', '[data-test-id="model-response"]', '.model-response'],
    responseText: ['message-content', '.markdown', '.model-response-text'],
    // Shown under an answer only once Gemini has finished writing it.
    responseDone: [
      'message-actions', 'copy-button', 'thumb-up-button',
      '[data-test-id="copy-button"]', 'button[aria-label*="Copy" i]', 'button[aria-label*="Sao chép"]',
      'button[aria-label*="Good response" i]', 'button[aria-label*="Câu trả lời hay"]',
    ],
  };
  // background.js gives up on a pair after 45 s (closes this tab, opens a
  // new one, requeues the pair), so every step here fits in that budget.
  const TIMEOUTS = {
    editor: 15000,      // background.js already waited for the page and the input box
    preview: 8000,      // per attach method
    uploaded: 20000,    // both thumbnails shown, no spinner, Send enabled
    sendReady: 15000,
    resend: 3000,       // no user message 3 s after Send → click Send once more
    sent: 6000,
    answer: 75000,      // per answer (first + follow-up): the strict QA JSON lists every defect
  };
  const STABLE_MS = 1500;           // a finished answer stays unchanged this long
  // Without Gemini's "finished" buttons: a prose answer must stay unchanged
  // this long (a background tab is throttled: Gemini can pause for seconds
  // mid-answer), and a JSON that is still open ("{ "score": ...") is never
  // taken as finished.
  const NO_JSON_STABLE_MS = 8000;
  const RATE_LIMIT_TEXT =
    /(reached (your|the) (limit|quota)|too many requests|try again later|quota exceeded|đã đạt (đến )?giới hạn|thử lại sau)/i;
  const VERSION = chrome.runtime.getManifest().version;
  // Used when the web app sends no follow-up prompt (older server).
  const DEFAULT_FOLLOWUP =
    'SYSTEM OVERRIDE: Your previous reply was not valid JSON. Convert your evaluation into ONLY this JSON object ' +
    '(notes in Vietnamese), nothing before or after: {"score": 85, "status": "PASS", "textNote": "...", ' +
    '"visualNote": "...", "summaryVi": "..."}';
  // A clean new chat: /app (or /u/<n>/app with several Google accounts),
  // never a Gem (/gem/...) whose own instructions force another format.
  const FOLLOWUP_MARK = "\n\n=== FOLLOW-UP ANSWER ===\n\n"; // same marker in backend/main.py
  const CLEAN_CHAT_PATH = /^\/(u\/\d+\/)?app\/?$/;

  const t0 = Date.now();
  const log = (...args) => console.log(`[POD Gemini QA +${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...args);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ---- DOM helpers -----------------------------------------------------------
  const isVisible = (el) => !!el && el.isConnected && el.getClientRects().length > 0;
  function queryAll(selectors, root = document) {
    const found = [];
    for (const sel of selectors) for (const el of root.querySelectorAll(sel)) if (!found.includes(el)) found.push(el);
    return found;
  }
  function query(selectors, root = document) {
    for (const sel of selectors) {
      const el = [...root.querySelectorAll(sel)].find(isVisible);
      if (el) return el;
    }
    return null;
  }
  const insideChat = (el) => !!el.closest(SEL.userQuery.concat(SEL.response).join(","));

  // Background tabs get throttled timers: background.js sends POD_TICK every
  // 2 s, which re-runs every pending check.
  const tickListeners = new Set();
  function waitFor(check, { timeout, label }) {
    return new Promise((resolve, reject) => {
      let finished = false;
      const finish = (value, error) => {
        if (finished) return;
        finished = true;
        observer.disconnect();
        clearInterval(interval);
        clearTimeout(timer);
        tickListeners.delete(tick);
        error ? reject(error) : resolve(value);
      };
      const tick = () => {
        try {
          const value = check();
          if (value) finish(value);
        } catch (err) {
          finish(null, err);
        }
      };
      const observer = new MutationObserver(tick);
      observer.observe(document.documentElement, { childList: true, subtree: true, characterData: true, attributes: true });
      const interval = setInterval(tick, 500);
      const timer = setTimeout(() => finish(null, new Error(`Hết thời gian chờ: ${label}`)), timeout);
      tickListeners.add(tick);
      tick();
    });
  }

  // ---- status bar ------------------------------------------------------------
  let bar = null;
  function status(text, level = "info") {
    if (!bar) {
      bar = document.createElement("div");
      Object.assign(bar.style, {
        position: "fixed", top: "0", left: "50%", transform: "translateX(-50%)", zIndex: 2147483647,
        padding: "4px 12px", borderRadius: "0 0 8px 8px", font: "12px/1.4 -apple-system, sans-serif",
        color: "#fff", maxWidth: "70vw", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis",
        pointerEvents: "none",
      });
      document.documentElement.appendChild(bar);
    }
    bar.style.background = level === "error" ? "#dc2626" : level === "ok" ? "#059669" : "#7c3aed";
    bar.textContent = `🧪 POD QA ${currentWorker || ""} v${VERSION}: ${text}`;
  }

  let currentJobId = null;
  let currentWorker = null;
  function progress(step) {
    log(`[bước] ${step}`);
    status(step);
    chrome.runtime.sendMessage({ type: "POD_QA_PROGRESS", jobId: currentJobId, step }).catch(() => {});
  }

  // ---- step 1: attach the two images, type the prompt, send --------------------
  function base64ToFile(base64, type, name) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new File([bytes], name, { type, lastModified: Date.now() });
  }
  // One per attached image: a preview container and the <img> inside it are
  // ONE image (counting both made 1 image look like 2 → Send too early).
  const previewEls = () => {
    const all = queryAll(SEL.uploadPreview).filter((el) => isVisible(el) && !insideChat(el));
    return all.filter((el) => !all.some((other) => other !== el && other.contains(el)));
  };
  const countPreviews = () => previewEls().length;
  const LOGIN_MSG = "Tài khoản Google chưa đăng nhập Gemini trên trình duyệt này";
  // Signed in = Gemini's prompt box is there (on /app, /u/0/app, /u/1/app...:
  // CLEAN_CHAT_PATH accepts every account index).
  const LOGIN_WAIT_MS = 10000;
  const promptBox = () => query(SEL.editor) || query(["rich-textarea", 'div[contenteditable="true"]', "textarea"]);
  // Only a big "Sign in" button in the middle of the page counts (the account
  // switcher's "Add account" / header links are not a signed-out page).
  const bigSignInOnly = () => [...document.querySelectorAll("a, button")].some((el) => {
    if (!isVisible(el) || !/^\s*(sign in|đăng nhập)\s*$/i.test(el.textContent || "")) return false;
    const r = el.getBoundingClientRect();
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    return r.width >= 80 && r.height >= 32 && Math.abs(cx - innerWidth / 2) < innerWidth * 0.2
      && cy > innerHeight * 0.2 && cy < innerHeight * 0.8;
  });
  // Decided only after waiting LOGIN_WAIT_MS with no prompt box at all.
  const signedOut = (waitedMs) => !promptBox() && waitedMs >= LOGIN_WAIT_MS
    && (/(^|\.)accounts\.google\.com$/.test(location.hostname) || bigSignInOnly());
  function transfer(files) {
    const dt = new DataTransfer();
    for (const f of files) dt.items.add(f);
    return dt;
  }
  const attachMethods = {
    paste(editor, files) {
      editor.focus();
      editor.dispatchEvent(new ClipboardEvent("paste", { clipboardData: transfer(files), bubbles: true, cancelable: true }));
      return true;
    },
    drop(editor, files) {
      const dt = transfer(files);
      for (const type of ["dragenter", "dragover", "drop"]) {
        editor.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
      }
      return true;
    },
    fileInput(_editor, files) {
      const input = queryAll(SEL.fileInput).find((el) => !el.disabled);
      if (!input) return false;
      input.files = transfer(files).files;
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
      return true;
    },
  };

  // Both files in one go; if a method takes only one of them, the other is
  // added on its own with the same method.
  async function attachBoth(editor, files) {
    const start = countPreviews();
    for (const [name, attach] of Object.entries(attachMethods)) {
      const before = countPreviews();
      if (!attach(editor, files)) { log(`cách "${name}": không áp dụng được`); continue; }
      try {
        await waitFor(() => countPreviews() > before, { timeout: TIMEOUTS.preview, label: "ảnh xem trước" });
      } catch (err) {
        log(`cách "${name}" thất bại: ${err.message}`);
        continue;
      }
      await sleep(800);
      if (countPreviews() - before < files.length) {
        log(`cách "${name}": mới nhận ${countPreviews() - before}/${files.length} ảnh → thêm ảnh còn lại`);
        attach(editor, files.slice(countPreviews() - before));
        await waitFor(() => countPreviews() - before >= files.length, { timeout: TIMEOUTS.preview, label: "ảnh thứ 2" })
          .catch(() => {});
      }
      if (countPreviews() - start >= files.length) {
        log(`cách "${name}": đã đính kèm ${files.length} ảnh, chờ tải lên xong...`);
        await waitFor(() => countPreviews() - start >= files.length && !uploadBusy() && previewsLoaded(),
          { timeout: TIMEOUTS.uploaded, label: "tải 2 ảnh lên Gemini" });
        return;
      }
    }
    throw new Error(`Không đính kèm được đủ 2 ảnh vào Gemini (mới có ${countPreviews() - start})`);
  }

  const uploadBusy = () => queryAll(SEL.uploadBusy).some((el) => isVisible(el) && !insideChat(el));
  // Thumbnails really rendered (an <img> inside a preview must have loaded).
  const previewsLoaded = () => previewEls()
    .every((el) => { const img = el.tagName === "IMG" ? el : el.querySelector("img"); return !img || (img.complete && img.naturalWidth > 0); });
  const messageCount = () => queryAll(SEL.userQuery).length + queryAll(SEL.response).length;

  // The WHOLE prompt must be in the box: checking only its first words let a
  // prompt whose end (the JSON schema with "score") was lost go out, and
  // Gemini then answered with its own JSON describing the images, no score.
  const squash = (t) => String(t || "").replace(/\s+/g, "");
  const boxText = (editor) => editor.innerText || editor.textContent || "";
  function promptComplete(editor, prompt) {
    const have = squash(boxText(editor));
    const want = squash(prompt);
    return have.length >= want.length && have.includes(want.slice(0, 40)) && have.includes(want.slice(-40));
  }
  const fillMethods = {
    insertText(editor, prompt) { return document.execCommand("insertText", false, prompt); },
    paste(editor, prompt) {
      const dt = new DataTransfer();
      dt.setData("text/plain", prompt);
      editor.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
      return true;
    },
    setText(editor, prompt) {
      editor.textContent = prompt;
      editor.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: prompt }));
      return true;
    },
  };
  async function typePrompt(editor, prompt) {
    for (const [name, fill] of Object.entries(fillMethods)) {
      editor.focus();
      document.execCommand("selectAll", false);
      document.execCommand("delete", false);
      try { fill(editor, prompt); } catch (err) { log(`cách "${name}" lỗi: ${err.message}`); continue; }
      try {
        await waitFor(() => promptComplete(editor, prompt), { timeout: 3000, label: "điền đủ prompt" });
        log(`đã điền đủ prompt (${prompt.length} ký tự, cách "${name}")`);
        return;
      } catch (_) {
        log(`cách "${name}": ô nhập chỉ có ${squash(boxText(editor)).length}/${squash(prompt).length} ký tự → thử cách khác`);
      }
    }
    throw new Error(`Không điền đủ prompt QA vào ô nhập Gemini (${squash(boxText(editor)).length}/${squash(prompt).length} ký tự)`);
  }

  const sendButtonReady = () => {
    const btn = query(SEL.sendButton);
    return btn && !btn.disabled && btn.getAttribute("aria-disabled") !== "true" ? btn : null;
  };

  // Send only when: the expected thumbnails are all there and loaded, no
  // upload spinner, the Send button enabled. No user message 3 s after the
  // click → click Send once more, then Enter as the last resort.
  async function send(editor, expectPreviews = 0, prompt = null) {
    const usersBefore = queryAll(SEL.userQuery).length;
    const responsesBefore = queryAll(SEL.response).length;
    const previewsBefore = countPreviews();
    // Sent = the message shows in the chat, Gemini started answering (Stop
    // button / a new answer), or the box was emptied and the thumbnails left
    // it (a hidden tab may not render the message yet). Never click Send
    // again once one of these is true: that would send the pair twice.
    const sent = () => queryAll(SEL.userQuery).length > usersBefore ||
      queryAll(SEL.response).length > responsesBefore || !!query(SEL.stopButton) ||
      (!squash(boxText(editor)) && (previewsBefore === 0 || countPreviews() < previewsBefore));
    let btn = await waitFor(() => (countPreviews() >= expectPreviews && !uploadBusy() && previewsLoaded()
      ? sendButtonReady() : null), { timeout: TIMEOUTS.sendReady, label: `nút Gửi sẵn sàng (${expectPreviews} ảnh tải xong)` });
    await sleep(300);
    // Last check right before sending: the page may have changed the box
    // while the images finished uploading.
    if (prompt && !promptComplete(editor, prompt)) {
      log(`trước khi Gửi: prompt trong ô bị thiếu (${squash(boxText(editor)).length}/${squash(prompt).length} ký tự) → điền lại`);
      await typePrompt(editor, prompt);
      btn = await waitFor(sendButtonReady, { timeout: TIMEOUTS.sendReady, label: "nút Gửi sẵn sàng" });
    }
    btn.click();
    try {
      await waitFor(sent, { timeout: TIMEOUTS.resend, label: "tin nhắn hiện lên" });
      return;
    } catch (_) {
      log("3s sau khi bấm Gửi chưa thấy tin nhắn → bấm Gửi lần nữa");
      const again = sendButtonReady();
      if (again) again.click();
    }
    try {
      await waitFor(sent, { timeout: TIMEOUTS.sent, label: "gửi tin nhắn" });
    } catch (_) {
      editor.focus();
      editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true }));
      await waitFor(sent, { timeout: TIMEOUTS.sent, label: "gửi tin nhắn" });
    }
  }

  // ---- step 2: read the answer -------------------------------------------------
  function extractJson(text) {
    text = String(text || "").replace(/```json/gi, "```");
    const blocks = [];
    let depth = 0, start = -1;
    for (let i = 0; i < text.length; i++) {
      if (text[i] === "{") { if (depth === 0) start = i; depth++; }
      else if (text[i] === "}" && depth) { depth--; if (depth === 0 && start >= 0) blocks.push(text.slice(start, i + 1)); }
    }
    for (const block of blocks.reverse()) {
      try {
        const data = JSON.parse(block);
        if (data && typeof data === "object" && "score" in data) return data;
      } catch (_) { /* not JSON */ }
    }
    return null;
  }

  // Braces still open (outside strings): Gemini is still writing the JSON.
  function jsonStillOpen(text) {
    let depth = 0, inString = false, escaped = false;
    for (const ch of String(text || "")) {
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === "\\") escaped = true;
        else if (ch === '"') inString = false;
      } else if (ch === '"') inString = true;
      else if (ch === "{") depth++;
      else if (ch === "}" && depth) depth--;
    }
    return depth > 0;
  }

  function responseFinished(response) {
    const scope = response.closest(".conversation-container") || response.parentElement || response;
    return SEL.responseDone.some((sel) => {
      try { return [...scope.querySelectorAll(sel)].some((el) => response.contains(el) || !el.closest(SEL.response.join(","))); }
      catch (_) { return false; }
    });
  }

  function answerText(response) {
    const parts = queryAll(SEL.responseText, response);
    const el = parts.length ? parts[parts.length - 1] : response;
    return (el.innerText || el.textContent || "").trim();
  }

  function rateLimitMessage() {
    const responses = queryAll(SEL.response);
    const last = responses[responses.length - 1];
    const texts = [last ? answerText(last) : "", ...[...document.querySelectorAll('[role="alert"], snack-bar-container, .mat-mdc-snack-bar-label')]
      .map((el) => el.textContent || "")];
    const hit = texts.find((t) => RATE_LIMIT_TEXT.test(t) && !extractJson(t));
    return hit ? hit.trim().slice(0, 200) : null;
  }

  function waitForAnswer(responsesBefore) {
    let lastText = null;
    let lastStallLog = 0;
    let changedAt = Date.now();
    return waitFor(() => {
      const limited = rateLimitMessage();
      if (limited) {
        const err = new Error(`Gemini giới hạn: "${limited}"`);
        err.rateLimited = true;
        throw err;
      }
      const responses = queryAll(SEL.response);
      if (responses.length <= responsesBefore) return null;
      const last = responses[responses.length - 1];
      const text = answerText(last);
      if (text !== lastText) { lastText = text; changedAt = Date.now(); return null; }
      if (!text || query(SEL.stopButton)) return null;
      const stableFor = Date.now() - changedAt;
      if (stableFor < STABLE_MS) return null;
      const json = extractJson(text);
      const open = jsonStillOpen(text);
      // A JSON still open ('{ "score":') is Gemini still writing — or a hidden
      // tab that stopped rendering it: never taken, wait (the QA window
      // rotation shows this tab) until the answer timeout.
      if (open) {
        if (stableFor >= 6000 && Date.now() - lastStallLog >= 10000) {
          lastStallLog = Date.now();
          log(`câu trả lời dừng ở JSON chưa đóng ${Math.round(stableFor / 1000)}s (tab ${document.visibilityState === "visible" ? "đang hiện" : "bị ẩn"}, ${text.length} ký tự) → chờ tiếp`);
          progress(`Gemini đang viết JSON (dừng ${Math.round(stableFor / 1000)}s, tab ${document.visibilityState === "visible" ? "hiện" : "ẩn"})...`);
        }
        return null;
      }
      if (json) return { text, json };
      if (responseFinished(last) || stableFor >= NO_JSON_STABLE_MS) return { text, json: null };
      return null;
    }, { timeout: TIMEOUTS.answer, label: `câu trả lời của Gemini (tab ${document.visibilityState === "visible" ? "đang hiện" : "bị ẩn — để cửa sổ POD QA hiện trên màn hình"})` });
  }

  // ---- one QA pair -------------------------------------------------------------
  let running = false;
  async function runQa(job) {
    running = true;
    currentJobId = job.jobId;
    currentWorker = job.workerId;
    let files = [
      base64ToFile(job.mockupBase64, job.mockupMime || "image/jpeg", "1_mockup_goc.jpg"),
      base64ToFile(job.designOnGrayBase64, job.designMime || "image/png", "2_design_da_tach.png"),
    ];
    job.mockupBase64 = job.designOnGrayBase64 = null; // free memory
    try {
      progress(`Chấm ${job.fileName || job.jobId}: chờ giao diện Gemini...`);
      if (!CLEAN_CHAT_PATH.test(location.pathname)) {
        throw new Error(`Tab Gemini không ở đoạn chat mới sạch (${location.pathname}) — có thể đang mở một Gem`);
      }
      // Up to 10 s for the prompt box; found → signed in, go on at once.
      const waitStart = Date.now();
      const editor = await waitFor(() => {
        const box = query(SEL.editor);
        if (box) return box;
        if (signedOut(Date.now() - waitStart)) throw new Error(LOGIN_MSG);
        return null;
      }, { timeout: TIMEOUTS.editor, label: "ô nhập Gemini" });
      if (messageCount() > 0) throw new Error(`Đoạn chat Gemini chưa sạch (${messageCount()} tin nhắn cũ)`);
      progress("Đính kèm 2 ảnh (mockup gốc + design trên nền xám)...");
      await attachBoth(editor, files);
      files = null;
      progress("Điền prompt QA...");
      await typePrompt(editor, job.prompt);
      const responsesBefore = queryAll(SEL.response).length;
      progress("Gửi cho Gemini, chờ chấm điểm...");
      await send(editor, 2, job.prompt); // both images attached above
      let { text, json } = await waitForAnswer(responsesBefore);
      if (!json) {
        // Prose ("Inspection Verdict: ...") despite the prompt: ask again in
        // the same chat for the JSON only.
        log(`câu trả lời không có JSON có "score" (${text.length} ký tự) → yêu cầu Gemini trả lại đúng JSON. Nguyên văn:\n${text.slice(0, 1500)}`);
        progress("Gemini trả lời dạng văn bản → yêu cầu trả lại đúng JSON...");
        const editor2 = await waitFor(() => query(SEL.editor), { timeout: TIMEOUTS.editor, label: "ô nhập Gemini" });
        await typePrompt(editor2, job.followupPrompt || DEFAULT_FOLLOWUP);
        const before2 = queryAll(SEL.response).length;
        await send(editor2, 0, job.followupPrompt || DEFAULT_FOLLOWUP);
        const second = await waitForAnswer(before2);
        json = second.json;
        // No JSON either time: both answers go to the server, which reads the
        // score/verdict from the prose (the follow-up answer first).
        text = second.json ? second.text : `${text}${FOLLOWUP_MARK}${second.text}`;
      }
      log(json ? `kết quả: ${JSON.stringify(json)}` : `vẫn không có điểm số sau khi hỏi lại. Nguyên văn:\n${text.slice(0, 1500)}`);
      status(json ? `✅ ${json.score} điểm (${json.status}) — đang gửi về Web App`
        : "Gemini không trả điểm số — Web App sẽ cho chấm lại", json ? "ok" : "error");
      await chrome.runtime.sendMessage({ type: "POD_QA_RESULT", jobId: job.jobId, result: json, raw: text.slice(0, 8000) });
    } catch (err) {
      log(`lỗi: ${err.message}`);
      status(err.message, "error");
      await chrome.runtime.sendMessage({
        type: "POD_QA_ERROR", jobId: job.jobId, error: err.message, rateLimited: !!err.rateLimited,
        login: err.message === LOGIN_MSG,
      }).catch(() => {});
    } finally {
      files = null;
      running = false;
    }
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg) return;
    // Only the extension's own QA tabs get these: marks the page as a worker
    // tab (closed, not reloaded, when the extension is reloaded).
    document.documentElement.dataset.podWorker = "qa";
    if (msg.type === "POD_PING") return sendResponse({ ready: true, qa: true, busy: running });
    if (msg.type === "POD_TICK") { for (const tick of [...tickListeners]) tick(); return; }
    if (msg.type === "POD_QA_STATE") {
      return sendResponse({
        editor: !!query(SEL.editor), messages: messageCount(), busy: running, path: location.pathname,
        login: signedOut(Date.now() - t0), // only after 10 s on the page without a prompt box
      });
    }
    if (msg.type === "POD_RUN_QA") {
      if (running) return sendResponse({ accepted: false, reason: "tab đang chấm cặp ảnh khác" });
      sendResponse({ accepted: true });
      const job = msg.job;
      msg.job = null;
      runQa(job);
    }
  });
  // Test harness only (jsdom): pages cannot set this — content scripts run in an isolated world.
  if (typeof window.__POD_TEST_HOOK__ === "function") window.__POD_TEST_HOOK__({ waitForAnswer, send, extractJson });
  log(`sẵn sàng (v${VERSION})`);
})();
