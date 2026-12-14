// Content script on chatgpt.com / chat.openai.com: one worker tab of the
// extension's pool. background.js gives this tab one job at a time, always in
// a brand-new chat, and navigates back to a new chat after each job.
//   1. attach the photo (paste → drop → file input), type the prompt into
//      #prompt-textarea and press Send;
//   2. watch the page until a NEW big <img> (not the uploaded photo, not in
//      the composer) is fully loaded, generation is over (Stop button gone /
//      done text / toolbar), it is not a blurred preview, and it stays
//      unchanged for 1.5 s (the full-resolution file has replaced the preview);
//   3. report the image URL to background.js, which downloads the original
//      file and posts it to the web app.
// ChatGPT's rate-limit message makes the tab hand its job back (background
// pauses this tab 30 s). An always-visible "📤" button sends the newest big
// image by hand (emergency only).
//
// Background tabs have throttled timers: background.js sends "POD_TICK"
// every 2 s so the checks keep running.
//
// ChatGPT's markup changes over time: every element is located through the
// selector lists in SEL (first match wins). Every step is logged as
// "[POD ChatGPT]" in this tab's console (Cmd+Option+J).

(() => {
  if (window.__podChatGPTWorker) return; // injected twice (manifest + executeScript)
  window.__podChatGPTWorker = true;

  const SEL = {
    editor: [
      '#prompt-textarea[contenteditable="true"]',
      'div.ProseMirror[contenteditable="true"]',
      'textarea#prompt-textarea',
      '[contenteditable="true"][role="textbox"]',
    ],
    sendButton: [
      'button[data-testid="send-button"]',
      '#composer-submit-button',
      'button[aria-label="Send prompt"]',
      'button[aria-label*="Send" i]',
      'button[aria-label*="Gửi"]',
    ],
    stopButton: [
      'button[data-testid="stop-button"]',
      'button[aria-label*="Stop streaming" i]',
      'button[aria-label*="Stop generating" i]',
      'button[aria-label*="Dừng"]',
    ],
    composer: ['form', '[data-testid="composer"]', '#composer-background'],
    uploadBusy: ['.animate-spin', '[role="progressbar"]', '[aria-busy="true"]'],
    userMessage: ['[data-message-author-role="user"]', 'article[data-turn="user"]'],
    assistantMessage: ['[data-message-author-role="assistant"]', 'article[data-turn="assistant"]'],
    turn: ['article', '[data-testid^="conversation-turn"]'],
    answerToolbar: [
      'button[data-testid="copy-turn-action-button"]',
      'button[data-testid="good-response-turn-action-button"]',
      'button[data-testid="bad-response-turn-action-button"]',
      'button[aria-label="Copy"]', 'button[aria-label*="Sao chép"]',
      'button[aria-label*="Good response" i]', 'button[aria-label*="Bad response" i]',
      'button[aria-label*="Phản hồi tốt"]', 'button[aria-label*="Share" i]', 'button[aria-label*="Chia sẻ"]',
    ],
    loading: ['[role="progressbar"]', '[aria-busy="true"]', '.animate-spin'],
  };
  // Text ChatGPT shows next to an image that is still being generated.
  const GENERATING_TEXT = /creating image|generating image|đang tạo (hình )?ảnh/i;

  // background.js gives a job up after 175 s; these fit inside that.
  const TIMEOUTS = {
    editor: 30000,        // page load + login check
    preview: 6000,        // per attach method, until the thumbnail shows
    sendReady: 30000,     // the 1500 px photo uploads in a few seconds
    sent: 10000,
    autoResult: 135000,   // wait for ChatGPT's image after sending
    tailored: 120000,     // Prompt 2, stage A: wait for the JSON spec + tailored_prompt
    manualGrace: 20000,   // extra time to press ⚡ once the buttons are shown
  };
  // ChatGPT's "too many requests / limit reached" messages.
  const RATE_LIMIT_TEXT = new RegExp([
    "rate limit", "too many requests", "you've reached", "you have reached", "you’ve reached",
    "hit the (?:plan |usage |daily )?limit", "usage cap", "limit for image", "image generation limit",
    "try again later", "quá nhiều yêu cầu", "đã đạt (?:đến )?giới hạn", "giới hạn tạo",
    "thử lại sau",
  ].join("|"), "i");

  // Wake-ups from background.js (POD_TICK): run these checks now.
  const tickListeners = new Set();
  const FALLBACK_AFTER_MS = 45000;
  const STABLE_MS = 1500;          // a finished image must stay unchanged this long (sharp version loaded)
  const SCAN_MS = 1500;            // how often the page is scanned for the result
  const TEXT_ONLY_AFTER_MS = 60000;
  const TEXT_STABLE_MS = 20000;
  const API_AFTER_MS = 25000;      // from then on, the chat data is checked when the page shows nothing
  const API_EVERY_MS = 8000;

  const VERSION = chrome.runtime.getManifest ? chrome.runtime.getManifest().version : "?";
  const t0 = Date.now();
  const log = (...args) => console.log(`[POD ChatGPT +${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...args);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ---- DOM helpers ---------------------------------------------------------
  const isVisible = (el) => !!el && el.isConnected && el.getClientRects().length > 0;

  function queryAll(selectors, root = document) {
    const found = [];
    for (const sel of selectors) {
      for (const el of root.querySelectorAll(sel)) if (!found.includes(el)) found.push(el);
    }
    return found;
  }
  function query(selectors, root = document) {
    for (const sel of selectors) {
      const el = [...root.querySelectorAll(sel)].find(isVisible);
      if (el) return el;
    }
    return null;
  }
  // Element.closest() that also climbs out of shadow roots to their host.
  function closestDeep(el, selector) {
    let node = el;
    while (node) {
      const hit = node.closest(selector);
      if (hit) return hit;
      const root = node.getRootNode();
      node = root instanceof ShadowRoot ? root.host : null;
    }
    return null;
  }

  const imgSrc = (img) => img.currentSrc || img.src || "";
  const VALID_SRC = /^(https:\/\/|blob:|data:image\/)/i;

  function isBlurred(img) {
    let el = img;
    for (let i = 0; el && i < 4; i++, el = el.parentElement) {
      const filter = getComputedStyle(el).filter || "";
      if (filter.includes("blur")) return true;
    }
    return false;
  }

  const describeImg = (img) =>
    `${img.naturalWidth}x${img.naturalHeight} complete=${img.complete} visible=${isVisible(img)} ` +
    `blur=${isBlurred(img)} src=${imgSrc(img).slice(0, 80)}`;

  // Resolve when check() returns a truthy value; re-checked on every DOM
  // mutation and every 500 ms. Rejects on timeout or if check() throws.
  function waitFor(check, { timeout, label, interval: every = 500 }) {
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
      observer.observe(document.documentElement, { childList: true, subtree: true, attributes: true });
      const interval = setInterval(tick, every);
      tickListeners.add(tick);
      const timer = setTimeout(() => finish(null, new Error(`Hết thời gian chờ: ${label}`)), timeout);
      tick();
    });
  }

  // ---- progress reporting -------------------------------------------------
  let currentJobId = null;
  function progress(step) {
    log(`[bước] ${step}`);
    statusBar.step(step);
    chrome.runtime.sendMessage({
      type: "POD_JOB_PROGRESS", jobId: currentJobId, step, conversationId: conversationId(),
    }).catch(() => {});
  }

  // ---- ChatGPT's own data API (fallback when the page does not show the image) ----
  // A ChatGPT tab in the background may not render the finished image into
  // the page for minutes (hidden tabs: no animation frames, lazy rendering),
  // so the DOM scan sees nothing although the image exists. The chat itself
  // (/backend-api/conversation/<id>) already lists it: read it from there,
  // same origin, with the page's own login. Read-only: nothing is generated.
  const conversationId = () => (location.pathname.match(/\/c\/([A-Za-z0-9-]{8,64})/) || [])[1] || null;
  let session = { token: null, at: 0 };
  async function chatToken() {
    if (session.token && Date.now() - session.at < 5 * 60000) return session.token;
    const res = await fetch("/api/auth/session", { credentials: "include" });
    if (!res.ok) throw new Error(`/api/auth/session → HTTP ${res.status}`);
    const data = await res.json().catch(() => ({}));
    if (!data.accessToken) throw new Error("ChatGPT chưa đăng nhập (không có accessToken)");
    session = { token: data.accessToken, at: Date.now() };
    return session.token;
  }
  async function backend(path) {
    const res = await fetch(path, {
      credentials: "include",
      headers: { Authorization: `Bearer ${await chatToken()}` },
    });
    if (res.status === 401) session = { token: null, at: 0 };
    if (!res.ok) throw new Error(`${path.split("?")[0]} → HTTP ${res.status}`);
    return res.json();
  }
  // Finished images ChatGPT made in a chat (never the user's uploads), oldest first.
  function generatedAssets(conversation, sinceSec) {
    const found = [];
    for (const node of Object.values((conversation && conversation.mapping) || {})) {
      const m = node && node.message;
      const role = m && m.author && m.author.role;
      if (!m || role === "user" || role === "system") continue;
      if (sinceSec && m.create_time && m.create_time < sinceSec) continue;
      for (const part of (m.content && m.content.parts) || []) {
        if (!part || typeof part !== "object" || part.content_type !== "image_asset_pointer" || !part.asset_pointer) continue;
        found.push({
          pointer: part.asset_pointer, w: part.width || 0, h: part.height || 0, at: m.create_time || 0,
          done: !m.status || m.status === "finished_successfully",
        });
      }
    }
    return found.sort((a, b) => a.at - b.at);
  }
  async function assetUrl(pointer, convId) {
    const fileId = String(pointer).replace(/^[a-z-]+:\/\//i, "");
    const tries = [
      `/backend-api/files/download/${encodeURIComponent(fileId)}?conversation_id=${encodeURIComponent(convId)}&inline=false`,
      `/backend-api/files/${encodeURIComponent(fileId)}/download`,
    ];
    let lastErr = null;
    for (const path of tries) {
      try {
        const data = await backend(path);
        if (data && data.download_url) return data.download_url;
        lastErr = new Error(`${path.split("?")[0]}: không có download_url (${(data && data.status) || "?"})`);
      } catch (err) { lastErr = err; }
    }
    throw lastErr || new Error("không lấy được link tải ảnh");
  }
  // The newest finished generated image of a chat → { dataUrl } or { imageUrl }; null if none yet.
  async function imageFromChat(convId, sinceSec = 0) {
    const conversation = await backend(`/backend-api/conversation/${encodeURIComponent(convId)}`);
    const assets = generatedAssets(conversation, sinceSec);
    // Only the newest image counts: an older one in the same chat is not this design's result.
    const best = assets[assets.length - 1];
    if (!best || !best.done) return { found: false, total: assets.length };
    const url = await assetUrl(best.pointer, convId);
    let payload;
    try {
      payload = { dataUrl: await readAsDataUrl(url) };
    } catch (err) {
      log(`đọc trực tiếp ảnh API lỗi (${err.message}) → nhờ background tải`);
      payload = { imageUrl: url };
    }
    return { found: true, payload, asset: best, total: assets.length };
  }

  // Status bar at the top of the tab: which step the extension is on, or
  // where it got stuck.
  const statusBar = (() => {
    const el = document.createElement("div");
    Object.assign(el.style, {
      position: "fixed", top: "8px", left: "50%", transform: "translateX(-50%)", zIndex: "2147483647",
      maxWidth: "min(900px, 90vw)", padding: "6px 14px", borderRadius: "999px", background: "#0f172a",
      color: "#fff", font: "13px/1.4 sans-serif", boxShadow: "0 4px 12px rgba(0,0,0,.3)",
      whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", pointerEvents: "none",
    });
    let steps = [];
    let jobStart = 0;
    let worker = "";
    const render = (text, color) => {
      el.textContent = `🤖 POD Worker${worker ? " " + worker : ""} v${VERSION}: ${text}`;
      el.style.background = color || "#0f172a";
      if (!el.isConnected && document.body) document.body.appendChild(el);
    };
    return {
      idle: () => { steps = []; render("đang chờ job từ Web App"); },
      start: (workerId) => { steps = []; jobStart = Date.now(); worker = workerId || ""; },
      step(step) {
        steps = [...steps, step].slice(-3);
        render(`${steps.join(" → ")} (${Math.round((Date.now() - jobStart) / 1000)}s)`, "#1d4ed8");
      },
      done: (text) => render(`✅ ${text}`, "#047857"),
      error: (text) => render(`❌ Kẹt/lỗi: ${text}`, "#b91c1c"),
    };
  })();

  // ---- step 1: attach image, type prompt, send -----------------------------
  // Pixel size of the photo; null if it cannot be read within 3 s.
  function imageSize(file) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      const done = (size) => { clearTimeout(timer); URL.revokeObjectURL(url); resolve(size); };
      const timer = setTimeout(() => done(null), 3000);
      img.onload = () => done({ w: img.naturalWidth, h: img.naturalHeight });
      img.onerror = () => done(null);
      img.src = url;
    });
  }


  // The photo as a File named "design_input.<ext>" (the web app sends JPEG).
  function base64ToFile({ base64, mimeType, filename }) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const type = mimeType || "image/jpeg";
    const ext = type === "image/jpeg" ? "jpg" : type.split("/")[1] || "jpg";
    const name = filename && /^[\w.-]+$/.test(filename) ? filename : `design_input.${ext}`;
    return new File([new Blob([bytes], { type })], name, { type, lastModified: Date.now() });
  }

  const composerOf = (editor) => editor.closest(SEL.composer.join(",")) || document.body;

  // ---- the composer: always the LIVE one ------------------------------------
  // ChatGPT (React) re-renders its composer after hydration and on route
  // changes: an editor element found earlier can be detached from the page,
  // and events sent to it do nothing (every attach sign stayed 0). So the
  // editor is looked up again before every step.
  const freshEditor = () => queryAll(SEL.editor).find((el) => isVisible(el)) || null;
  const PLUS_BUTTONS = [
    'button[data-testid="composer-plus-btn"]', 'button[data-testid*="plus" i]',
    'button[aria-label*="Add photos" i]', 'button[aria-label*="Attach" i]', 'button[aria-label*="Upload" i]',
    'button[aria-label*="Add files" i]', 'button[aria-label*="Thêm ảnh"]', 'button[aria-label*="Đính kèm"]',
    'button[aria-label*="Tải lên"]',
  ];
  const ATTACH_POLL_MS = 500;   // composer readiness poll (400–700 ms)
  const ATTACH_WAIT_MS = 1500;  // per method: no sign by then → next method
  const ATTACH_ROUNDS = 3;      // the 3 methods are tried up to 3 times
  const STABLE_EDITOR_MS = 600; // the same editor element this long = not being re-rendered

  // Ready = document loaded, a visible editor that stayed the SAME element for
  // two polls in a row (no re-render in progress), the composer's buttons
  // rendered, and no page spinner around it.
  async function waitComposerReady(timeout = TIMEOUTS.editor) {
    let last = null;
    let since = 0;
    const editor = await waitFor(() => {
      const ed = freshEditor();
      if (!ed || document.readyState === "loading") { last = null; return null; }
      if (ed !== last) { last = ed; since = Date.now(); } // a new (re-rendered) editor: wait again
      const root = composerOf(ed);
      const controls = queryAll(["button"], root).filter(isVisible).length > 0 || queryAll(PLUS_BUTTONS).some(isVisible);
      const busy = queryAll(SEL.loading, root).some(isVisible);
      return Date.now() - since >= STABLE_EDITOR_MS && controls && !busy ? ed : null;
    }, { timeout, label: "khung chat ChatGPT sẵn sàng (đã đăng nhập ChatGPT chưa?)", interval: ATTACH_POLL_MS });
    return editor;
  }

  // Signs that ChatGPT accepted an attachment. The composer's markup changes
  // often, so several independent signs are counted, in the composer AND on
  // the whole page outside the conversation, and compared with the count
  // from before attaching (static elements cancel out).
  const REMOVE_BUTTONS = [
    'button[aria-label*="Remove" i]', 'button[aria-label*="Xóa"]', 'button[aria-label*="Xoá"]',
    'button[aria-label*="Delete" i]', 'button[data-testid*="remove" i]',
  ];
  const ATTACHMENT_TILES = [
    '[data-testid*="attachment" i]', '[data-testid*="file-tile" i]', '[data-testid*="image-preview" i]',
    '[aria-label*="attachment" i]', '[aria-label*="tệp đính kèm" i]',
  ];
  const outsideChat = (el) => !closestDeep(el, [...SEL.userMessage, ...SEL.assistantMessage, ...SEL.turn].join(","));
  function attachmentSigns(editor, fileName) {
    const root = editor && editor.isConnected ? composerOf(editor) : document.body;
    const send = sendButtonReady();
    const pageImgs = [...document.querySelectorAll("img")].filter((img) => isVisible(img) && outsideChat(img));
    const signs = {
      blobImg: pageImgs.filter((img) => /^(blob:|data:image\/)/.test(imgSrc(img))).length,
      bgThumb: [...root.querySelectorAll('[style*="background-image"]')].filter(isVisible).length,
      removeBtn: queryAll(REMOVE_BUTTONS).filter((el) => isVisible(el) && outsideChat(el)).length,
      tile: queryAll(ATTACHMENT_TILES).filter((el) => isVisible(el) && outsideChat(el)).length,
      fileName: (root.innerText || "").includes(fileName) ||
        pageImgs.some((img) => (img.alt || "").includes(fileName)) ? 1 : 0,
      // The prompt is still empty, so an enabled Send button means a file.
      sendEnabled: send && editor && !editorText(editor).trim() ? 1 : 0,
    };
    signs.total = Object.values(signs).reduce((a, b) => a + b, 0);
    return signs;
  }
  const signsText = (s) =>
    `img blob/data=${s.blobImg}, thumbnail nền=${s.bgThumb}, nút Xóa=${s.removeBtn}, ô tệp=${s.tile}, ` +
    `tên file=${s.fileName}, nút Gửi bật=${s.sendEnabled}`;

  function makeTransfer(file) {
    const dt = new DataTransfer();
    dt.items.add(file);
    return dt;
  }

  // Every <input type=file> that takes images, also inside shadow roots.
  const imageInputs = () => deepQueryAll(['input[type="file"]'])
    .filter((el) => !el.disabled && (!el.accept || /image|\.(png|jpe?g|webp)|\*/i.test(el.accept)));

  const attachMethods = {
    // 1. <input type="file">: the one in the composer first. None on the page
    //    → open the "+" menu (which renders it), never the OS file dialog.
    async fileInput(editor, file) {
      let inputs = imageInputs();
      let opened = null;
      if (!inputs.length) {
        opened = queryAll(PLUS_BUTTONS).find(isVisible);
        if (!opened) return null;
        opened.click();
        await sleep(450);
        inputs = imageInputs();
      }
      const input = inputs.find((el) => composerOf(editor).contains(el)) ||
        inputs.find((el) => /image/i.test(el.accept || "")) || inputs[0];
      if (opened) document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })); // close the menu
      if (!input) return null;
      input.files = makeTransfer(file).files;
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
      return `input[type=file][accept="${input.accept || "*"}"]${opened ? " (mở menu +)" : ""}`;
    },
    // 2. Drag & drop: the first drop zone that accepts it (its dragover
    //    handler calls preventDefault): composer form → composer → page.
    async drop(editor, file) {
      const dt = makeTransfer(file);
      const zones = [editor.closest("form"), composerOf(editor), document.querySelector("main"), document.body]
        .filter((el, i, all) => el && all.indexOf(el) === i);
      const fire = (target, type) => {
        const rect = target.getBoundingClientRect();
        const event = new DragEvent(type, {
          bubbles: true, cancelable: true, dataTransfer: dt,
          clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2,
        });
        if (!event.dataTransfer) Object.defineProperty(event, "dataTransfer", { value: dt });
        target.dispatchEvent(event);
        return event;
      };
      for (const zone of zones) {
        fire(zone, "dragenter");
        const over = fire(zone, "dragover");
        if (over.defaultPrevented || zone === zones[zones.length - 1]) {
          fire(zone, "drop");
          return `${zone.tagName.toLowerCase()}${over.defaultPrevented ? " (nhận dragover)" : ""}`;
        }
        fire(zone, "dragleave");
      }
      return null;
    },
    // 3. Paste into the (live) editor: what ChatGPT's editor listens to.
    async paste(editor, file) {
      const dt = makeTransfer(file);
      editor.focus();
      const event = new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt });
      if (!event.clipboardData || event.clipboardData.files.length === 0) {
        Object.defineProperty(event, "clipboardData", { value: dt });
      }
      editor.dispatchEvent(event);
      return `#${editor.id || editor.tagName.toLowerCase()}`;
    },
  };

  // Waits for a ready composer, then tries input file → drag & drop → paste,
  // ATTACH_WAIT_MS each, up to ATTACH_ROUNDS rounds (a short pause and a new
  // readiness check between rounds). Every attempt compares with the signs
  // from before the FIRST attempt, so a slow earlier method is noticed and
  // the photo is not attached twice. Returns the live editor.
  async function attachImage(_editor, file) {
    log(`đính kèm ảnh ${file.name} (${Math.round(file.size / 1024)} KB, ${file.type})`);
    let editor = await waitComposerReady();
    const baseline = attachmentSigns(editor, file.name);
    log(`dấu hiệu trước khi đính kèm: ${signsText(baseline)}`);
    const attached = () => {
      const now = attachmentSigns(freshEditor() || editor, file.name);
      return now.total > baseline.total ? now : null;
    };
    let done = null;
    for (let round = 1; round <= ATTACH_ROUNDS && !done; round++) {
      if (round > 1) {
        await sleep(600);
        editor = await waitComposerReady(10000).catch(() => freshEditor() || editor);
        log(`--- thử đính kèm lượt ${round}/${ATTACH_ROUNDS} ---`);
      }
      for (const [name, attach] of Object.entries(attachMethods)) {
        if ((done = attached())) break; // an earlier method worked after its wait ended
        editor = freshEditor() || editor;
        let target;
        try { target = await attach(editor, file); } catch (err) { log(`cách "${name}" lỗi: ${err.message}`); continue; }
        if (!target) { log(`cách "${name}": không áp dụng được (không tìm thấy phần tử)`); continue; }
        log(`cách "${name}": đã bắn sự kiện vào ${target}, chờ ${ATTACH_WAIT_MS / 1000}s...`);
        done = await waitFor(attached, { timeout: ATTACH_WAIT_MS, label: "dấu hiệu đã đính kèm", interval: 150 })
          .catch(() => null);
        if (done) { log(`cách "${name}": ChatGPT đã nhận ảnh (${signsText(done)})`); break; }
        log(`cách "${name}": chưa thấy dấu hiệu (${signsText(attachmentSigns(editor, file.name))}) → cách tiếp theo`);
      }
    }
    if (!done) done = await waitFor(attached, { timeout: 2500, label: "dấu hiệu đã đính kèm" }).catch(() => null);
    if (!done) {
      const ed = freshEditor();
      throw new Error(
        `Không đính kèm được ảnh vào ChatGPT sau ${ATTACH_ROUNDS} lượt × 3 cách (input file, kéo-thả, dán). ` +
        `Dấu hiệu trong khung nhập: ${signsText(attachmentSigns(ed || editor, file.name))}. ` +
        `Trang: ô nhập=${ed ? "có" : "KHÔNG"}, input file=${imageInputs().length}, nút +=${queryAll(PLUS_BUTTONS).filter(isVisible).length}`
      );
    }
    // A slow method can land after the next one was fired: 2 new remove
    // buttons for 1 photo → the extra copy is removed.
    await sleep(1200);
    const extra = attachmentSigns(freshEditor() || editor, file.name).removeBtn - baseline.removeBtn;
    if (extra >= 2) {
      const buttons = queryAll(REMOVE_BUTTONS).filter((el) => isVisible(el) && outsideChat(el));
      log(`ảnh bị đính kèm ${extra} lần → bỏ bản thừa`);
      buttons[buttons.length - 1].click();
    }
    await sleep(1300); // let ChatGPT start the upload and register the file
    editor = freshEditor() || editor;
    await waitFor(
      () => !queryAll(SEL.uploadBusy, composerOf(editor)).some(isVisible),
      { timeout: TIMEOUTS.sendReady, label: "tải ảnh lên ChatGPT" }
    );
    log("tải ảnh lên xong");
    return freshEditor() || editor;
  }

  // ChatGPT keeps unsent drafts: empty the editor before attaching, so the
  // "Send enabled" sign means a file and no stale text gets sent.
  function clearEditor(editor) {
    if (!editorText(editor).trim()) return;
    log(`xóa nội dung cũ trong khung nhập: "${editorText(editor).slice(0, 40)}..."`);
    editor.focus();
    if (editor.tagName === "TEXTAREA") {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(editor, "");
    } else {
      document.execCommand("selectAll", false);
      document.execCommand("delete", false);
    }
    editor.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "deleteContentBackward" }));
  }

  const editorText = (editor) => (editor.value !== undefined ? editor.value : editor.textContent) || "";

  async function typePrompt(editor, prompt) {
    editor.focus();
    if (editor.tagName === "TEXTAREA") {
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set;
      setter.call(editor, prompt);
      editor.dispatchEvent(new Event("input", { bubbles: true }));
    } else {
      // ProseMirror only reacts to real editing commands: clear, then
      // insertText (plus an input event so React unlocks the Send button).
      document.execCommand("selectAll", false);
      document.execCommand("delete", false);
      const inserted = document.execCommand("insertText", false, prompt);
      editor.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: prompt }));
      if (!inserted || !editor.textContent.trim()) {
        log("insertText không chạy, điền trực tiếp");
        editor.textContent = prompt;
        editor.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: prompt }));
      }
    }
    const head = prompt.slice(0, 20);
    await waitFor(() => editorText(editor).includes(head), { timeout: 5000, label: "điền prompt" });
    log(`đã điền prompt (${prompt.length} ký tự)`);
  }

  const sendButtonReady = () => {
    const btn = query(SEL.sendButton);
    return btn && !btn.disabled && btn.getAttribute("aria-disabled") !== "true" ? btn : null;
  };

  async function send(editor) {
    const usersBefore = queryAll(SEL.userMessage).length;
    const sent = () => queryAll(SEL.userMessage).length > usersBefore || !editorText(editor).trim();

    const btn = await waitFor(sendButtonReady, { timeout: TIMEOUTS.sendReady, label: "nút Gửi sẵn sàng" });
    await sleep(400);
    log("bấm nút Gửi");
    btn.click();
    try {
      await waitFor(sent, { timeout: TIMEOUTS.sent, label: "gửi tin nhắn" });
    } catch (_) {
      log("bấm nút không gửi được, thử phím Enter");
      editor.focus();
      editor.dispatchEvent(new KeyboardEvent("keydown", {
        key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true,
      }));
      await waitFor(sent, { timeout: TIMEOUTS.sent, label: "gửi tin nhắn" });
    }
    log("đã gửi");
  }

  // ---- step 2: find the generated image -------------------------------------
  // Only ChatGPT's own answers are searched, and only the answer that
  // appeared after sending: never the composer, never the user's messages
  // (right after sending, the uploaded photo shows up there with a fresh URL).
  function deepImages(root) {
    const found = [];
    const walk = (node) => {
      for (const img of node.querySelectorAll("img")) found.push(img);
      for (const el of node.querySelectorAll("*")) if (el.shadowRoot) walk(el.shadowRoot);
    };
    walk(root);
    return found;
  }

  function snapshotImages() {
    const images = deepImages(document);
    return { elements: new Set(images), srcs: new Set(images.flatMap((img) => [img.currentSrc, img.src]).filter(Boolean)) };
  }
  const isKnown = (img, known) => known.elements.has(img) || known.srcs.has(imgSrc(img));
  const inUserMessage = (img) => !!closestDeep(img, SEL.userMessage.join(","));
  const inComposer = (img) => !!closestDeep(img, SEL.composer.join(","));
  const notOurs = (img) => !inUserMessage(img) && !inComposer(img);

  // One element per assistant answer: the conversation turn around an
  // assistant message (the generated image and the Copy/Like toolbar can sit
  // outside the message div), or the message itself when the turn wrapper
  // would also contain a user message.
  function assistantTurns() {
    const turns = [];
    for (const message of queryAll(SEL.assistantMessage)) {
      let turn = message.closest(SEL.turn.join(",")) || message;
      if (turn !== message && turn.querySelector(SEL.userMessage.join(","))) turn = message;
      if (!turns.includes(turn)) turns.push(turn);
    }
    return turns;
  }

  // ---- result detection (does not depend on message roles) -----------------
  // ChatGPT's image mode can show the result outside any
  // [data-message-author-role] element (e.g. the "Output / Sources" panel),
  // so every <img> on the page is considered. The uploaded photo is excluded
  // by: composer / user message, the snapshot taken before sending, and
  // its exact pixel size when it shows up right after sending.
  const STOP_BUTTONS = [
    ...SEL.stopButton, 'button[aria-label*="Stop"]', 'button[aria-label*="stop"]', 'button[aria-label*="Dừng"]',
  ];
  const DONE_TEXT = /đã xử lý trong|processed in|thought for|đã suy nghĩ/i;
  const EDIT_BUTTON = /^(chỉnh sửa|edit|edit image|chỉnh sửa ảnh)$/i;
  const ECHO_WINDOW_MS = 6000;

  let lastUpload = null;                 // { w, h } of the photo of the current/last job
  let uploads = [];                      // every { w, h } attached
  const firstSeen = new WeakMap();       // img -> time first noticed after sending
  let echoSrcs = new Set();              // srcs of the uploaded photo shown after sending

  // Inside the user's message, or inside a conversation turn that holds a
  // user message and no ChatGPT answer (the upload can sit beside the text).
  function inUserTurn(img) {
    if (inUserMessage(img)) return true;
    const turn = closestDeep(img, SEL.turn.join(","));
    return !!turn && !!turn.querySelector(SEL.userMessage.join(",")) &&
      !turn.querySelector(SEL.assistantMessage.join(","));
  }
  const inForm = (img) => !!img.closest("form") || !!img.closest("#prompt-textarea") || inComposer(img);
  const sameAsUpload = (img) =>
    uploads.some((u) => img.naturalWidth === u.w && img.naturalHeight === u.h);
  // Same width:height ratio as an uploaded photo (±3%); unknown → true.
  const sameShapeAsUpload = (img) =>
    !uploads.length || !img.naturalHeight ||
    uploads.some((u) => Math.abs(img.naturalWidth / img.naturalHeight - u.w / u.h) <= 0.03 * (u.w / u.h));
  const srcsOf = (img) => [img.currentSrc, img.src].filter(Boolean);
  // Its src or currentSrc was already on the page before sending.
  const wasThereBefore = (img, known) => srcsOf(img).some((src) => known.srcs.has(src));

  function displaySize(img) {
    const r = img.getBoundingClientRect();
    return { w: Math.max(img.naturalWidth, r.width), h: Math.max(img.naturalHeight, r.height) };
  }
  function bySizeDesc(a, b) {
    const sa = displaySize(a);
    const sb = displaySize(b);
    return sb.w * sb.h - sa.w * sa.h;
  }

  const isBigLoaded = (img) => {
    if (!img.complete || img.naturalWidth === 0 || !VALID_SRC.test(imgSrc(img))) return false;
    const r = img.getBoundingClientRect();
    return (r.width >= 220 && r.height >= 220) || img.naturalWidth >= 250;
  };

  // A few ancestors up: the box the image is shown in.
  function frameOf(img, levels = 6) {
    let el = img;
    for (let i = 0; i < levels && el.parentElement && el.parentElement !== document.body; i++) el = el.parentElement;
    return el;
  }

  function looksDone(img) {
    if (isBlurred(img)) return false;
    const frame = frameOf(img);
    if (GENERATING_TEXT.test(frame.innerText || "")) return false;
    if (!queryAll(STOP_BUTTONS).some(isVisible)) return true;
    if (DONE_TEXT.test(frame.innerText || "")) return true;
    if (queryAll(SEL.answerToolbar, frameOf(img, 8)).some(isVisible)) return true;
    return [...frame.querySelectorAll("button")].some(
      (b) => EDIT_BUTTON.test((b.innerText || b.getAttribute("aria-label") || "").trim())
    );
  }

  // New images since sending, newest last in page order.
  function newPageImages(known, sentAt) {
    const now = Date.now();
    return deepImages(document).filter((img) => {
      if (img.closest("[data-pod-manual]") || inForm(img) || inUserTurn(img)) return false;
      if (wasThereBefore(img, known)) return false;
      if (!firstSeen.has(img)) firstSeen.set(img, now);
      // A sharp, already loaded image with the photo's proportions, within
      // seconds of sending, is the uploaded photo echoed into the chat
      // (results take much longer and start as blurred previews): remember
      // its URL and ignore it for good.
      if (now - sentAt < ECHO_WINDOW_MS && img.complete && img.naturalWidth > 0 && !isBlurred(img) &&
          sameShapeAsUpload(img)) {
        for (const src of srcsOf(img)) {
          if (!echoSrcs.has(src)) log(`bỏ qua ảnh hiện ra ngay sau khi gửi (ảnh gốc): ${describeImg(img)}`);
          echoSrcs.add(src);
        }
      }
      if (srcsOf(img).some((src) => echoSrcs.has(src))) return false;
      // The uploaded photo echoed into the conversation right after sending.
      if (sameAsUpload(img) && firstSeen.get(img) - sentAt < ECHO_WINDOW_MS) return false;
      return true;
    });
  }

  // 📤: the last big image on the page outside the composer and the user's
  // messages (not the uploaded photo).
  function latestBigImage() {
    const images = deepImages(document).filter((img) =>
      !img.closest("[data-pod-manual]") && !inForm(img) && !inUserTurn(img) && isBigLoaded(img) && !sameAsUpload(img) &&
      !srcsOf(img).some((src) => echoSrcs.has(src)));
    return images[images.length - 1] || null;
  }

  // https:// URLs are passed to background.js, which downloads them (no CORS
  // limits there). blob:/data: belong to this page, so they are read here.
  async function imagePayload(img) {
    const src = imgSrc(img);
    if (src.startsWith("data:image/")) return { dataUrl: src };
    if (src.startsWith("blob:")) return { dataUrl: await readAsDataUrl(src) };
    return { imageUrl: src };
  }

  // Same-origin read (blob: URLs, or chatgpt.com URLs when background.js
  // could not download them): no CORS involved.
  async function readAsDataUrl(url) {
    const blob = await (await fetch(url, { credentials: "include" })).blob();
    if (!blob.type.startsWith("image/")) throw new Error(`không phải ảnh (${blob.type})`);
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    });
  }

  // Set while a job waits for its image: lets 📤 / ⚡ finish it.
  let manualPick = null;

  // Floating "⚡" buttons over images, for sending one by hand.
  function createManualPicker(onPick) {
    const buttons = new Map(); // img -> button
    const reposition = () => {
      for (const [img, btn] of buttons) {
        const r = img.getBoundingClientRect();
        const show = isVisible(img) && r.width > 0;
        btn.style.display = show ? "block" : "none";
        if (show) {
          btn.style.top = `${Math.max(4, r.top + 8)}px`;
          btn.style.left = `${Math.max(4, r.right - btn.offsetWidth - 8)}px`;
        }
      }
    };
    window.addEventListener("scroll", reposition, true);
    window.addEventListener("resize", reposition);
    return {
      update(images) {
        for (const img of images) {
          if (buttons.has(img)) continue;
          const btn = document.createElement("button");
          btn.textContent = "⚡ Lấy ảnh này gửi về Web";
          btn.setAttribute("data-pod-manual", "1");
          Object.assign(btn.style, {
            position: "fixed", zIndex: "2147483647", padding: "8px 12px", border: "0",
            borderRadius: "8px", background: "#10a37f", color: "#fff", font: "600 13px sans-serif",
            boxShadow: "0 4px 12px rgba(0,0,0,.3)", cursor: "pointer",
          });
          btn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            if (!img.complete || img.naturalWidth === 0) {
              btn.textContent = "Ảnh chưa tải xong, chờ chút...";
              return;
            }
            log(`người dùng bấm ⚡: ${describeImg(img)}`);
            onPick(img);
          });
          document.body.appendChild(btn);
          buttons.set(img, btn);
          log(`hiện nút ⚡ trên ảnh: ${describeImg(img)}`);
        }
        reposition();
      },
      count: () => buttons.size,
      destroy() {
        window.removeEventListener("scroll", reposition, true);
        window.removeEventListener("resize", reposition);
        for (const btn of buttons.values()) btn.remove();
        buttons.clear();
      },
    };
  }

  function createBadge() {
    const el = document.createElement("div");
    Object.assign(el.style, {
      position: "fixed", right: "16px", bottom: "16px", zIndex: "2147483647", maxWidth: "320px",
      padding: "10px 12px", borderRadius: "10px", background: "#1e293b", color: "#fff",
      font: "13px/1.4 sans-serif", boxShadow: "0 4px 12px rgba(0,0,0,.3)",
    });
    document.body.appendChild(el);
    return { set: (text) => (el.textContent = `POD Extractor: ${text}`), remove: () => el.remove() };
  }

  // Always-visible emergency button (bottom-left).
  // ---- 📤 when the extension was reloaded under this tab -----------------------
  // chrome.runtime is gone then ("Extension context invalidated"); this script
  // still runs, so the image goes to the web app through window.postMessage:
  // a web app tab is opened (window.open keeps a handle on it) and gets the
  // image, the job id and the worker id; the page posts it to the server
  // and answers POD_MANUAL_ACK.
  let webAppUrl = "http://127.0.0.1:8100";
  let lastJobInfo = null; // { jobId, workerId, kind } of the job this tab ran last
  try {
    chrome.storage.local.get("webAppUrl").then((r) => {
      if (r && r.webAppUrl) webAppUrl = String(r.webAppUrl).trim().replace(/\/+$/, "");
    }).catch(() => {});
  } catch (_) { /* already cut off */ }
  const extensionAlive = () => {
    try { return !!(chrome.runtime && chrome.runtime.id); } catch (_) { return false; }
  };

  async function sendViaWebApp(img) {
    if (!lastJobInfo) throw new Error("Tab này chưa chạy job nào — tải lại tab (F5)");
    const src = imgSrc(img);
    const dataUrl = src.startsWith("data:image/") ? src : await readAsDataUrl(src);
    const message = { type: "POD_MANUAL_IMAGE", jobId: lastJobInfo.jobId, workerId: lastJobInfo.workerId, dataUrl };
    const origin = new URL(webAppUrl).origin;
    const target = window.open(`${webAppUrl}/#pod-manual`, "pod_webapp_manual");
    if (!target) throw new Error("Chrome chặn mở tab Web App — cho phép pop-up rồi bấm lại");
    return new Promise((resolve) => {
      const done = (reply) => {
        clearInterval(again);
        clearTimeout(timer);
        window.removeEventListener("message", onAck);
        resolve(reply);
      };
      const onAck = (event) => {
        if (event.source === target && event.data && event.data.type === "POD_MANUAL_ACK") done(event.data);
      };
      window.addEventListener("message", onAck);
      // The tab is still loading: repeat until the page answers.
      const post = () => { try { target.postMessage(message, origin); } catch (_) { /* not there yet */ } };
      const again = setInterval(post, 800);
      const timer = setTimeout(() => done({ ok: false, error: "Tab Web App không phản hồi sau 40s" }), 40000);
      post();
    });
  }

  function createEmergencyButton() {
    const btn = document.createElement("button");
    const label = "📤 Gửi ảnh ChatGPT mới nhất về Web POD";
    btn.textContent = label;
    Object.assign(btn.style, {
      position: "fixed", left: "16px", bottom: "16px", zIndex: "2147483647", padding: "10px 14px",
      border: "0", borderRadius: "10px", background: "#10a37f", color: "#fff",
      font: "600 13px sans-serif", boxShadow: "0 4px 12px rgba(0,0,0,.3)", cursor: "pointer",
    });
    const flash = (text) => {
      btn.textContent = text;
      setTimeout(() => (btn.textContent = label), 4000);
    };
    btn.addEventListener("click", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      const img = latestBigImage();
      if (!img) {
        log("📤: không tìm thấy ảnh lớn nào trong câu trả lời của ChatGPT");
        return flash("Không thấy ảnh kết quả nào trong câu trả lời");
      }
      log(`📤 bấm tay: ${describeImg(img)}`);
      if (!extensionAlive()) {
        flash("Extension vừa reload — gửi ảnh qua tab Web App...");
        try {
          const reply = await sendViaWebApp(img);
          flash(reply.ok ? `Đã gửi cho job ${lastJobInfo.jobId.slice(0, 8)}… qua Web App ✓` : `Không gửi được: ${reply.error}`);
        } catch (err) {
          flash(`Không gửi được: ${err.message || err}`);
        }
        return;
      }
      if (manualPick) {
        manualPick(img);
        return flash("Đã lấy ảnh, đang gửi về Web...");
      }
      try {
        const reply = await chrome.runtime.sendMessage({ type: "POD_MANUAL_SUBMIT", ...(await imagePayload(img)) });
        log("📤 kết quả:", reply);
        flash(reply && reply.ok ? `Đã gửi cho job ${reply.jobId.slice(0, 8)}… ✓` : (reply && reply.error) || "Không gửi được");
      } catch (err) {
        log("📤 lỗi:", err);
        flash("Lỗi: extension vừa được tải lại? Tải lại tab này rồi thử lại");
      }
    });
    document.body.appendChild(btn);
  }

  // Text of a rate-limit / usage-cap notice in the new chat, if any (toasts,
  // alerts, or ChatGPT's answer).
  function rateLimitMessage() {
    const places = [
      ...queryAll(['[role="alert"]', '[data-testid*="toast" i]', '[class*="toast" i]', '[role="status"]']),
      ...assistantTurns(),
      document.querySelector("main"),
    ].filter(Boolean);
    for (const el of places) {
      const text = (el.innerText || "").replace(/\s+/g, " ");
      const m = text.match(RATE_LIMIT_TEXT);
      if (m) {
        const start = Math.max(0, m.index - 60);
        return text.slice(start, m.index + 140).trim();
      }
    }
    return null;
  }

  function waitForResultImage(known, sentAt, initialTurns) {
    return new Promise((resolve, reject) => {
      let finished = false;
      let candidate = { img: null, src: "", since: 0 };
      let fallbackShown = false;
      let deadline = sentAt + TIMEOUTS.autoResult;
      let lastText = "";
      let lastTextChange = Date.now();
      let lastLog = 0;
      let apiBusy = false;
      let apiLast = 0;
      let apiNote = "";

      const badge = createBadge();
      const picker = createManualPicker((img) => finish(null, { img, how: "manual" }));
      manualPick = (img) => finish(null, { img, how: "manual" });

      function finish(error, value) {
        if (finished) return;
        finished = true;
        manualPick = null;
        clearInterval(interval);
        tickListeners.delete(check);
        picker.destroy();
        badge.remove();
        error ? reject(error) : resolve(value);
      }

      function diagnostics(images) {
        const big = images.filter(isBigLoaded);
        return `ảnh mới trên trang: ${images.length} (lớn & đã tải: ${big.length})` +
          (images.length ? ` [${images.slice(-4).map(describeImg).join(" | ")}]` : "") +
          `, nút Stop=${queryAll(STOP_BUTTONS).some(isVisible)}` +
          `, tab ${document.visibilityState === "visible" ? "đang hiện" : "chạy nền (ẩn)"}` +
          `, chat ${conversationId() || "?"}` +
          (apiNote ? `, API: ${apiNote}` : "") +
          (lastUpload ? `, ảnh gốc ${lastUpload.w}x${lastUpload.h} (bị loại)` : "");
      }

      // Fallback: ask ChatGPT's data API whether the chat already holds the image.
      async function tryApi(now, final = false) {
        if (apiBusy || finished) return;
        const convId = conversationId();
        if (!convId) { apiNote = "chưa có mã chat (/c/…)"; return; }
        apiBusy = true;
        apiLast = now;
        try {
          const got = await imageFromChat(convId, Math.floor(sentAt / 1000) - 5);
          if (got.found && !finished) {
            const elapsed = Math.round((Date.now() - sentAt) / 1000);
            log(`API ChatGPT: đã có ảnh ${got.asset.w}x${got.asset.h} trong chat ${convId} (${elapsed}s) — trang chưa hiện ảnh`);
            progress(`Đã thấy ảnh trên ChatGPT (qua API, ${elapsed}s) → đang tải ảnh về`);
            return finish(null, { payload: got.payload, how: "api", note: `${got.asset.w}x${got.asset.h} ${got.asset.pointer}` });
          }
          apiNote = got.total ? `${got.total} ảnh đang tạo` : "chưa có ảnh";
        } catch (err) {
          apiNote = `lỗi ${err.message}`;
          log(`API ChatGPT lỗi: ${err.message}`);
        } finally {
          apiBusy = false;
        }
        if (final && !finished) {
          finish(new Error(`Hết thời gian chờ ảnh kết quả từ ChatGPT (${Math.round((Date.now() - sentAt) / 1000)}s). ` +
            diagnostics(newPageImages(known, sentAt))));
        }
      }

      function check() {
        if (finished) return;
        const now = Date.now();
        const elapsed = Math.round((now - sentAt) / 1000);
        const images = newPageImages(known, sentAt);
        // Lazy images may never load in a background tab: load them now.
        for (const img of images) if (img.loading === "lazy") img.loading = "eager";

        const limited = rateLimitMessage();
        if (limited && !images.some(isBigLoaded)) {
          const err = new Error(`ChatGPT giới hạn tốc độ: "${limited}"`);
          err.rateLimited = true;
          return finish(err);
        }
        const ready = images.filter((img) => isBigLoaded(img) && looksDone(img));
        const best = ready.sort(bySizeDesc)[0];

        // Auto: biggest finished new image, unchanged for STABLE_MS.
        if (best) {
          const src = imgSrc(best);
          if (candidate.img !== best || candidate.src !== src) {
            candidate = { img: best, src, since: now };
            log(`ảnh ứng viên: ${describeImg(best)}`);
          } else if (now - candidate.since >= STABLE_MS) {
            log(`ảnh đã tạo xong (${elapsed}s): ${describeImg(best)}`);
            progress(`Đã thấy ảnh trên ChatGPT (${elapsed}s) → đang tải ảnh về`);
            return finish(null, { img: best, how: "auto" });
          }
        } else {
          candidate = { img: null, src: "", since: 0 };
          // Nothing finished on the page yet: from API_AFTER_MS, look in the chat data.
          if (now - sentAt >= API_AFTER_MS && now - apiLast >= API_EVERY_MS) tryApi(now);
        }

        if (!fallbackShown && now - sentAt >= FALLBACK_AFTER_MS) {
          fallbackShown = true;
          deadline += TIMEOUTS.manualGrace;
          log(`sau ${elapsed}s chưa tự lấy được ảnh → hiện nút ⚡. ${diagnostics(images)}`);
          progress(`Chưa thấy ảnh trên trang sau ${elapsed}s (${images.length} ảnh mới, ` +
            `tab ${document.visibilityState === "visible" ? "hiện" : "ẩn"}) → vẫn dò qua API; có thể bấm ⚡ / 📤`);
        }
        if (fallbackShown) {
          picker.update(images.filter((img) => isVisible(img) && img.naturalWidth > 100));
          badge.set(picker.count()
            ? `chưa tự lấy được ảnh (${elapsed}s). Bấm "⚡ Lấy ảnh này gửi về Web" trên ảnh kết quả.`
            : `đang chờ ChatGPT tạo ảnh (${elapsed}s)... Nút ⚡ sẽ hiện trên ảnh khi ảnh xuất hiện.`);
        } else {
          badge.set(`đang chờ ChatGPT tạo ảnh (${elapsed}s)...`);
        }

        // Text-only answer (refusal / question) → fail early with its words.
        // Only possible where ChatGPT still marks its answers by role.
        const turns = assistantTurns();
        const turn = turns.length > initialTurns ? turns[turns.length - 1] : null;
        const text = turn ? (turn.innerText || "").trim() : "";
        if (text !== lastText) { lastText = text; lastTextChange = now; }
        if (turn && images.length === 0 && !queryAll(STOP_BUTTONS).some(isVisible) && !GENERATING_TEXT.test(text) &&
            now - sentAt >= TEXT_ONLY_AFTER_MS && now - lastTextChange >= TEXT_STABLE_MS && text) {
          return finish(new Error(`ChatGPT trả lời nhưng không tạo ảnh: "${text.replace(/\s+/g, " ").slice(0, 200)}"`));
        }

        if (now - lastLog >= 5000) {
          lastLog = now;
          log(`đang chờ ảnh (${elapsed}s) — ${diagnostics(images)}`);
        }
        if (now > deadline) {
          // Last chance: the chat data, then give up (tryApi reports the timeout).
          if (!apiBusy) {
            deadline = Infinity;
            tryApi(now, true);
          }
        }
      }

      const interval = setInterval(check, SCAN_MS);
      tickListeners.add(check);
      check();
    });
  }

  // ---- the job ----------------------------------------------------------------
  async function runJob(job) {
    currentJobId = job.jobId;
    lastJobInfo = { jobId: job.jobId, workerId: job.workerId, kind: job.kind };
    if (job.webAppUrl) webAppUrl = job.webAppUrl;
    statusBar.start(job.workerId);
    log(`===== nhận job ${job.jobId} (${job.fileName || "?"}) — worker ${job.workerId || "?"} =====`);
    progress(`Đã nhận job ${job.jobId.slice(0, 8)}…`);
    progress("Đang chờ giao diện ChatGPT...");
    // The composer fully rendered and no longer re-rendering (see waitComposerReady).
    let editor = await waitComposerReady();
    log("khung chat ChatGPT đã sẵn sàng");

    // The photo must be attached BEFORE the prompt is typed and sent.
    clearEditor(editor);
    progress("Đang tải ảnh lên ChatGPT...");
    const photos = job.images && job.images.length ? job.images : [job.image];
    job.image = null; job.images = null; // the base64 copies are no longer needed (RAM)
    uploads = [];
    for (let i = 0; i < photos.length; i++) {
      if (photos.length > 1) progress(`Đang tải ảnh ${i + 1}/${photos.length} lên ChatGPT...`);
      let file = base64ToFile(photos[i]);
      photos[i] = null;
      lastUpload = await imageSize(file);
      if (lastUpload) uploads.push(lastUpload);
      log(`ảnh gốc ${lastUpload ? `${lastUpload.w}x${lastUpload.h}` : "?"} — ảnh cùng kích thước hiện ra ngay sau khi gửi sẽ bị loại`);
      editor = await attachImage(editor, file); // the live editor after attaching
      file = null;
    }
    editor = freshEditor() || editor;
    let prompt = job.prompt;
    if (job.analysisPrompt && job.imagePromptTemplate) {
      // Prompt 2 — stage A: ChatGPT studies this mockup → JSON spec → tailored_prompt.
      progress("Chặng A: ChatGPT phân tích mockup → JSON đặc tả → prompt riêng...");
      await typePrompt(editor, job.analysisPrompt);
      const turnsBefore = assistantTurns().length;
      await send(editor);
      const reply = await waitForTailoredReply(turnsBefore, Date.now());
      const local = parseAnalysis(reply);
      // The web app parses and stores it (JSON spec + tailored_prompt, for review); its
      // reading wins, the local one is the fallback when the web app cannot be reached.
      let tailored = null;
      try {
        const saved = await chrome.runtime.sendMessage({
          type: "POD_TAILORED_PROMPT", jobId: job.jobId, reply: reply.slice(0, 60000),
          tailoredPrompt: local.tailored, spec: local.spec,
        });
        tailored = saved && saved.tailoredPrompt;
        if (!tailored) log(`web app không lưu được prompt riêng: ${(saved && saved.error) || "?"}`);
      } catch (err) {
        log(`không gửi được prompt riêng về web app: ${err.message}`);
      }
      tailored = tailored || local.tailored;
      if (!tailored) {
        throw new Error(`ChatGPT không viết được prompt riêng cho ảnh: "${reply.replace(/\s+/g, " ").slice(0, 200)}"`);
      }
      log(`tailored_prompt (${tailored.length} ký tự, JSON đặc tả: ${local.spec ? "có" : "không"}):\n${tailored}`);
      prompt = job.imagePromptTemplate.split(job.tailoredPlaceholder || "{{TAILORED_IMAGE_PROMPT}}").join(tailored);
      // Stage B, same chat (the photo is already in it): draw from the locked specification.
      progress("Chặng B: ChatGPT tạo Design theo prompt riêng...");
      editor = await waitComposerReady();
      editor = freshEditor() || editor;
      clearEditor(editor);
    }
    progress("Đang điền prompt...");
    await typePrompt(editor, prompt);

    const known = snapshotImages();
    echoSrcs = new Set();
    log(`trước khi gửi: ${known.elements.size} thẻ <img>, ${known.srcs.size} src trên trang (kể cả ảnh trong khung nhập) — ` +
      "tất cả sẽ bị bỏ qua");

    const initialTurns = assistantTurns().length;
    progress("Đang gửi sang ChatGPT...");
    await send(editor);
    const sentAt = Date.now();

    progress(`Đã gửi prompt (chat ${conversationId() || "mới"}) → đang chờ ảnh...`);
    const { img, how, payload, note } = await waitForResultImage(known, sentAt, initialTurns);
    if (payload) {
      statusBar.done("Đã lấy ảnh kết quả qua API ChatGPT, đang gửi về Web...");
      log(`lấy ảnh (${how}): ${note || ""}`);
      progress("Đang tải ảnh về Web App (qua API ChatGPT)...");
      return payload;
    }
    progress(how === "manual" ? "Đã nhận ảnh (bấm tay) → đang tải ảnh về Web App" : "Đang tải ảnh về Web App...");
    statusBar.done("Đã bắt được ảnh kết quả từ ChatGPT, đang gửi về Web...");
    log(`lấy ảnh (${how}): ${describeImg(img)} — URL: ${imgSrc(img).slice(0, 120)}`);
    return imagePayload(img);
  }

  // ---- stage 1: the tailored_image_prompt ------------------------------------
  const TAILORED_RE = /<<<\s*TAILORED_IMAGE_PROMPT\s*([\s\S]*?)\s*TAILORED_IMAGE_PROMPT\s*>>>/;
  function extractTailored(reply) {
    const m = TAILORED_RE.exec(reply || "");
    const text = m ? m[1].trim() : "";
    return text && !text.includes("(the tailored_image_prompt)") ? text.slice(0, 6000) : null;
  }

  // Stage-A reply → { spec, tailored }. ChatGPT shows the ```json block as a
  // code box (the fences are not in innerText, a "json" / "Copy code" label
  // is), so the object is read from the first "{" to the last "}".
  function parseAnalysis(reply) {
    const text = reply || "";
    let spec = null;
    const a = text.indexOf("{");
    const b = text.lastIndexOf("}");
    if (a >= 0 && b > a) {
      const raw = text.slice(a, b + 1);
      for (const attempt of [raw, raw.replace(/,\s*([}\]])/g, "$1")]) {
        try {
          const data = JSON.parse(attempt);
          if (data && typeof data === "object" && !Array.isArray(data)) { spec = data; break; }
        } catch (_) { /* not complete JSON yet */ }
      }
    }
    let tailored = null;
    if (spec && typeof spec.tailored_prompt === "string" && spec.tailored_prompt.trim()) {
      tailored = spec.tailored_prompt.trim();
      delete spec.tailored_prompt;
    }
    tailored = tailored || extractTailored(text);
    if (!tailored && !spec && text.trim().length >= 200) tailored = text.trim();
    return { spec, tailored: tailored ? tailored.slice(0, 6000) : null };
  }
  const analysisComplete = (text) => { const r = parseAnalysis(text); return !!(r.spec && r.tailored) || !!extractTailored(text); };

  // ChatGPT's text answer to the analysis message: done when the closing
  // marker is there and the answer stopped changing (or, without markers,
  // when it has been still for a while).
  function waitForTailoredReply(initialTurns, sentAt) {
    return new Promise((resolve, reject) => {
      let done = false;
      let lastText = "";
      let lastChange = Date.now();
      const finish = (err, value) => {
        if (done) return;
        done = true;
        clearInterval(interval);
        tickListeners.delete(check);
        err ? reject(err) : resolve(value);
      };
      function check() {
        if (done) return;
        const now = Date.now();
        const limited = rateLimitMessage();
        if (limited) {
          const err = new Error(`ChatGPT giới hạn tốc độ: "${limited}"`);
          err.rateLimited = true;
          return finish(err);
        }
        const turns = assistantTurns();
        const turn = turns.length > initialTurns ? turns[turns.length - 1] : null;
        const text = turn ? (turn.innerText || "").trim() : "";
        if (text !== lastText) { lastText = text; lastChange = now; }
        const streaming = queryAll(STOP_BUTTONS).some(isVisible);
        const still = now - lastChange;
        if (text && !streaming && analysisComplete(text) && still >= 1500) return finish(null, text);
        if (text && !streaming && still >= 10000) return finish(null, text);
        statusBar.step(`Chặng A: ChatGPT đang phân tích mockup (${Math.round((now - sentAt) / 1000)}s)...`);
        if (now - sentAt > TIMEOUTS.tailored) {
          return text ? finish(null, text)
            : finish(new Error(`Hết ${TIMEOUTS.tailored / 1000}s chờ ChatGPT viết prompt riêng cho ảnh`));
        }
      }
      const interval = setInterval(check, SCAN_MS);
      tickListeners.add(check);
      check();
    });
  }

  // Every element matching ``selectors``, also inside shadow roots.
  function deepQueryAll(selectors, root = document) {
    const found = [];
    const walk = (node) => {
      for (const sel of selectors) for (const el of node.querySelectorAll(sel)) if (!found.includes(el)) found.push(el);
      for (const el of node.querySelectorAll("*")) if (el.shadowRoot) walk(el.shadowRoot);
    };
    walk(root);
    return found;
  }

  // ---- messages from background.js ------------------------------------------
  let running = false;

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "POD_TICK") {
      for (const fn of [...tickListeners]) fn();
      sendResponse({ ok: true });
      return;
    }
    if (msg?.type === "POD_PING" || msg?.type === "POD_RUN_JOB") {
      // Only the extension's worker tabs get these (see background.js refreshOldTabs).
      document.documentElement.dataset.podWorker = msg.job?.workerId || document.documentElement.dataset.podWorker || "chatgpt";
    }
    if (msg?.type === "POD_PING") {
      sendResponse({ ready: true, busy: running });
      return;
    }
    // background.js could not download a chatgpt.com image URL: read it here
    // (same origin, with the page's login cookies).
    if (msg?.type === "POD_READ_IMAGE") {
      log(`background nhờ đọc ảnh: ${String(msg.url).slice(0, 100)}`);
      readAsDataUrl(msg.url)
        .then((dataUrl) => sendResponse({ dataUrl }))
        .catch((err) => sendResponse({ error: err.message }));
      return true;
    }
    // "📥 Lấy lại ảnh" from the web app: the newest finished image of one of
    // the chats a design ran in (newest chat first). Read-only.
    if (msg?.type === "POD_REFETCH") {
      (async () => {
        const errors = [];
        for (const convId of msg.conversations || []) {
          try {
            const got = await imageFromChat(convId);
            if (got.found) {
              log(`lấy lại ảnh job ${msg.jobId}: chat ${convId} có ảnh ${got.asset.w}x${got.asset.h}`);
              return sendResponse({ ...got.payload, conversationId: convId });
            }
            errors.push(`chat ${convId.slice(0, 8)}…: ${got.total ? "ảnh chưa tạo xong" : "không có ảnh"}`);
          } catch (err) {
            errors.push(`chat ${convId.slice(0, 8)}…: ${err.message}`);
          }
        }
        sendResponse({ error: errors.join("; ") || "không có đoạn chat nào" });
      })();
      return true;
    }
    if (msg?.type !== "POD_RUN_JOB") return;
    if (running) {
      log(`từ chối job ${msg.job?.jobId}: đang chạy job khác`);
      sendResponse({ accepted: false, reason: "Tab ChatGPT đang chạy tác vụ khác" });
      return;
    }
    running = true;
    sendResponse({ accepted: true });

    const { jobId } = msg.job;
    const job = msg.job;
    msg.job = null;
    runJob(job)
      .then((result) => {
        log(`gửi kết quả job ${jobId} cho background`);
        statusBar.done(`đã gửi ảnh job ${jobId.slice(0, 8)}… về Web App`);
        return chrome.runtime.sendMessage({ type: "POD_JOB_RESULT", jobId, workerId: job.workerId, ...result });
      })
      .catch((err) => {
        log(`job ${jobId} lỗi: ${err.message || err}`);
        statusBar.error(err.message || String(err));
        if (err.rateLimited) {
          return chrome.runtime.sendMessage({ type: "POD_RATE_LIMITED", jobId, reason: err.message });
        }
        return chrome.runtime.sendMessage({ type: "POD_JOB_ERROR", jobId, error: err.message || String(err) });
      })
      .finally(() => { running = false; });
  });

  // Test harness only (jsdom): pages cannot set this — content scripts run in an isolated world.
  if (typeof window.__POD_TEST_HOOK__ === "function") {
    window.__POD_TEST_HOOK__({
      snapshotImages,
      setUploads: (list) => { uploads = list; },
      attachImage, waitComposerReady, freshEditor, attachmentSigns,
      extractTailored, parseAnalysis, waitForTailoredReply, assistantTurns,
      generatedAssets, imageFromChat, waitForResultImage, conversationId,
    });
  }

  createEmergencyButton();
  statusBar.idle();
  log(`content script v${VERSION} sẵn sàng`);
})();
