// Listing area of each design card (right side of the row), by flow:
//   ⚡ auto   — Luồng 1 Auto-Listing: [original] → [design] → [new listing
//              photo + PNG/JPG/redo] and the SEO filled in automatically.
//   🎨 studio — Luồng 2 Custom Studio: option pills → variants, each with
//              its photo and SEO.
//   📦 scrape — Tạo listing dựa trên Data cào (photo status SCRAPE): no design,
//              no QA — [product photo] → [new listing photo] + SEO, same
//              layout and buttons as ⚡ auto.
// index.html calls PodListing.renderCard / applyBatch / setFlow / busy.
(function () {
  "use strict";

  const OPTIONS = {
    garment: ["T-Shirt", "Sweatshirt", "Hoodie", "Tank Top", "Long Sleeve"],
    color: ["Black", "White", "Navy", "Gray", "Yellow", "Sand / Cream", "Forest Green", "Maroon", "Light Pink", "Washed Charcoal"],
    brand: ["Gildan", "Comfort Colors", "Bella+Canvas", "Champion"],
    style: ["Vintage", "Retro", "Dễ thương", "Basic", "Streetwear", "Minimalist"],
    scene: ["Áo treo", "Nền gạch", "Trải thảm", "Áo gấp", "Người mẫu mặc"],
  };
  const COLOR_HEX = {
    Black: "#111111", White: "#FFFFFF", Navy: "#1F2A44", Gray: "#9CA3AF", Yellow: "#F6D55C",
    "Sand / Cream": "#E8DCC4", "Forest Green": "#2F4F3A", Maroon: "#6B1F2A", "Light Pink": "#F4C6CF",
    "Washed Charcoal": "#4A4A4A",
  };
  const GROUPS = [["garment", "Loại áo"], ["color", "Màu"], ["brand", "Brand"], ["style", "Phong cách"], ["scene", "Nền"]];
  const BRAND_HINT = {
    Gildan: "Form cổ điển, vải dày vừa", "Comfort Colors": "Nhuộm sau may, form rộng, vải wash vintage",
    "Bella+Canvas": "Form hiện đại, vải mỏng mềm", Champion: "Form thể thao, vải dày chắc",
  };
  const BTN = "rounded-md px-2 py-0.5 text-xs font-medium";

  const views = new Map(); // design jobId -> view state
  const flow = () => (document.body.dataset.flow === "studio" ? "studio" : "auto");
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const toast = (msg, kind = "success") => (typeof showResult === "function" ? showResult(msg, kind) : alert(msg));
  const wake = () => { if (typeof wakeWorkers === "function") wakeWorkers(); if (typeof ensureBatchPoll === "function") ensureBatchPoll(); };
  const busyItem = (l) => l && (l.status === "PENDING" || l.status === "PROCESSING");
  const seoBusy = (l) => l && l.status === "COMPLETED" && (l.seoStatus === "PENDING" || l.seoStatus === "PROCESSING");
  const secsSince = (iso) => (iso ? Math.max(0, Math.round((Date.now() - Date.parse(iso)) / 1000)) : 0);

  async function api(url, options = {}) {
    const res = await fetch(url, { ...options, headers: options.body ? { "Content-Type": "application/json" } : undefined });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || `HTTP ${res.status}`);
    return data;
  }

  async function copyText(text, btn) {
    try { await navigator.clipboard.writeText(text); } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    const old = btn.textContent;
    btn.textContent = "✓";
    setTimeout(() => { btn.textContent = old; }, 1000);
  }

  // ---- zoom viewer -----------------------------------------------------------
  function zoom(url, caption) {
    let box = document.getElementById("listing-zoom");
    if (!box) {
      box = document.createElement("div");
      box.id = "listing-zoom";
      box.className = "fixed inset-0 z-50 hidden flex-col items-center justify-center bg-black/80 p-4";
      box.innerHTML = `<img class="max-h-[88vh] max-w-[95vw] rounded-lg bg-white object-contain shadow-2xl" alt="" />
        <p class="cap mt-2 text-sm text-white"></p>`;
      box.addEventListener("click", () => { box.classList.add("hidden"); box.classList.remove("flex"); });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape") { box.classList.add("hidden"); box.classList.remove("flex"); } });
      document.body.appendChild(box);
    }
    box.querySelector("img").src = url;
    box.querySelector(".cap").textContent = caption || "";
    box.classList.remove("hidden");
    box.classList.add("flex");
  }

  // ---- SEO editor: title, tag chips, description --------------------------------
  // Polling never overwrites what is being typed.
  function seoEditor(compact) {
    const el = document.createElement("div");
    el.className = "seo space-y-1.5";
    const head = (label, cls, extra = "") => `<div class="flex items-center gap-1">
        <span class="text-[11px] font-semibold uppercase tracking-wide text-slate-500">${label}</span>
        <span class="${cls}-n text-[11px] text-slate-400"></span>${extra}
        <button type="button" class="cp-${cls} ml-auto ${BTN} border border-slate-200 text-slate-600 hover:bg-slate-100" title="Copy">Copy</button></div>`;
    el.innerHTML = `
      <div>${head("Title", "title", '<button type="button" class="redo ml-2 text-[11px] text-sky-700 hover:underline" title="ChatGPT xem lại ảnh và viết lại Title, Tags, Description">✨ Viết lại</button>')}
        <textarea rows="2" class="title mt-0.5 w-full resize-none rounded-md border border-slate-200 px-2 py-1 text-sm focus:border-sky-400 focus:outline-none"></textarea></div>
      <div>${head("Tags", "tags")}
        <div class="chips mt-0.5 flex flex-wrap gap-1 rounded-md border border-slate-200 p-1">
          <input class="tag-in min-w-[6rem] flex-1 border-0 px-1 py-0.5 text-xs outline-none" placeholder="+ tag" />
        </div></div>
      <div class="desc-wrap ${compact ? "hidden" : ""}">${head("Description", "desc")}
        <textarea rows="${compact ? 4 : 5}" class="desc mt-0.5 w-full resize-none overflow-hidden rounded-md border border-slate-200 px-2 py-1 text-sm focus:border-sky-400 focus:outline-none"></textarea></div>
      <div class="flex items-center gap-2">
        ${compact ? '<button type="button" class="more text-[11px] text-sky-700 hover:underline">Description ▾</button>' : ""}
        <span class="note text-[11px] text-slate-400"></span></div>`;
    const ed = { el, id: null, tags: [], dirty: false, shown: null };
    const title = el.querySelector(".title");
    const desc = el.querySelector(".desc");
    const tagIn = el.querySelector(".tag-in");
    const note = el.querySelector(".note");
    // Height follows the text, so the full description is always visible.
    const fit = (ta) => {
      if (!ta.offsetParent) return; // hidden (compact card): fitted when opened
      ta.style.height = "auto";
      ta.style.height = `${ta.scrollHeight + 2}px`;
    };
    const fitAll = () => { fit(title); fit(desc); };
    const counts = () => {
      el.querySelector(".title-n").textContent = `${title.value.length}/140`;
      el.querySelector(".tags-n").textContent = `${ed.tags.length}/3`;
    };
    const drawTags = () => {
      for (const chip of el.querySelectorAll(".chip")) chip.remove();
      for (const [i, tag] of ed.tags.entries()) {
        const chip = document.createElement("span");
        chip.className = "chip inline-flex items-center gap-0.5 rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-700";
        chip.innerHTML = `${esc(tag)}<button type="button" class="ml-0.5 text-slate-400 hover:text-red-600">×</button>`;
        chip.querySelector("button").addEventListener("click", () => { ed.tags.splice(i, 1); drawTags(); save(); });
        tagIn.before(chip);
      }
      counts();
    };
    let timer = null;
    const save = () => {
      ed.dirty = true;
      clearTimeout(timer);
      timer = setTimeout(async () => {
        if (!ed.id) return;
        try {
          await api(`/api/listings/${ed.id}`, { method: "PATCH", body: JSON.stringify({ title: title.value, tags: ed.tags, description: desc.value }) });
          note.textContent = "Đã lưu ✓";
          setTimeout(() => { if (note.textContent === "Đã lưu ✓") note.textContent = ""; }, 1500);
        } catch (err) { note.textContent = "Lỗi lưu: " + err.message; }
        ed.dirty = false;
      }, 600);
    };
    title.addEventListener("input", () => { counts(); fit(title); save(); });
    desc.addEventListener("input", () => { fit(desc); save(); });
    window.addEventListener("resize", fitAll);
    const addTags = () => {
      const parts = tagIn.value.split(",").map((t) => t.trim()).filter(Boolean);
      if (!parts.length) return;
      for (const t of parts) if (!ed.tags.includes(t)) ed.tags.push(t);
      tagIn.value = "";
      drawTags();
      save();
    };
    tagIn.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === ",") { e.preventDefault(); addTags(); }
      else if (e.key === "Backspace" && !tagIn.value && ed.tags.length) { ed.tags.pop(); drawTags(); save(); }
    });
    tagIn.addEventListener("blur", addTags);
    el.querySelector(".cp-title").addEventListener("click", (e) => copyText(title.value, e.target));
    el.querySelector(".cp-tags").addEventListener("click", (e) => copyText(ed.tags.join(", "), e.target));
    el.querySelector(".cp-desc").addEventListener("click", (e) => copyText(desc.value, e.target));
    const more = el.querySelector(".more");
    if (more) more.addEventListener("click", () => {
      const wrap = el.querySelector(".desc-wrap");
      wrap.classList.toggle("hidden");
      more.textContent = wrap.classList.contains("hidden") ? "Description ▾" : "Description ▴";
      fitAll();
    });
    el.querySelector(".redo").addEventListener("click", async () => {
      if (!ed.id) return;
      try { await api(`/api/listings/${ed.id}/seo`, { method: "POST" }); ed.shown = null; note.textContent = "✨ ChatGPT đang viết SEO…"; wake(); }
      catch (err) { toast(err.message, "error"); }
    });
    ed.set = (item) => {
      ed.id = item.listingId;
      const writing = seoBusy(item);
      el.classList.toggle("animate-pulse", writing && !item.seo.title);
      if (writing) note.textContent = "✨ ChatGPT đang viết SEO…";
      else if (item.seoStatus === "FAILED") note.textContent = "Chưa viết được SEO — bấm ✨ Viết lại";
      else if (/ChatGPT đang viết|Chưa viết được/.test(note.textContent)) note.textContent = "";
      el.querySelector(".redo").classList.toggle("hidden", writing);
      const seo = item.seo || { title: "", tags: [], description: "" };
      const key = JSON.stringify(seo);
      if (ed.dirty || key === ed.shown || el.contains(document.activeElement)) return;
      ed.shown = key;
      title.value = seo.title || "";
      desc.value = seo.description || "";
      ed.tags = [...(seo.tags || [])];
      drawTags();
      requestAnimationFrame(fitAll);
    };
    counts();
    return ed;
  }

  // ---- ⚡ Luồng 1: Auto-Listing -------------------------------------------------
  function buildAuto(v) {
    const col = v.col;
    col.innerHTML = `
      <div class="flex flex-col gap-3 sm:flex-row">
        <div class="shrink-0">
          <div class="flex items-center gap-1">
            <span class="hidden text-slate-300 lg:inline">→</span>
            <div class="w-[150px]">
              <div class="a-wait flex h-32 flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-slate-200 px-2 text-center text-slate-400"></div>
              <img class="a-img hidden h-32 w-full cursor-zoom-in rounded-lg border border-sky-200 bg-slate-50 object-contain" alt="Ảnh Listing" title="Ảnh Listing — bấm để phóng to" />
            </div>
          </div>
          <div class="a-actions mt-1 hidden flex-wrap gap-1 lg:pl-4">
            <a class="a-png ${BTN} bg-emerald-600 text-white hover:bg-emerald-700">PNG</a>
            <a class="a-jpg ${BTN} bg-emerald-600 text-white hover:bg-emerald-700">JPG</a>
            <button type="button" class="a-again ${BTN} border border-slate-300 text-slate-700 hover:bg-slate-100" title="Tạo ảnh Listing khác">↻ Tạo lại</button>
          </div>
        </div>
        <div class="a-seo min-w-0 flex-1"></div>
      </div>`;
    v.aSeo = seoEditor(false);
    col.querySelector(".a-seo").appendChild(v.aSeo.el);
    col.querySelector(".a-img").addEventListener("click", (e) => zoom(e.target.src, v.card.name + " — Listing"));
    col.querySelector(".a-again").addEventListener("click", () => runAuto(v));
  }

  function renderAuto(v) {
    const job = v.card.job;
    const col = v.col;
    const auto = (job && job.listings || []).find((l) => l.kind === "LISTING_AUTO_CLONE");
    const ready = designReady(job);
    const qa = (job && job.qa) || {};
    const wait = col.querySelector(".a-wait");
    let html = "";
    const info = (typeof batch !== "undefined" && batch.info) || {};
    const phase1 = !!(info.maxRuns && !info.runsDone); // Pha 1: listings wait for the whole batch
    if (!auto && phase1) {
      const passed = qa.status === "QA_DONE" && qa.result && qa.result.verdict === "PASS";
      const run = `lượt ${info.run || 1}/${info.maxRuns}`;
      if (!ready) html = `🎨 Đang tách Design (${run})`;
      else if (qa.status === "QA_PENDING" || qa.status === "QA_PROCESSING") html = `⏳ Chờ QA (${run})`;
      else if (passed) html = `<span class="text-emerald-700">✅ Đạt ${qa.result.score}</span><span>Listing tạo khi cả lô xong Pha 1 (${run})</span>`;
      else if (qa.status === "QA_DONE") html = `<span class="text-amber-700">Chưa đạt ${qa.result.score}</span><span>Sẽ tách lại ở lượt sau</span>`;
      else html = `⏳ Chờ cả lô xong Pha 1 (${run})`;
    } else if (!auto) {
      if (!ready) html = "Chờ Design";
      else if (qa.status === "QA_PENDING" || qa.status === "QA_PROCESSING") html = "⏳ Chờ QA";
      else if (qa.status === "QA_ERROR") {
        // No score: not passed, so no automatic listing.
        html = `<span class="text-slate-600" title="${esc(qa.error)}">⚠️ Chưa có điểm QA (${esc(qa.errorLabel || "lỗi")})</span><button type="button" class="a-run ${BTN} bg-sky-600 text-white hover:bg-sky-700">Vẫn tạo Listing</button>`;
      } else if (qa.status === "QA_DONE" && qa.result && qa.result.verdict !== "PASS") {
        // Not passed (<= 90): redone in the next run, or after run 3 by hand.
        html = `<span class="text-red-600">Chưa đạt sau ${job.run || 1}/3 lượt (${qa.result.score} ≤ 90)</span><button type="button" class="a-run ${BTN} bg-sky-600 text-white hover:bg-sky-700">Vẫn tạo Listing</button>`;
      } else html = `<button type="button" class="a-run ${BTN} bg-sky-600 text-white hover:bg-sky-700">Tạo Listing</button>`;
    } else html = progressHtml(auto);
    paint(v, auto, html);
  }

  // A listing on its way (or failed): never an older (or wrong) image meanwhile.
  function progressHtml(item) {
    if (item.status === "COMPLETED" && item.result) return "";
    if (item.status === "FAILED") return `<span class="text-red-600" title="${esc(item.error)}">Lỗi tạo ảnh</span><span class="line-clamp-2 text-[10px] text-red-500">${esc(item.error)}</span><button type="button" class="a-run ${BTN} bg-sky-600 text-white hover:bg-sky-700">Thử lại</button>`;
    if (item.status === "PROCESSING") return `<span class="text-indigo-700">🎨 Đang tạo ảnh mockup…</span><span>${secsSince(item.startedAt)}s</span>`;
    return "⏳ Đang chờ tab ChatGPT";
  }

  // 📦 Data cào: the product photo goes straight to its listing (no design, no QA).
  function renderScrape(v) {
    const item = (v.card.job.listings || []).find((l) => l.kind === "LISTING_SCRAPE");
    const html = item ? progressHtml(item)
      : `<span>Chưa có Listing</span><button type="button" class="a-run ${BTN} bg-sky-600 text-white hover:bg-sky-700">Tạo Listing</button>`;
    paint(v, item, html);
  }

  function paint(v, auto, html) {
    const col = v.col;
    const wait = col.querySelector(".a-wait");
    if (wait.dataset.html !== html) {
      wait.dataset.html = html;
      wait.innerHTML = html;
      const run = wait.querySelector(".a-run");
      if (run) run.addEventListener("click", () => runAuto(v));
    }
    const has = !!(auto && auto.result && auto.status === "COMPLETED");
    wait.classList.toggle("hidden", has);
    wait.classList.toggle("flex", !has);
    const img = col.querySelector(".a-img");
    img.classList.toggle("hidden", !has);
    const actions = col.querySelector(".a-actions");
    actions.classList.toggle("hidden", !has);
    actions.classList.toggle("flex", has);
    col.querySelector(".a-seo").classList.toggle("invisible", !(auto && auto.result));
    if (auto && auto.result) v.aSeo.set(auto);
    if (has) {
      if (img.getAttribute("src") !== auto.result.url) img.src = auto.result.url;
      col.querySelector(".a-png").href = `/api/listings/${auto.listingId}/image?download=true`;
      col.querySelector(".a-jpg").href = `/api/listings/${auto.listingId}/image?format=jpg&download=true`;
      col.querySelector(".a-again").disabled = false;
    }
  }

  async function runAuto(v) {
    try {
      const kind = v.mode === "scrape" ? "scrape" : "auto";
      const data = await api(`/api/design-jobs/${v.card.job.jobId}/listings`, { method: "POST", body: JSON.stringify({ kind }) });
      v.card.job.listings = data.listings;
      render(v);
      wake();
    } catch (err) { toast("Không tạo được Listing: " + err.message, "error"); }
  }

  // ---- 🎨 Luồng 2: Custom Studio --------------------------------------------------
  function buildStudio(v) {
    const col = v.col;
    col.innerHTML = `
      <p class="s-wait py-2 text-slate-400">Chọn biến thể khi Design đã tách xong.</p>
      <div class="s-body hidden">
        <div class="s-opts space-y-1"></div>
        <div class="s-action mt-2 hidden items-center gap-2">
          <button type="button" class="s-run rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"></button>
          <button type="button" class="s-all text-[11px] text-indigo-700 hover:underline">Áp dụng cho mọi Design đạt PASS</button>
          <button type="button" class="s-clear ml-auto text-[11px] text-slate-400 hover:text-slate-600">Bỏ chọn</button>
        </div>
        <div class="s-grid mt-2 grid gap-2 xl:grid-cols-2"></div>
      </div>`;
    const box = col.querySelector(".s-opts");
    for (const [key, label] of GROUPS) {
      const row = document.createElement("div");
      row.className = "flex items-start gap-2";
      row.innerHTML = `<span class="w-16 shrink-0 pt-0.5 text-[11px] font-semibold text-slate-400">${label}</span><div class="opts flex flex-wrap gap-1"></div>`;
      const opts = row.querySelector(".opts");
      for (const value of OPTIONS[key]) {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.key = key;
        b.dataset.value = value;
        b.className = "pill inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] transition";
        b.innerHTML = (key === "color" ? `<span class="inline-block h-2.5 w-2.5 rounded-full ring-1 ring-slate-300" style="background:${COLOR_HEX[value]}"></span>` : "") + esc(value);
        if (key === "brand") b.title = BRAND_HINT[value];
        b.addEventListener("click", () => {
          const list = v.choices[key];
          const i = list.indexOf(value);
          if (i >= 0) list.splice(i, 1); else list.push(value);
          paintPills(v);
        });
        opts.appendChild(b);
      }
      if (key === "garment") {
        const extra = document.createElement("input");
        extra.className = "g-extra w-28 rounded-full border border-dashed border-slate-300 px-2 py-0.5 text-[11px] focus:border-indigo-400 focus:outline-none";
        extra.placeholder = "+ loại khác";
        extra.maxLength = 40;
        extra.value = v.extra || "";
        extra.addEventListener("input", () => { v.extra = extra.value; paintPills(v); });
        opts.appendChild(extra);
      }
      box.appendChild(row);
    }
    col.querySelector(".s-run").addEventListener("click", () => runCustom(v));
    col.querySelector(".s-all").addEventListener("click", () => runCustomAll(v));
    col.querySelector(".s-clear").addEventListener("click", () => {
      for (const k of Object.keys(v.choices)) v.choices[k] = [];
      v.extra = "";
      col.querySelector(".g-extra").value = "";
      paintPills(v);
    });
    v.children = new Map();
    paintPills(v);
  }

  function currentChoices(v) {
    const extra = (v.extra || "").trim();
    return { ...v.choices, garment: [...v.choices.garment, ...(extra ? [extra] : [])] };
  }
  function variantCount(c) {
    if (!c.garment.length || !c.color.length) return 0;
    return ["garment", "color", "brand", "style", "scene"].reduce((n, k) => n * Math.max(1, c[k].length), 1);
  }

  function paintPills(v) {
    for (const b of v.col.querySelectorAll(".pill")) {
      const on = v.choices[b.dataset.key].includes(b.dataset.value);
      b.classList.toggle("bg-indigo-600", on);
      b.classList.toggle("border-indigo-600", on);
      b.classList.toggle("text-white", on);
      b.classList.toggle("bg-white", !on);
      b.classList.toggle("border-slate-200", !on);
      b.classList.toggle("text-slate-600", !on);
      b.classList.toggle("hover:border-indigo-300", !on);
    }
    const n = variantCount(currentChoices(v));
    const action = v.col.querySelector(".s-action");
    action.classList.toggle("hidden", n === 0);
    action.classList.toggle("flex", n > 0);
    const run = v.col.querySelector(".s-run");
    run.disabled = n > 30;
    run.classList.toggle("opacity-50", n > 30);
    run.textContent = n > 30 ? `${n} biến thể — tối đa 30` : `Tạo ${n} biến thể`;
  }

  async function runCustom(v) {
    const run = v.col.querySelector(".s-run");
    run.disabled = true;
    try {
      const data = await api(`/api/design-jobs/${v.card.job.jobId}/listings`, {
        method: "POST", body: JSON.stringify({ kind: "custom", choices: currentChoices(v) }),
      });
      v.card.job.listings = data.listings;
      render(v);
      wake();
    } catch (err) { toast("Không tạo được biến thể: " + err.message, "error"); }
    finally { run.disabled = false; paintPills(v); }
  }

  async function runCustomAll(v) {
    const choices = currentChoices(v);
    const n = variantCount(choices);
    if (typeof batch === "undefined" || !batch.id || !n) return;
    if (!confirm(`Tạo ${n} biến thể cho mỗi Design đạt PASS trong lô?`)) return;
    try {
      const data = await api(`/api/batches/${batch.id}/listings`, { method: "POST", body: JSON.stringify({ kind: "custom", choices }) });
      toast(`Đã thêm ${data.created} listing cho ${data.designs} Design đạt PASS.`);
      wake();
    } catch (err) { toast(err.message, "error"); }
  }

  function childCard(v, item) {
    const el = document.createElement("div");
    el.className = "rounded-lg border border-slate-200 p-2";
    el.innerHTML = `
      <div class="flex gap-2">
        <div class="w-24 shrink-0">
          <div class="c-wait flex h-24 items-center justify-center rounded-md border border-dashed border-slate-200 px-1 text-center text-[11px] text-slate-400"></div>
          <img class="c-img hidden h-24 w-full cursor-zoom-in rounded-md border border-slate-200 bg-slate-50 object-contain" alt="" />
        </div>
        <div class="min-w-0 flex-1">
          <div class="flex items-start gap-1">
            <p class="c-label min-w-0 flex-1 truncate text-xs font-semibold"></p>
            <a class="c-dl ${BTN} hidden bg-emerald-600 text-white hover:bg-emerald-700" title="Tải PNG">PNG</a>
            <button type="button" class="c-rerun ${BTN} border border-slate-200 text-slate-600 hover:bg-slate-100" title="Tạo lại ảnh">↻</button>
            <button type="button" class="c-del ${BTN} border border-slate-200 text-slate-400 hover:bg-red-50 hover:text-red-600" title="Xóa">✕</button>
          </div>
          <div class="c-seo mt-1"></div>
        </div>
      </div>`;
    const child = { el, item, seo: seoEditor(true) };
    el.querySelector(".c-seo").appendChild(child.seo.el);
    el.querySelector(".c-img").addEventListener("click", () => child.item.result && zoom(child.item.result.url, child.item.label));
    el.querySelector(".c-rerun").addEventListener("click", async () => {
      try { await api(`/api/listings/${child.item.listingId}/rerun`, { method: "POST" }); wake(); }
      catch (err) { toast(err.message, "error"); }
    });
    el.querySelector(".c-del").addEventListener("click", async () => {
      if (!confirm(`Xóa biến thể "${child.item.label}"?`)) return;
      try {
        await api(`/api/listings/${child.item.listingId}`, { method: "DELETE" });
        v.card.job.listings = (v.card.job.listings || []).filter((l) => l.listingId !== child.item.listingId);
        render(v);
      } catch (err) { toast(err.message, "error"); }
    });
    return child;
  }

  function renderChild(child) {
    const { el, item } = child;
    el.querySelector(".c-label").textContent = item.label;
    el.querySelector(".c-label").title = item.label;
    const has = !!item.result && item.status === "COMPLETED"; // never an old image while a new one is made
    const img = el.querySelector(".c-img");
    if (has && img.getAttribute("src") !== item.result.url) img.src = item.result.url;
    img.classList.toggle("hidden", !has);
    const wait = el.querySelector(".c-wait");
    wait.classList.toggle("hidden", has);
    wait.innerHTML = item.status === "FAILED" ? `<span class="text-red-600" title="${esc(item.error)}">Lỗi — bấm ↻</span>`
      : item.status === "PROCESSING" ? `🎨 Đang tạo mockup ${secsSince(item.startedAt)}s` : "⏳ Đang chờ";
    el.querySelector(".c-dl").classList.toggle("hidden", !has);
    if (has) el.querySelector(".c-dl").href = `/api/listings/${item.listingId}/image?download=true`;
    const rerun = el.querySelector(".c-rerun");
    rerun.disabled = busyItem(item);
    rerun.classList.toggle("opacity-40", rerun.disabled);
    el.querySelector(".c-seo").classList.toggle("hidden", !item.result);
    if (item.result) child.seo.set(item);
  }

  function renderStudio(v) {
    const job = v.card.job;
    const ready = designReady(job);
    v.col.querySelector(".s-wait").classList.toggle("hidden", ready);
    v.col.querySelector(".s-body").classList.toggle("hidden", !ready);
    if (!ready) return;
    const customs = (job.listings || []).filter((l) => l.kind === "LISTING_CUSTOM");
    const grid = v.col.querySelector(".s-grid");
    const ids = new Set(customs.map((l) => l.listingId));
    for (const [id, child] of v.children) if (!ids.has(id)) { child.el.remove(); v.children.delete(id); }
    for (const item of customs) {
      let child = v.children.get(item.listingId);
      if (!child) { child = childCard(v, item); v.children.set(item.listingId, child); grid.appendChild(child.el); }
      child.item = item;
      renderChild(child);
    }
  }

  // ---- card glue -------------------------------------------------------------------
  function designReady(job) {
    return !!(job && job.status === "COMPLETED" && job.cutout && job.cutout.status === "DONE");
  }
  const isScrape = (job) => !!(job && job.status === "SCRAPE");
  // Something to download: a finished design, or a Data cào listing photo.
  const hasProduct = (job) => designReady(job) || (isScrape(job) && (job.listings || []).some((l) => l.result));

  function render(v) {
    const mode = isScrape(v.card.job) ? "scrape" : flow();
    if (v.mode !== mode) {
      v.mode = mode;
      if (mode === "studio") buildStudio(v); else buildAuto(v);
    }
    if (mode === "scrape") renderScrape(v); else if (mode === "auto") renderAuto(v); else renderStudio(v);
  }

  function renderCard(card) {
    const col = card.el.querySelector(".listing-col");
    if (!col || !card.job) return;
    let v = views.get(card.job.jobId);
    if (!v || v.col !== col) {
      v = { card, col, mode: null, choices: { garment: [], color: [], brand: [], style: [], scene: [] }, extra: "" };
      views.set(card.job.jobId, v);
    }
    v.card = card;
    render(v);
    // "Trọn bộ" ZIP of this product next to the design's PNG button.
    let zip = card.el.querySelector(".pzip");
    if (!zip) {
      zip = document.createElement("a");
      zip.className = `pzip ${BTN} hidden border border-emerald-600 text-emerald-700 hover:bg-emerald-50`;
      zip.textContent = "Trọn bộ .ZIP";
      card.el.querySelector(".dl").after(zip);
    }
    zip.title = isScrape(card.job) ? "Ảnh mẫu + ảnh Listing + listing_info.csv" : "Design 300 DPI + ảnh Listing + listing_info.csv";
    zip.href = `/api/design-jobs/${card.job.jobId}/product-zip`;
    zip.classList.toggle("hidden", !hasProduct(card.job));
  }

  function setFlow() {
    if (typeof batch === "undefined") return;
    for (const card of batch.cards) renderCard(card);
  }

  function applyBatch(data) {
    const ready = data.jobs.filter(hasProduct).length;
    const scrape = data.batch.flow === "scrape";
    const all = data.jobs.flatMap((j) => j.listings || []);
    const done = all.filter((l) => l.result).length;
    const counter = document.getElementById("cnt-listing");
    if (counter) counter.textContent = all.length ? `${done}/${all.length}` : "0";
    const zip = document.getElementById("batch-full-zip");
    if (zip) {
      zip.href = `/api/batches/${data.batch.batchId}/full-zip`;
      zip.textContent = scrape ? `Tải toàn bộ Lô (.ZIP) · ${done} Listing` : `Tải toàn bộ Lô (.ZIP) · ${ready} Design · ${done} Listing`;
      zip.classList.toggle("pointer-events-none", ready === 0);
      zip.classList.toggle("bg-slate-300", ready === 0);
      zip.classList.toggle("bg-sky-700", ready > 0);
    }
    for (const [id, v] of views) if (!v.col.isConnected) views.delete(id);
  }

  function busy(data) {
    return data.jobs.some((j) => (j.listings || []).some((l) => busyItem(l) || seoBusy(l)));
  }

  window.PodListing = { renderCard, applyBatch, setFlow, busy };
  if (typeof batch !== "undefined") setFlow();
})();
