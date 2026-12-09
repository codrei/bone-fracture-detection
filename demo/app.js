// Fracture detector demo: YOLO11n exported to ONNX, run in the browser with ONNX Runtime Web (CPU/wasm).
// Mirrors the notebook's pipeline: square 512 letterbox, per-class NMS at IoU 0.7, class scores already sigmoid-ed.

const S = 512;
const ANCHORS = 5376; // 64*64 + 32*32 + 16*16 for a 512 input
const NAMES = ["elbow", "fingers", "forearm", "humerus", "shoulder", "wrist"];
const MODEL_URL = "model/fracture.onnx";
const MAX_UPLOAD_MB = 20;

const $ = (id) => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const els = {
  empty: $("empty"), status: $("status"), conf: $("conf"), confOut: $("confOut"), showGt: $("showGt"),
  run: $("run"), file: $("file"), summary: $("summary"), list: $("list"), thumbs: $("thumbs"),
};

let ort = null;
let session = null;
let samples = [];
// cur: { img, w, h, gt: [{c,x1,y1,x2,y2}] | null, raw: Float32Array | null, name }
let cur = null;

function setStatus(msg, isError = false) {
  els.status.textContent = msg;
  els.status.classList.toggle("error", isError);
}

// ---------- pre/post-processing (kept identical to the Python reference used to test this page) ----------
function letterboxTensor(img, w, h) {
  const c = document.createElement("canvas");
  c.width = S; c.height = S;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "rgb(114,114,114)";
  g.fillRect(0, 0, S, S);
  const r = Math.min(S / h, S / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const dw = (S - nw) / 2, dh = (S - nh) / 2;
  const left = Math.round(dw - 0.1), top = Math.round(dh - 0.1);
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(img, left, top, nw, nh);
  const { data } = g.getImageData(0, 0, S, S);
  const plane = S * S;
  const t = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    t[i] = data[i * 4] / 255;
    t[plane + i] = data[i * 4 + 1] / 255;
    t[2 * plane + i] = data[i * 4 + 2] / 255;
  }
  return { tensor: t, r, left, top };
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const area = (q) => (q.x2 - q.x1) * (q.y2 - q.y1);
  return inter / (area(a) + area(b) - inter + 1e-9);
}

function decode(raw, meta, w, h, conf) {
  const out = [];
  for (let i = 0; i < ANCHORS; i++) {
    let best = 0, bc = 0;
    for (let k = 0; k < 6; k++) {
      const s = raw[(4 + k) * ANCHORS + i];
      if (s > best) { best = s; bc = k; }
    }
    if (best < conf) continue;
    const cx = raw[i], cy = raw[ANCHORS + i], bw = raw[2 * ANCHORS + i], bh = raw[3 * ANCHORS + i];
    out.push({ c: bc, score: best, x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2 });
  }
  const keep = [];
  for (let c = 0; c < 6; c++) {
    const group = out.filter((d) => d.c === c).sort((a, b) => b.score - a.score);
    while (group.length) {
      const top = group.shift();
      keep.push(top);
      for (let j = group.length - 1; j >= 0; j--) if (iou(top, group[j]) > 0.7) group.splice(j, 1);
    }
  }
  const clip = (v, m) => Math.min(Math.max(v, 0), m);
  return keep
    .map((d) => ({
      c: d.c, score: d.score,
      x1: clip((d.x1 - meta.left) / meta.r, w), y1: clip((d.y1 - meta.top) / meta.r, h),
      x2: clip((d.x2 - meta.left) / meta.r, w), y2: clip((d.y2 - meta.top) / meta.r, h),
    }))
    .sort((a, b) => b.score - a.score);
}

// ---------- model ----------
async function ensureSession() {
  if (session) return session;
  if (typeof WebAssembly === "undefined") throw new Error("This browser does not support WebAssembly.");
  setStatus("Loading the model (about 25 MB, one time)…");
  ort = await import("./vendor/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
  ort.env.wasm.numThreads = 1; // no cross-origin isolation needed
  session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  return session;
}

async function infer() {
  if (!cur) return;
  els.run.disabled = true;
  try {
    const s = await ensureSession();
    setStatus("Running the model…");
    const meta = letterboxTensor(cur.img, cur.w, cur.h);
    cur.meta = meta;
    const feeds = { images: new ort.Tensor("float32", meta.tensor, [1, 3, S, S]) };
    const t0 = performance.now();
    const res = await s.run(feeds);
    cur.raw = res[Object.keys(res)[0]].data;
    setStatus(`Done in ${Math.round(performance.now() - t0)} ms, on your device.`);
    render();
  } catch (e) {
    console.error(e);
    setStatus(`The model could not run: ${e.message || e}. Check your connection and try again.`, true);
  } finally {
    els.run.disabled = !cur;
    els.run.textContent = session ? "Run the model again" : "Run the model (loads about 25 MB the first time)";
  }
}

// ---------- drawing ----------
function currentDetections() {
  if (!cur || !cur.raw) return null;
  return decode(cur.raw, cur.meta, cur.w, cur.h, parseFloat(els.conf.value));
}

function drawBox(b, color, label, dashed, k, below = false) {
  ctx.save();
  ctx.lineWidth = Math.max(2, view.width / 190);
  ctx.strokeStyle = color;
  if (dashed) ctx.setLineDash([k * 9, k * 6]);
  ctx.strokeRect(b.x1 * k, b.y1 * k, (b.x2 - b.x1) * k, (b.y2 - b.y1) * k);
  ctx.restore();
  if (!label) return;
  const fs = Math.max(12, Math.round(view.width / 36));
  ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
  const tw = ctx.measureText(label).width + 8;
  // Annotation labels sit under their box so they never cover a prediction label.
  const ty = below ? Math.min(view.height - fs - 6, b.y2 * k + 2) : Math.max(0, b.y1 * k - fs - 6);
  ctx.fillStyle = color;
  ctx.fillRect(b.x1 * k, ty, tw, fs + 6);
  ctx.fillStyle = "#fff";
  ctx.textBaseline = "top";
  ctx.fillText(label, b.x1 * k + 4, ty + 3);
}

function render() {
  if (!cur) return;
  const cap = 1024;
  const k = Math.min(1, cap / Math.max(cur.w, cur.h));
  view.width = Math.round(cur.w * k);
  view.height = Math.round(cur.h * k);
  ctx.drawImage(cur.img, 0, 0, view.width, view.height);
  els.empty.hidden = true;

  if (cur.gt && els.showGt.checked) for (const g of cur.gt) drawBox(g, "#1f7a4d", NAMES[g.c] + " (annotated)", true, k, true);
  const dets = currentDetections();
  if (dets) for (const d of dets) drawBox(d, "#c1121f", `${NAMES[d.c]} ${d.score.toFixed(2)}`, false, k);
  summarize(dets);
}

function summarize(dets) {
  els.list.innerHTML = "";
  if (!dets) {
    els.summary.hidden = true;
    return;
  }
  els.summary.hidden = false;
  if (cur.gt) {
    const used = new Set();
    let found = 0;
    for (const g of cur.gt) {
      const idx = dets.findIndex((d, i) => !used.has(i) && d.c === g.c && iou(d, g) >= 0.5);
      if (idx >= 0) { used.add(idx); found++; }
    }
    const extra = dets.length - used.size;
    const n = cur.gt.length;
    els.summary.innerHTML = n === 0
      ? `This image has <strong>no annotated fracture</strong>. The model drew <strong>${dets.length}</strong> box${dets.length === 1 ? "" : "es"}${dets.length ? ", all false alarms." : "."}`
      : `Annotated fractures: <strong>${n}</strong>. Found (right class, overlap ≥ 0.5): <strong>${found}</strong>. Missed: <strong>${n - found}</strong>. Extra boxes: <strong>${extra}</strong>.`;
  } else {
    els.summary.innerHTML = dets.length
      ? `The model drew <strong>${dets.length}</strong> box${dets.length === 1 ? "" : "es"}. There is no annotation for your own image, so nothing here says whether they are right.`
      : "No detections above the threshold. That does not mean there is no fracture.";
  }
  for (const d of dets) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${NAMES[d.c]}</span><span class="bar">${(d.score * 100).toFixed(0)}% confidence</span>`;
    els.list.appendChild(li);
  }
}

// ---------- image selection ----------
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("That file could not be read as an image."));
    img.src = src;
  });
}

async function setCurrent(img, name, gt) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  cur = { img, w, h, gt, raw: null, meta: null, name };
  els.run.disabled = false;
  els.run.textContent = session ? "Run the model again" : "Run the model (loads about 25 MB the first time)";
  render();
  if (session) await infer(); // once loaded, every new image runs straight away
  else setStatus("Image ready. Press the button to run the model.");
}

async function pickSample(i, btn) {
  for (const b of els.thumbs.children) b.setAttribute("aria-pressed", String(b === btn));
  const s = samples[i];
  const img = await loadImage(`samples/${s.file}`);
  const w = img.naturalWidth, h = img.naturalHeight;
  const gt = s.gt.map((g) => ({
    c: g.c, x1: (g.x - g.w / 2) * w, y1: (g.y - g.h / 2) * h, x2: (g.x + g.w / 2) * w, y2: (g.y + g.h / 2) * h,
  }));
  await setCurrent(img, s.file, gt);
}

els.file.addEventListener("change", async () => {
  const f = els.file.files[0];
  els.file.value = "";
  if (!f) return;
  if (!/^image\/(png|jpeg|webp)$/.test(f.type)) return setStatus("Please choose a PNG, JPEG or WebP image.", true);
  if (f.size > MAX_UPLOAD_MB * 1024 * 1024) return setStatus(`That image is over ${MAX_UPLOAD_MB} MB. Please choose a smaller one.`, true);
  const url = URL.createObjectURL(f);
  try {
    for (const b of els.thumbs.children) b.setAttribute("aria-pressed", "false");
    const img = await loadImage(url);
    await setCurrent(img, f.name, null);
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    URL.revokeObjectURL(url);
  }
});

els.run.addEventListener("click", infer);
els.conf.addEventListener("input", () => {
  els.confOut.textContent = parseFloat(els.conf.value).toFixed(2);
  render();
});
els.showGt.addEventListener("change", render);

// ---------- start ----------
els.confOut.textContent = parseFloat(els.conf.value).toFixed(2);
try {
  samples = await (await fetch("samples/samples.json")).json();
  samples.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "thumb";
    b.setAttribute("role", "listitem");
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `Sample X-ray ${i + 1}`);
    b.innerHTML = `<img src="samples/${s.file}" alt="" loading="lazy" />`;
    b.addEventListener("click", () => pickSample(i, b).catch((e) => setStatus(e.message, true)));
    els.thumbs.appendChild(b);
  });
} catch (e) {
  setStatus("The sample images could not be loaded.", true);
}

// Hook for automated tests (parity with the Python reference).
window.__demo = {
  async detectSample(i, conf) {
    els.conf.value = String(conf);
    await pickSample(i, els.thumbs.children[i]);
    if (!cur.raw) await infer();
    return currentDetections();
  },
  samples: () => samples,
};
