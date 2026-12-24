// Object masks in the review dashboard: overlay on each camera, and brush editing.
// Masks are COCO RLE (column-major, compact string counts), the same as masks/<pos>.json.
"use strict";

const MASK_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];

const Masks = {
  data: {}, // camera -> {size: [h, w], labels, objects: [{id, label, source, frames: {f: counts}}]}
  decoded: new Map(), // "cam|id|frame" -> Uint8Array (row-major h*w)
  dirty: new Map(), // "cam|id" -> Set of frames changed
  saving: null, // the save under way, if any
  editing: false,
  camera: null,
  object: null,
  brush: 8,
  erase: false,
  painting: false,
  overlays: [], // {name, canvas, v}
  token: 0,
};

// -- RLE ---------------------------------------------------------------------------------------

function rleFromString(s) {
  const counts = [];
  let p = 0;
  while (p < s.length) {
    let x = 0, k = 0, more = true;
    while (more) {
      const c = s.charCodeAt(p) - 48;
      x |= (c & 0x1f) << (5 * k);
      more = (c & 0x20) !== 0;
      p += 1; k += 1;
      if (!more && (c & 0x10)) x |= -1 << (5 * k);
    }
    if (counts.length > 2) x += counts[counts.length - 2];
    counts.push(x);
  }
  return counts;
}

function rleToString(counts) {
  let out = "";
  for (let i = 0; i < counts.length; i++) {
    let x = counts[i] - (i > 2 ? counts[i - 2] : 0);
    let more = true;
    while (more) {
      let c = x & 0x1f;
      x >>= 5;
      more = (c & 0x10) ? x !== -1 : x !== 0;
      if (more) c |= 0x20;
      out += String.fromCharCode(c + 48);
    }
  }
  return out;
}

// Row-major mask (Uint8Array h*w) <-> RLE string (column-major runs, first run of zeros).
function maskDecode(counts, h, w) {
  const m = new Uint8Array(h * w);
  const runs = rleFromString(counts);
  let idx = 0, val = 0;
  for (const r of runs) {
    if (val) for (let j = idx; j < idx + r; j++) m[(j % h) * w + Math.floor(j / h)] = 1;
    idx += r; val ^= 1;
  }
  return m;
}

function maskEncode(m, h, w) {
  const runs = [];
  let cur = 0, run = 0;
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      const v = m[y * w + x];
      if (v !== cur) { runs.push(run); run = 0; cur = v; }
      run += 1;
    }
  }
  runs.push(run);
  return rleToString(runs);
}

// -- loading and drawing -------------------------------------------------------------------------

async function masksLoad() {
  const token = ++Masks.token;
  Masks.data = {}; Masks.decoded.clear(); Masks.dirty.clear();
  Masks.object = null;
  let got;
  try {
    got = await api(`${epURL(S.pos)}/masks`);
  } catch (e) {
    got = { cameras: {}, labels: [] };
  }
  if (token !== Masks.token) return;
  Masks.data = got.cameras || {};
  Masks.labels = got.labels || [];
  Masks.canEdit = got.can_edit !== false;
  const cams = S.videos.map((v) => v.name).filter((n) => S.ep.cameras[n] && S.ep.cameras[n].kind !== "depth");
  if (!Masks.camera || !cams.includes(Masks.camera)) Masks.camera = cams.find((c) => Masks.data[c]) || cams[0] || null;
  buildOverlays();
  renderMasksCard();
  masksDraw();
}

function buildOverlays() {
  Masks.overlays = [];
  for (const v of S.videos) {
    const wrap = v.video.parentElement;
    const c = S.ep.cameras[v.name];
    if (!c || c.kind === "depth") continue;
    const canvas = document.createElement("canvas");
    canvas.className = "mask-overlay";
    canvas.width = c.width; canvas.height = c.height;
    canvas.dataset.camera = v.name;
    wrap.append(canvas);
    const o = { name: v.name, canvas, v };
    Masks.overlays.push(o);
    bindPaint(o);
  }
  placeOverlays();
}

function placeOverlays() {
  for (const o of Masks.overlays) { // cover the video's displayed picture exactly
    const r = o.v.video.getBoundingClientRect(), pr = o.canvas.parentElement.getBoundingClientRect();
    const c = S.ep.cameras[o.name];
    const scale = Math.min(r.width / c.width, r.height / c.height);
    const w = c.width * scale, h = c.height * scale;
    o.canvas.style.left = `${r.left - pr.left + (r.width - w) / 2}px`;
    o.canvas.style.top = `${r.top - pr.top + (r.height - h) / 2}px`;
    o.canvas.style.width = `${w}px`;
    o.canvas.style.height = `${h}px`;
    o.canvas.classList.toggle("editing", Masks.editing && o.name === Masks.camera);
  }
}

function frameOf(name) {
  const v = S.videos.find((x) => x.name === name);
  return v && v.ts.length ? sampleAt(v.ts, S.t) : 0;
}

function maskOf(cam, obj, frame, create) {
  const key = `${cam}|${obj.id}|${frame}`;
  let m = Masks.decoded.get(key);
  if (!m) {
    const [h, w] = Masks.data[cam].size;
    const counts = obj.frames[String(frame)];
    if (!counts && !create) return null;
    m = counts ? maskDecode(counts, h, w) : new Uint8Array(h * w);
    Masks.decoded.set(key, m);
  }
  return m;
}

function hexRGB(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

function masksDraw() {
  for (const o of Masks.overlays) {
    const ctx = o.canvas.getContext("2d");
    const { width: w, height: h } = o.canvas;
    ctx.clearRect(0, 0, w, h);
    const d = Masks.data[o.name];
    if (!d || !$("masks-show").checked) continue;
    const img = ctx.createImageData(w, h);
    const frame = frameOf(o.name);
    for (const obj of d.objects) {
      const m = maskOf(o.name, obj, frame, false);
      if (!m) continue;
      const [r, g, b] = hexRGB(MASK_COLORS[(Masks.labels.indexOf(obj.label) + MASK_COLORS.length) % MASK_COLORS.length]);
      const a = Masks.object === obj.id && o.name === Masks.camera ? 150 : 100;
      for (let i = 0; i < m.length; i++) {
        if (!m[i]) continue;
        img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b; img.data[4 * i + 3] = a;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
}

// -- editing -------------------------------------------------------------------------------------

function currentObject() {
  const d = Masks.data[Masks.camera];
  return d ? d.objects.find((o) => o.id === Masks.object) : null;
}

function bindPaint(o) {
  const paintAt = (ev) => {
    const obj = currentObject();
    if (!obj || o.name !== Masks.camera || Masks.saving) return; // what is being sent stays as it is
    const r = o.canvas.getBoundingClientRect();
    const [h, w] = Masks.data[o.name].size;
    const cx = (ev.clientX - r.left) / r.width * w, cy = (ev.clientY - r.top) / r.height * h;
    const frame = frameOf(o.name);
    const m = maskOf(o.name, obj, frame, true);
    const rad = Masks.brush, val = Masks.erase ? 0 : 1;
    for (let y = Math.max(0, Math.floor(cy - rad)); y <= Math.min(h - 1, Math.ceil(cy + rad)); y++) {
      for (let x = Math.max(0, Math.floor(cx - rad)); x <= Math.min(w - 1, Math.ceil(cx + rad)); x++) {
        if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= rad * rad) m[y * w + x] = val;
      }
    }
    const key = `${o.name}|${obj.id}`;
    if (!Masks.dirty.has(key)) Masks.dirty.set(key, new Set());
    Masks.dirty.get(key).add(frame);
    masksDraw();
    renderMaskState();
  };
  o.canvas.addEventListener("pointerdown", (ev) => {
    if (!Masks.editing || o.name !== Masks.camera) return;
    if (S.playing) setPlaying(false);
    Masks.painting = true;
    o.canvas.setPointerCapture(ev.pointerId);
    paintAt(ev);
    ev.preventDefault();
  });
  o.canvas.addEventListener("pointermove", (ev) => { if (Masks.painting) paintAt(ev); });
  const stop = () => { Masks.painting = false; };
  o.canvas.addEventListener("pointerup", stop);
  o.canvas.addEventListener("pointercancel", stop);
}

function renderMaskState() {
  const n = [...Masks.dirty.values()].reduce((a, s) => a + s.size, 0);
  $("masks-state").textContent = n ? `${n} edited frame${n === 1 ? "" : "s"} not saved` : "";
  $("masks-save").disabled = n === 0;
}

function renderMasksCard() {
  const card = $("masks-card");
  const cams = Masks.overlays.map((o) => o.name);
  card.hidden = cams.length === 0;
  const sel = $("masks-camera");
  sel.replaceChildren(...cams.map((c) => { const op = el("option", null, c.replace(/^observation\.images?\./, "")); op.value = c; return op; }));
  if (Masks.camera) sel.value = Masks.camera;
  const list = $("masks-objects");
  const d = Masks.data[Masks.camera];
  const objs = d ? d.objects : [];
  list.replaceChildren(...objs.map((obj) => {
    const li = el("li", "mask-obj");
    const sw = el("span", "swatch");
    sw.style.background = MASK_COLORS[(Masks.labels.indexOf(obj.label) + MASK_COLORS.length) % MASK_COLORS.length];
    const n = Object.keys(obj.frames).length;
    li.append(sw, el("span", null, `${obj.label} · ${n} frame${n === 1 ? "" : "s"} · ${obj.source}`));
    li.classList.toggle("active", obj.id === Masks.object);
    li.dataset.id = obj.id;
    li.addEventListener("click", () => { Masks.object = obj.id; renderMasksCard(); masksDraw(); });
    return li;
  }));
  $("masks-status").textContent = objs.length ? `${objs.length} object${objs.length === 1 ? "" : "s"}` : "none";
  $("masks-edit").disabled = !Masks.canEdit;
  $("masks-edit").textContent = Masks.editing ? "Stop editing" : "Edit masks";
  $("masks-tools").hidden = !Masks.editing;
  renderMaskState();
  placeOverlays();
}

function addMaskObject(label) {
  label = label.trim();
  if (!label || !Masks.camera || Masks.saving) return;
  const c = S.ep.cameras[Masks.camera];
  if (!Masks.data[Masks.camera]) Masks.data[Masks.camera] = { size: [c.height, c.width], objects: [] };
  const d = Masks.data[Masks.camera];
  const id = d.objects.reduce((a, o) => Math.max(a, o.id), 0) + 1;
  d.objects.push({ id, label, source: "human", frames: {}, isNew: true });
  if (!Masks.labels.includes(label)) Masks.labels.push(label);
  Masks.object = id;
  renderMasksCard();
}

function saveMasks() {
  if (!Masks.saving) Masks.saving = sendMasks().finally(() => { Masks.saving = null; });
  return Masks.saving;
}

// Another episode is about to be opened: edited masks are saved, as ratings and notes are. False if
// that failed and the user would rather stay than lose them.
async function masksLeave() {
  if (Masks.saving) await Masks.saving;
  if (Masks.dirty.size) await saveMasks();
  if (Masks.dirty.size) {
    const why = $("masks-state").textContent;
    if (!confirm(`The masks you edited could not be saved (${why}). Leave this episode and lose them?`)) return false;
  }
  Masks.object = null; // no more painting on this one
  return true;
}

async function sendMasks() {
  if (!Masks.dirty.size) return;
  const url = `${epURL(S.pos)}/masks`;
  $("masks-state").textContent = "saving…";
  try {
    const byCam = {};
    for (const [key, frames] of Masks.dirty) {
      const [cam, id] = key.split("|");
      const d = Masks.data[cam];
      const obj = d.objects.find((o) => String(o.id) === id);
      const [h, w] = d.size;
      const out = {};
      for (const f of frames) {
        const m = Masks.decoded.get(`${cam}|${id}|${f}`);
        out[String(f)] = m && m.some((x) => x) ? maskEncode(m, h, w) : null;
      }
      (byCam[cam] = byCam[cam] || []).push({ id: obj.isNew ? null : obj.id, label: obj.label, frames: out, key: `${cam}|${id}` });
    }
    for (const [camera, objects] of Object.entries(byCam)) {
      const got = await api(url, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ camera, objects: objects.map(({ key, ...o }) => o) }),
      });
      Masks.data[camera] = got.cameras[camera];
      Masks.labels = got.labels;
      for (const held of [Masks.dirty, Masks.decoded]) { // a failure at the next camera keeps only that one's
        for (const key of [...held.keys()]) if (key.startsWith(`${camera}|`)) held.delete(key);
      }
    }
    if (Masks.object && !currentObject()) Masks.object = null;
    renderMasksCard();
    masksDraw();
    $("masks-state").textContent = "saved";
  } catch (e) {
    $("masks-state").textContent = `not saved: ${e.message}`;
  }
}

function bindMasksCard() {
  $("masks-show").addEventListener("change", masksDraw);
  $("masks-camera").addEventListener("change", (e) => { Masks.camera = e.target.value; Masks.object = null; renderMasksCard(); masksDraw(); });
  $("masks-edit").addEventListener("click", () => { Masks.editing = !Masks.editing; if (Masks.editing) setPlaying(false); renderMasksCard(); });
  $("masks-brush").addEventListener("input", (e) => { Masks.brush = Number(e.target.value); });
  $("masks-erase").addEventListener("change", (e) => { Masks.erase = e.target.checked; });
  $("masks-add").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { addMaskObject(e.target.value); e.target.value = ""; }
  });
  $("masks-save").addEventListener("click", saveMasks);
  window.addEventListener("resize", placeOverlays);
}

document.addEventListener("DOMContentLoaded", bindMasksCard);
