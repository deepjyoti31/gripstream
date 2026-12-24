// gripstream review dashboard. Plain JS, no dependencies, talks only to the local server.
"use strict";

// Categorical slots for dimensions (validated dark-mode order). Dims past 8 reuse the
// order with a dashed, then dotted, stroke so identity never rests on colour alone.
const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const DASHES = [[], [5, 3], [1.5, 2.5]];
const SEVERITY_COLOR = { fail: "#dc3c3d", warn: "#fbb315", info: "#338ced" };
const MARK_COLOR = "#9887ef";
const STEP_COLORS = ["#338ced", "#00a888"]; // alternate so neighbouring steps stay distinct

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const S = {
  datasets: [],
  ds: null,
  episodes: [],
  filtered: [],
  pos: null,
  ep: null, // detail of the open episode
  t: 0,
  t0: 0,
  t1: 0,
  playing: false,
  speed: 1,
  lastTick: 0,
  waiting: new Set(),
  videos: [], // {name, video, ts, fps}
  audios: [], // {name, audio, t0, t1} for audio streams, played in step with the clock
  plots: [], // {name, base, over, ts, data, dims, hidden}
  hidden: {}, // stream name -> Set of hidden dims (kept across episodes)
  normalize: false,
  ann: null,
  saveTimer: null,
  saving: Promise.resolve(),
  loadToken: 0,
  visual: false, // the search box runs a visual (embedding) search instead of filtering text
  hits: null, // {label, list: [{position, t, camera, score, probability}], byPos: Map}
  searchSeq: 0,
  edits: null, // {start, end, cuts, splits, pieces, dropped} of the open episode
  cutFrom: null, // first frame time of a cut in progress
  stepTimer: null,
  saveStepsNow: null, // what stepTimer will do
};

// -- helpers -------------------------------------------------------------------------------

function decode(b) {
  const bin = atob(b.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const arr = b.dtype === "float64" ? new Float64Array(bytes.buffer) : new Float32Array(bytes.buffer);
  return { arr, shape: b.shape };
}

// Index of the last sample with ts[i] <= t (0 if t is before the first sample).
function sampleAt(ts, t) {
  let lo = 0, hi = ts.length - 1;
  if (hi < 0 || t <= ts[0]) return 0;
  if (t >= ts[hi]) return hi;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ts[mid] <= t + 1e-9) lo = mid; else hi = mid - 1;
  }
  return lo;
}

function fmtTime(s) {
  if (!isFinite(s)) return "-";
  const m = Math.floor(s / 60);
  const sec = s - m * 60;
  return `${m}:${sec.toFixed(2).padStart(5, "0")}`;
}

function fmtNum(v) {
  if (!isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return v.toFixed(a < 1 ? 4 : a < 100 ? 3 : 1);
}

function humanBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const k = Math.min(Math.floor(Math.log(n) / Math.log(1024)), u.length - 1);
  return `${(n / 1024 ** k).toFixed(1)} ${u[k]}`;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (r.status === 401 && path !== "/api/login") Team.expired(); // team mode: session ended
  if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
  return body;
}

function epURL(pos) {
  return `/api/datasets/${encodeURIComponent(S.ds.id)}/episodes/${pos}`;
}

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  return { ds: h.get("ds"), ep: h.get("ep"), t: h.get("t") };
}

function writeHash() {
  if (!S.ds) return;
  const h = new URLSearchParams({ ds: S.ds.id });
  if (S.pos !== null) h.set("ep", String(S.pos));
  history.replaceState(null, "", `#${h}`);
}

// -- datasets and episode list ---------------------------------------------------------------

async function init() {
  bindUI();
  await Team.start(); // team mode: waits for a login
  try {
    const res = await api("/api/datasets");
    S.datasets = res.datasets;
    $("catalog-link").hidden = !res.catalog;
  } catch (e) {
    $("empty").textContent = `Could not load datasets: ${e.message}`;
    return;
  }
  const sel = $("dataset");
  for (const d of S.datasets) {
    const o = el("option", null, `${d.name} (${d.num_episodes} episodes)`);
    o.value = d.id;
    sel.append(o);
  }
  const h = readHash();
  const first = S.datasets.find((d) => d.id === h.ds) || S.datasets[0];
  sel.value = first.id;
  await openDataset(first.id, h.ep !== null ? Number(h.ep) : null, h.t !== null ? Number(h.t) : null);
}

async function openDataset(id, pos, t) {
  if (!(await leaveEpisode())) { $("dataset").value = S.ds.id; return; }
  S.ds = S.datasets.find((d) => d.id === id);
  const d = S.ds;
  const cams = Object.values(d.streams).filter((s) => s.kind === "camera").length;
  const parts = [
    `${d.num_frames ?? "?"} frames`,
    `${cams} camera${cams === 1 ? "" : "s"}`,
    humanBytes(d.total_bytes),
  ];
  if (d.pack) parts.push(`${d.pack.copy_video ? "copied video" : d.pack.codec}, ${d.pack.profile}`);
  if (d.source_format) parts.push(`from ${d.source_format}`);
  $("ds-meta").textContent = parts.join(" · ");
  $("ds-meta").title = d.path;
  $("f-quality").hidden = !d.has_quality;
  $("f-success").hidden = !d.has_labels;
  if (!d.has_labels) $("f-success").value = "";
  $("search-mode").hidden = !d.has_embeddings;
  if (!d.has_embeddings && S.visual) setVisual(false);
  $("f-dup").hidden = !d.has_duplicates;
  if (!d.has_duplicates) $("f-dup").value = "";
  $("sort-row").hidden = !d.has_scores && !d.has_influence;
  for (const o of $("sort").options) {
    if (o.value.startsWith("score")) o.hidden = !d.has_scores;
    if (o.value.startsWith("influence")) o.hidden = !d.has_influence;
  }
  if ($("sort").selectedOptions[0] && $("sort").selectedOptions[0].hidden) $("sort").value = "";
  fillEvalFilter(d.eval_runs || []);
  S.hits = null;
  showHitsBar();
  S.episodes = await api(`/api/datasets/${encodeURIComponent(id)}/episodes`);
  await Team.datasetOpened();
  refreshTagFilter();
  applyFilters();
  const target = pos !== null && pos >= 0 && pos < S.episodes.length ? pos : (S.filtered[0] ?? 0);
  if (S.episodes.length) await openEpisode(target, t);
  else $("empty").textContent = "This dataset has no episodes.";
}

function allTags() {
  const s = new Set();
  for (const e of S.episodes) for (const t of e.annotation.tags) s.add(t);
  return [...s].sort();
}

function refreshTagFilter() {
  const sel = $("f-tag");
  const cur = sel.value;
  sel.replaceChildren(el("option", null, "Any tag"));
  sel.firstChild.value = "";
  const dl = $("tag-list");
  dl.replaceChildren();
  for (const t of allTags()) {
    const o = el("option", null, t);
    o.value = t;
    sel.append(o);
    const o2 = el("option");
    o2.value = t;
    dl.append(o2);
  }
  sel.value = allTags().includes(cur) ? cur : "";
}

function matches(e) {
  if (!Team.matches(e)) return false;
  const a = e.annotation;
  const rating = $("f-rating").value;
  if (rating === "none" ? a.rating : rating && a.rating !== rating) return false;
  const q = $("f-quality").value;
  if (q && (!e.quality || e.quality.status !== q)) return false;
  const tag = $("f-tag").value;
  if (tag && !a.tags.includes(tag)) return false;
  const sv = $("f-success").value;
  if (sv === "unlabelled" ? e.labels : sv && (!e.labels || e.labels.success !== (sv === "yes"))) return false;
  const ev = $("f-eval").value;
  if (ev === "rollout" && !e.eval) return false;
  if (ev === "success" && !(e.eval && e.eval.success === true)) return false;
  if (ev === "failure" && !(e.eval && e.eval.success === false)) return false;
  if (ev.startsWith("run:") && !(e.eval && e.eval.run === ev.slice(4))) return false;
  const dv = $("f-dup").value;
  const copy = !!(e.duplicates && e.duplicates.duplicate_of != null);
  if (dv === "dup" && !e.duplicates) return false;
  if (dv === "redundant" && !copy) return false;
  if (dv === "unique" && copy) return false;
  const text = S.visual ? "" : $("search").value.trim().toLowerCase();
  if (text) {
    const hay = [e.task || "", a.notes, ...a.tags, `#${e.index}`, `ep ${e.pos}`, String(e.index),
      ...(e.quality ? e.quality.checks : []), ...a.marks.map((m) => m.label),
      ...(e.labels ? [e.labels.caption || "", ...(e.labels.steps || [])] : [])].join(" \u0001 ").toLowerCase();
    if (!text.split(/\s+/).every((w) => hay.includes(w))) return false;
  }
  return true;
}

function applyFilters() {
  if (S.hits) {
    const seen = new Set();
    S.filtered = [];
    for (const h of S.hits.list) {
      const e = S.episodes[h.position];
      if (!e || seen.has(h.position) || !matches(e)) continue;
      seen.add(h.position);
      S.filtered.push(h.position);
    }
  } else {
    S.filtered = sortEpisodes(S.episodes.filter(matches)).map((e) => e.pos);
  }
  renderList();
}

// Order by the learned score (scores.json); episodes without one keep dataset order, last.
function sortEpisodes(list) {
  const how = $("sort").value;
  if (!how) return list;
  const p = (e) => (e.score ? e.score.p_good : null);
  const key = {
    "score-asc": (e) => p(e),
    "score-desc": (e) => (p(e) === null ? null : -p(e)),
    // Unrated first: those are the ones worth rating next.
    "score-uncertain": (e) => (p(e) === null ? null : Math.abs(p(e) - 0.5) + (e.annotation.rating ? 1 : 0)),
    "influence-asc": (e) => (e.influence ? e.influence.score : null),
    "influence-desc": (e) => (e.influence ? -e.influence.score : null),
  }[how];
  return [...list].sort((a, b) => {
    const ka = key(a), kb = key(b);
    if (ka === null || kb === null) return (ka === null) - (kb === null) || a.pos - b.pos;
    return ka - kb || a.pos - b.pos;
  });
}

function renderList() {
  const ol = $("episodes");
  ol.replaceChildren();
  const frag = document.createDocumentFragment();
  for (const pos of S.filtered) frag.append(listItem(S.episodes[pos]));
  ol.append(frag);
  $("counts").textContent = countsText();
  markActive();
}

function countsText() {
  let good = 0, bad = 0, none = 0;
  for (const e of S.episodes) {
    if (e.annotation.rating === "good") good++;
    else if (e.annotation.rating === "bad") bad++;
    else none++;
  }
  const shown = S.hits ? `${S.filtered.length} matching episodes` :
    S.filtered.length === S.episodes.length ? `${S.episodes.length} episodes` :
    `${S.filtered.length} of ${S.episodes.length} episodes`;
  const who = Team.on ? " by you" : "";
  return `${shown} · ${good} good · ${bad} bad · ${none} not reviewed${who}`;
}

function thumbURL(pos, camera, t, w = 128) {
  return `${epURL(pos)}/frame/${encodeURIComponent(camera)}.jpg?t=${t.toFixed(3)}&w=${w}`;
}

function shortCam(name) {
  return name.replace(/^observation\.images?\./, "");
}

function listItem(e) {
  const li = el("li");
  li.dataset.pos = e.pos;
  const a = e.annotation;
  const dot = el("span", `dot ${a.rating || ""}`);
  dot.title = a.rating ? `Rated ${a.rating}` : "Not reviewed";
  const mid = el("div");
  mid.style.minWidth = "0";
  const dur = e.duration_s != null ? `${e.duration_s.toFixed(1)} s` : "";
  mid.append(el("div", "title", `Episode ${e.index}`));
  const sub = [dur, `${e.length} frames`, e.task || ""].filter(Boolean).join(" · ");
  const tags = a.tags.length ? ` · ${a.tags.join(", ")}` : "";
  const guess = e.labels && e.labels.success === false ? " · model: failure" : "";
  mid.append(el("div", "sub", sub + tags + guess));
  mid.title = `${e.task || ""}${e.labels && e.labels.caption ? `\n\nModel: ${e.labels.caption}` : ""}${a.notes ? `\n\n${a.notes}` : ""}`;
  const hit = S.hits && S.hits.byPos.get(e.pos);
  if (hit) {
    li.classList.add("thumb");
    const img = el("img", "th");
    img.loading = "lazy";
    img.alt = "";
    img.src = thumbURL(e.pos, hit.camera, hit.t);
    img.addEventListener("error", () => { img.style.visibility = "hidden"; });
    const p = hit.probability != null ? ` · ${(hit.probability * 100).toFixed(0)}%` : "";
    mid.lastChild.textContent = `at ${fmtTime(hit.t)} · ${shortCam(hit.camera)} · ${hit.score.toFixed(3)}${p}`;
    li.append(dot, img, mid);
  } else {
    li.append(dot, mid);
  }
  const badges = el("span", "badges");
  if (e.duplicates && e.duplicates.duplicate_of != null) {
    const ref = S.episodes[e.duplicates.duplicate_of];
    const b = el("span", "badge dup", "copy");
    b.title = `Near-duplicate of episode ${ref ? ref.index : e.duplicates.duplicate_of} (gripstream dedupe)`;
    badges.append(b);
  }
  if (e.quality && e.quality.status && e.quality.status !== "pass") {
    const b = el("span", `badge ${e.quality.status}`, e.quality.status === "fail" ? "✗ fail" : "! warn");
    b.title = e.quality.checks.join(", ");
    badges.append(b);
  }
  if (e.edited) {
    const b = el("span", "badge edited", "edited");
    b.title = "Trimmed, cut or split in this dashboard (edits.json)";
    badges.append(b);
  }
  if (e.influence && e.influence.score <= -2) {
    const b = el("span", "badge harmful", `inf ${e.influence.score.toFixed(1)}`);
    b.title = `Influence ${e.influence.score.toFixed(2)}: training on this episode raises the held-out loss (gripstream influence)`;
    badges.append(b);
  }
  if (e.eval && e.eval.success != null) {
    const b = el("span", `badge ${e.eval.success ? "success" : "failure"}`, e.eval.success ? "✓ rollout" : "✗ rollout");
    b.title = `Policy rollout of run ${e.eval.run_name || e.eval.run}: ${e.eval.success ? "success" : "failure"} (gripstream eval)`;
    badges.append(b);
  }
  if (e.score) {
    const v = e.score.p_good;
    const b = el("span", `badge score ${v < 0.3 ? "low" : v >= 0.7 ? "high" : ""}`, `${Math.round(v * 100)}`);
    b.title = `Learned score: P(good) = ${v.toFixed(2)}`;
    badges.append(b);
  }
  Team.badges(e, badges);
  li.append(badges);
  li.addEventListener("click", () => openEpisode(e.pos, hit ? hit.t : undefined));
  return li;
}

function markActive() {
  for (const li of $("episodes").children) {
    const on = Number(li.dataset.pos) === S.pos;
    li.classList.toggle("active", on);
    if (on) li.scrollIntoView({ block: "nearest" });
  }
}

function updateListItem(pos) {
  const li = $("episodes").querySelector(`li[data-pos="${pos}"]`);
  if (li) {
    const fresh = listItem(S.episodes[pos]);
    if (li.classList.contains("active")) fresh.classList.add("active");
    li.replaceWith(fresh);
  }
  $("counts").textContent = countsText();
}

function stepEpisode(delta) {
  const list = S.filtered.length ? S.filtered : S.episodes.map((e) => e.pos);
  let i = list.indexOf(S.pos);
  if (i < 0) i = delta > 0 ? -1 : list.length;
  const next = list[Math.max(0, Math.min(list.length - 1, i + delta))];
  if (next !== undefined && next !== S.pos) openEpisode(next);
}

// -- episode view ------------------------------------------------------------------------------

async function openEpisode(pos, t) {
  if (!(await leaveEpisode())) return;
  const token = ++S.loadToken;
  setPlaying(false);
  S.pos = pos;
  S.ann = null; // no edits until this episode's annotation is loaded (they would go to it)
  markActive();
  writeHash();
  let ep;
  try {
    ep = await api(epURL(pos));
  } catch (e) {
    $("empty").hidden = false;
    $("empty").textContent = `Could not load episode: ${e.message}`;
    $("episode-view").hidden = true;
    return;
  }
  if (token !== S.loadToken) return; // a newer click won
  S.ep = ep;
  S.ann = structuredClone(ep.annotation);
  $("empty").hidden = true;
  $("episode-view").hidden = false;
  $("panel").hidden = false;
  $("ep-title").textContent = `Episode ${ep.index}`;
  const bits = [`position ${ep.pos}`, `${ep.length} frames`];
  if (ep.duration_s != null) bits.push(`${ep.duration_s.toFixed(2)} s`);
  if (ep.task) bits.push(ep.task);
  $("ep-sub").textContent = bits.join(" · ");

  let t0 = Infinity, t1 = -Infinity;
  const streams = {};
  for (const [name, s] of Object.entries(ep.lowdim)) {
    const ts = decode(s.timestamps).arr;
    const d = decode(s.data);
    streams[name] = { ts, data: d.arr, dims: d.shape[1] ?? 1, kind: s.kind };
    if (ts.length) { t0 = Math.min(t0, ts[0]); t1 = Math.max(t1, ts[ts.length - 1]); }
  }
  for (const [name, a] of Object.entries(ep.audio || {})) {
    // The waveform is a two-line plot (min and max per bin) on the episode clock.
    if (!a.length || !a.envelope) continue;
    const env = decode(a.envelope).arr;
    const bins = a.bins;
    const ts = new Float64Array(bins);
    const span = a.length / (a.sample_rate || 1);
    for (let i = 0; i < bins; i++) ts[i] = a.t0 + ((i + 0.5) / bins) * span;
    streams[name] = { ts, data: env, dims: 2, kind: "audio", audio: a };
    t0 = Math.min(t0, a.t0); t1 = Math.max(t1, a.t1);
  }
  const cams = {};
  for (const [name, c] of Object.entries(ep.cameras)) {
    const ts = decode(c.timestamps).arr;
    cams[name] = { ...c, ts };
    if (ts.length) { t0 = Math.min(t0, ts[0]); t1 = Math.max(t1, ts[ts.length - 1]); }
  }
  if (!isFinite(t0)) { t0 = 0; t1 = 0; }
  S.t0 = t0;
  S.t1 = t1;
  buildCameras(cams);
  buildAudio(ep.audio || {});
  buildPlots(streams);
  renderAnnotation();
  renderQuality();
  renderLabels();
  S.edits = structuredClone(ep.edits);
  S.cutFrom = null;
  renderEdits();
  renderSteps();
  renderDuplicates();
  renderScore();
  renderEval();
  renderInfluence();
  Team.renderEpisode();
  renderSimilar(token);
  seek(t != null && isFinite(t) ? t : t0);
  if (typeof masksLoad === "function") masksLoad();
}

function buildAudio(streams) {
  for (const a of S.audios) { a.audio.removeAttribute("src"); a.audio.load(); }
  S.audios = [];
  for (const [name, a] of Object.entries(streams)) {
    if (!a.length) continue;
    const audio = document.createElement("audio");
    audio.preload = "auto";
    audio.muted = true; // the plot's "sound" toggle unmutes
    audio.src = `${epURL(S.pos)}/audio/${encodeURIComponent(name)}.wav`;
    S.audios.push({ name, audio, t0: a.t0, t1: a.t0 + a.length / (a.sample_rate || 1) });
  }
}

function syncAudio(exact) {
  for (const a of S.audios) {
    const el = a.audio;
    const inside = S.t >= a.t0 && S.t < a.t1;
    if (el.readyState < 1) continue;
    const target = Math.max(0, S.t - a.t0);
    if (!S.playing || !inside) {
      if (!el.paused) el.pause();
      if (exact && Math.abs(el.currentTime - target) > 1e-3) el.currentTime = target;
      continue;
    }
    if (Math.abs(el.currentTime - target) > 0.08 * Math.max(1, S.speed)) el.currentTime = target;
    if (el.playbackRate !== S.speed) el.playbackRate = S.speed;
    if (el.paused) el.play().catch(() => {});
  }
}

function buildCameras(cams) {
  const box = $("cameras");
  for (const v of S.videos) { v.video.removeAttribute("src"); v.video.load(); }
  box.replaceChildren();
  S.videos = [];
  S.waiting.clear();
  const names = Object.keys(cams);
  const n = names.length;
  const cols = n <= 1 ? 1 : n === 2 || n === 4 ? 2 : 3;
  box.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  box.classList.toggle("many", n > 3);
  for (const name of names) {
    const c = cams[name];
    const wrap = el("div", "cam");
    if (c.width >= 320) wrap.classList.add("smooth");
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.src = `${epURL(S.pos)}/video/${encodeURIComponent(name)}.mp4`;
    video.style.aspectRatio = `${c.width} / ${c.height}`;
    const short = name.replace(/^observation\.(images?|depth|tactile)\./, "");
    const what = c.kind === "depth" && c.range
      ? `depth ${c.range[0].toFixed(2)} to ${c.range[1].toFixed(2)} m · `
      : c.kind === "tactile" ? "tactile · " : "";
    if (c.kind === "depth") wrap.classList.add("depth");
    const label = el("span", "label", `${short} · ${what}${c.width}x${c.height} · ${c.fps.toFixed(1)} fps`);
    label.title = name;
    wrap.append(video, label);
    box.append(wrap);
    const v = { name, video, ts: c.ts, fps: c.fps };
    video.addEventListener("waiting", () => S.waiting.add(v));
    video.addEventListener("playing", () => S.waiting.delete(v));
    video.addEventListener("canplay", () => { S.waiting.delete(v); if (!S.playing) syncVideos(true); });
    video.addEventListener("loadedmetadata", () => { if (typeof placeOverlays === "function") placeOverlays(); });
    video.addEventListener("error", () => {
      S.waiting.delete(v);
      wrap.append(el("div", "err", `Cannot play ${short} in this browser (${c.codec}).`));
    });
    S.videos.push(v);
  }
}

// Video time of episode time t for one camera (frame i is shown from i/fps to (i+1)/fps).
function videoTime(v, t, exact) {
  const ts = v.ts;
  if (!ts.length) return 0;
  const i = sampleAt(ts, t);
  if (exact || i >= ts.length - 1) return (i + 0.5) / v.fps;
  const span = ts[i + 1] - ts[i];
  const frac = span > 0 ? Math.min(Math.max((t - ts[i]) / span, 0), 0.999) : 0;
  return (i + frac) / v.fps;
}

function syncVideos(exact) {
  syncAudio(exact);
  for (const v of S.videos) {
    const vid = v.video;
    if (vid.readyState < 1) continue;
    const target = videoTime(v, S.t, exact);
    if (exact) {
      if (Math.abs(vid.currentTime - target) > 1e-3) vid.currentTime = target;
    } else {
      const tol = Math.max(0.12, 2 / v.fps) * Math.max(1, S.speed);
      if (Math.abs(vid.currentTime - target) > tol) vid.currentTime = target;
      if (vid.playbackRate !== S.speed) vid.playbackRate = S.speed;
      if (vid.paused) vid.play().catch(() => {});
    }
  }
}

function seek(t) {
  S.t = Math.min(Math.max(t, S.t0), S.t1);
  if (!S.playing) syncVideos(true);
  else syncVideos(false);
  drawCursor();
}

function setPlaying(on) {
  if (on && S.t >= S.t1 - 1e-6) S.t = S.t0;
  S.playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  if (on) {
    S.lastTick = performance.now();
    syncVideos(false);
    requestAnimationFrame(tick);
  } else {
    for (const v of S.videos) v.video.pause();
    syncVideos(true);
  }
}

function tick(now) {
  if (!S.playing) return;
  const dt = (now - S.lastTick) / 1000;
  S.lastTick = now;
  if (S.waiting.size === 0) S.t += dt * S.speed; // hold the clock while a camera buffers
  if (S.t >= S.t1) {
    if ($("loop").checked) { S.t = S.t0; syncVideos(true); }
    else { S.t = S.t1; setPlaying(false); drawCursor(); return; }
  }
  syncVideos(false);
  drawCursor();
  requestAnimationFrame(tick);
}

function frameStep(delta) {
  setPlaying(false);
  // Step by the densest camera if there is one, else by the densest low-dim stream.
  const src = S.videos[0] ? S.videos[0].ts : (S.plots[0] ? S.plots[0].ts : null);
  if (!src || !src.length) return;
  let i = sampleAt(src, S.t);
  if (delta < 0 && src[i] < S.t - 1e-6) i += 1; // between samples: step back to the one at or before
  const j = Math.max(0, Math.min(src.length - 1, i + delta));
  seek(src[j]);
}

// -- plots -----------------------------------------------------------------------------------

function buildPlots(streams) {
  const box = $("plots");
  box.replaceChildren();
  S.plots = [];
  const order = Object.keys(streams).sort((a, b) => rank(streams[a].kind) - rank(streams[b].kind) || a.localeCompare(b));
  for (const name of order) {
    const s = streams[name];
    const hidden = S.hidden[name] || (S.hidden[name] = new Set());
    const card = el("div", "plot");
    const head = el("div", "plot-head");
    const what = s.kind === "audio"
      ? `audio · ${s.audio.channels} ch · ${s.audio.sample_rate} Hz · ${s.audio.length} samples`
      : `${s.kind} · ${s.dims} dim${s.dims === 1 ? "" : "s"} · ${s.ts.length} samples`;
    head.append(el("span", "name", name), el("span", "muted small", what));
    if (s.kind === "audio") {
      const a = S.audios.find((x) => x.name === name);
      const lab = el("label", "small sound");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = !!S.sound;
      if (a) a.audio.muted = !box.checked;
      box.addEventListener("change", () => {
        S.sound = box.checked;
        if (a) a.audio.muted = !box.checked;
      });
      lab.append(box, document.createTextNode(" sound"));
      lab.title = "Play this audio stream with the episode";
      head.append(lab);
    }
    const legend = el("div", "legend");
    const p = { name, ts: s.ts, data: s.data, dims: s.dims, hidden, card };
    for (let d = 0; d < s.dims; d++) {
      const b = el("button");
      if (hidden.has(d)) b.classList.add("off");
      const sw = el("span", `sw${d >= 8 ? " dashed" : ""}`);
      sw.style.borderTopColor = SERIES[d % 8];
      b.append(sw, document.createTextNode(String(d)));
      b.title = `Show or hide dimension ${d}`;
      b.addEventListener("click", () => {
        if (hidden.has(d)) hidden.delete(d); else hidden.add(d);
        b.classList.toggle("off", hidden.has(d));
        drawPlot(p);
        drawCursor();
      });
      legend.append(b);
    }
    if (s.dims > 1 && s.kind !== "audio") head.append(legend);
    const holder = el("div");
    holder.style.position = "relative";
    const base = document.createElement("canvas");
    const over = document.createElement("canvas");
    over.style.position = "absolute";
    over.style.inset = "0";
    holder.append(base, over);
    card.append(head, holder);
    box.append(card);
    p.base = base;
    p.over = over;
    p.ranges = dimRanges(s.data, s.dims);
    bindPlotPointer(p);
    S.plots.push(p);
  }
  requestAnimationFrame(() => { for (const p of S.plots) drawPlot(p); drawCursor(); });
}

function rank(kind) {
  return { action: 0, state: 1, wrench: 2, other: 3, audio: 5 }[kind] ?? 4;
}

function dimRanges(data, dims) {
  const out = [];
  const n = data.length / dims;
  for (let d = 0; d < dims; d++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = data[i * dims + d];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    out.push([lo, hi]);
  }
  return out;
}

const PAD = { l: 52, r: 8, t: 6, b: 18 };

function sizeCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function plotScale(p) {
  let lo = Infinity, hi = -Infinity;
  for (let d = 0; d < p.dims; d++) {
    if (p.hidden.has(d)) continue;
    const [a, b] = S.normalize ? [0, 1] : p.ranges[d];
    if (isFinite(a)) lo = Math.min(lo, a);
    if (isFinite(b)) hi = Math.max(hi, b);
  }
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-12) { lo -= 0.5; hi += 0.5; }
  const m = (hi - lo) * 0.06;
  return [lo - m, hi + m];
}

function value(p, i, d) {
  const v = p.data[i * p.dims + d];
  if (!S.normalize) return v;
  const [a, b] = p.ranges[d];
  return b - a > 1e-12 ? (v - a) / (b - a) : 0.5;
}

function drawPlot(p) {
  const { ctx, w, h } = sizeCanvas(p.base);
  ctx.clearRect(0, 0, w, h);
  const [lo, hi] = plotScale(p);
  p.lo = lo; p.hi = hi;
  const X = (t) => PAD.l + ((t - S.t0) / Math.max(S.t1 - S.t0, 1e-9)) * (w - PAD.l - PAD.r);
  const Y = (v) => PAD.t + (1 - (v - lo) / (hi - lo)) * (h - PAD.t - PAD.b);
  p.X = X;

  // Quality ranges for this stream (or for the whole episode) as faint bands behind the data.
  for (const f of qualityFlags()) {
    if (f.t_start == null || (f.stream && f.stream !== p.name)) continue;
    const x0 = X(f.t_start), x1 = X(f.t_end ?? f.t_start);
    ctx.fillStyle = (SEVERITY_COLOR[f.severity] || SEVERITY_COLOR.info) + "26";
    ctx.fillRect(x0, PAD.t, Math.max(2, x1 - x0), h - PAD.t - PAD.b);
  }

  // Recessive grid and y labels.
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#9c9c9c";
  ctx.strokeStyle = "#2a2a2a";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const ystep = niceStep((hi - lo) / 4);
  for (let v = Math.ceil(lo / ystep) * ystep; v <= hi + 1e-12; v += ystep) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(w - PAD.r, y); ctx.stroke();
    ctx.fillText(S.normalize ? `${Math.round(v * 100)}%` : fmtTick(v, ystep), PAD.l - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const span = S.t1 - S.t0;
  const step = niceStep(span / 8);
  for (let t = Math.ceil(S.t0 / step) * step; t <= S.t1 + 1e-9; t += step) {
    ctx.fillText(`${+t.toFixed(3)}s`, X(t), h - PAD.b + 4);
  }

  // Lines: min/max per pixel column when there are more samples than pixels.
  const n = p.ts.length;
  const cols = Math.max(1, Math.floor(w - PAD.l - PAD.r));
  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD.l, PAD.t - 1, w - PAD.l - PAD.r, h - PAD.t - PAD.b + 2);
  ctx.clip();
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  for (let d = 0; d < p.dims; d++) {
    if (p.hidden.has(d)) continue;
    ctx.strokeStyle = SERIES[d % 8];
    ctx.setLineDash(DASHES[Math.min(Math.floor(d / 8), 2)]);
    ctx.beginPath();
    if (n <= cols * 2) {
      let pen = false;
      for (let i = 0; i < n; i++) {
        const v = value(p, i, d);
        if (!isFinite(v)) { pen = false; continue; }
        if (pen) ctx.lineTo(X(p.ts[i]), Y(v)); else ctx.moveTo(X(p.ts[i]), Y(v));
        pen = true;
      }
    } else {
      let i = 0;
      for (let c = 0; c < cols && i < n; c++) {
        const tEnd = S.t0 + ((c + 1) / cols) * span;
        let mn = Infinity, mx = -Infinity;
        for (; i < n && p.ts[i] <= tEnd; i++) {
          const v = value(p, i, d);
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        if (!isFinite(mn)) continue;
        const x = PAD.l + c + 0.5;
        if (c === 0) ctx.moveTo(x, Y(mn)); else ctx.lineTo(x, Y(mn));
        ctx.lineTo(x, Y(mx));
      }
    }
    ctx.stroke();
  }
  ctx.restore();
  ctx.setLineDash([]);

  // Marks.
  for (const m of (S.ann ? S.ann.marks : [])) {
    const x = Math.round(X(m.t)) + 0.5;
    ctx.strokeStyle = MARK_COLOR;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, h - PAD.b); ctx.stroke();
  }
  ctx.setLineDash([]);
}

function fmtTick(v, step) {
  if (Math.abs(v) < step * 1e-6) return "0";
  const digits = Math.max(0, -Math.floor(Math.log10(step)));
  return Math.abs(v) >= 1e5 ? v.toExponential(1) : v.toFixed(Math.min(digits, 6));
}

function niceStep(raw) {
  if (!(raw > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function drawCursor() {
  for (const p of S.plots) {
    if (!p.X) continue;
    const { ctx, w, h } = sizeCanvas(p.over);
    ctx.clearRect(0, 0, w, h);
    for (const [ra, rb] of removedRanges()) { // time an edit removes, dimmed
      const x0 = Math.max(PAD.l, p.X(Math.max(ra, S.t0))), x1 = Math.min(w - PAD.r, p.X(Math.min(rb, S.t1)));
      if (x1 > x0) { ctx.fillStyle = "rgba(10, 10, 10, 0.6)"; ctx.fillRect(x0, PAD.t, x1 - x0, h - PAD.t - PAD.b); }
    }
    const x = Math.round(p.X(S.t)) + 0.5;
    ctx.strokeStyle = "#efefef";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, h - PAD.b); ctx.stroke();
    if (p.hoverX != null) {
      ctx.strokeStyle = "#666";
      ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(p.hoverX + 0.5, PAD.t); ctx.lineTo(p.hoverX + 0.5, h - PAD.b); ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  drawTimeline();
  highlightStep();
  if (typeof masksDraw === "function") masksDraw();
  const frame = S.videos[0] ? sampleAt(S.videos[0].ts, S.t) : null;
  $("clock").textContent = `${fmtTime(S.t - S.t0)} / ${fmtTime(S.t1 - S.t0)}` + (frame !== null ? `  ·  frame ${frame}` : "");
}

function timeAtX(p, clientX) {
  const r = p.over.getBoundingClientRect();
  const frac = (clientX - r.left - PAD.l) / Math.max(r.width - PAD.l - PAD.r, 1);
  return S.t0 + Math.min(Math.max(frac, 0), 1) * (S.t1 - S.t0);
}

function bindPlotPointer(p) {
  const c = p.over;
  let dragging = false;
  c.addEventListener("pointerdown", (ev) => { dragging = true; c.setPointerCapture(ev.pointerId); setPlaying(false); seek(timeAtX(p, ev.clientX)); });
  c.addEventListener("pointerup", () => { dragging = false; });
  c.addEventListener("pointermove", (ev) => {
    const t = timeAtX(p, ev.clientX);
    if (dragging) seek(t);
    const r = c.getBoundingClientRect();
    p.hoverX = Math.min(Math.max(ev.clientX - r.left, PAD.l), r.width - PAD.r);
    showPlotTooltip(p, t, ev.clientX, ev.clientY);
    drawCursor();
  });
  c.addEventListener("pointerleave", () => { p.hoverX = null; $("tooltip").hidden = true; drawCursor(); });
}

function showPlotTooltip(p, t, x, y) {
  const tip = $("tooltip");
  tip.replaceChildren();
  const i = sampleAt(p.ts, t);
  tip.append(el("div", "muted", `${p.name} · t ${(p.ts[i] - S.t0).toFixed(3)} s · sample ${i}`));
  let shown = 0;
  for (let d = 0; d < p.dims && shown < 16; d++) {
    if (p.hidden.has(d)) continue;
    const row = el("div", "row");
    const sw = el("span", `sw${d >= 8 ? " dashed" : ""}`);
    sw.style.borderTopColor = SERIES[d % 8];
    row.append(sw, el("span", null, `${d}: ${fmtNum(p.data[i * p.dims + d])}`));
    tip.append(row);
    shown++;
  }
  const visible = p.dims - p.hidden.size;
  if (visible > shown) tip.append(el("div", "muted", `+${visible - shown} more`));
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(x + 14, window.innerWidth - r.width - 8)}px`;
  tip.style.top = `${Math.min(y + 14, window.innerHeight - r.height - 8)}px`;
}

// -- timeline --------------------------------------------------------------------------------

function labelSteps() {
  return (S.ep && S.ep.labels && Array.isArray(S.ep.labels.segments)) ? S.ep.labels.segments : [];
}

function qualityFlags() {
  return (S.ep && S.ep.quality && Array.isArray(S.ep.quality.flags)) ? S.ep.quality.flags : [];
}

function drawTimeline() {
  const c = $("timeline");
  const { ctx, w, h } = sizeCanvas(c);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#222";
  ctx.fillRect(0, 0, w, h);
  const span = Math.max(S.t1 - S.t0, 1e-9);
  const X = (t) => ((t - S.t0) / span) * w;
  // Quality ranges along the bottom third.
  for (const f of qualityFlags()) {
    if (f.t_start == null) continue;
    const x0 = X(f.t_start), x1 = X(f.t_end ?? f.t_start);
    ctx.fillStyle = SEVERITY_COLOR[f.severity] || SEVERITY_COLOR.info;
    ctx.fillRect(x0, h - 8, Math.max(3, x1 - x0), 6);
  }
  // Model steps as an alternating band along the top.
  labelSteps().forEach((s, k) => {
    const x0 = X(s.t_start), x1 = X(s.t_end);
    ctx.fillStyle = STEP_COLORS[k % 2] + "b3";
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0 - 2), 4); // 2 px gap keeps neighbours apart
  });
  // Played portion.
  ctx.fillStyle = "#1b64be";
  ctx.fillRect(0, 4, X(S.t), h - 16);
  // Marks as triangles on top.
  for (const m of (S.ann ? S.ann.marks : [])) {
    const x = X(m.t);
    ctx.fillStyle = MARK_COLOR;
    ctx.beginPath(); ctx.moveTo(x - 5, 0); ctx.lineTo(x + 5, 0); ctx.lineTo(x, 8); ctx.closePath(); ctx.fill();
    ctx.fillRect(x - 0.75, 0, 1.5, h - 10);
  }
  // Edits: removed time dimmed and hatched, splits as amber lines.
  for (const [a, b] of removedRanges()) {
    const x0 = Math.max(0, X(a)), x1 = Math.min(w, X(b));
    if (x1 <= x0) continue;
    ctx.fillStyle = "rgba(10, 10, 10, 0.72)";
    ctx.fillRect(x0, 0, x1 - x0, h);
    ctx.strokeStyle = "rgba(220, 60, 61, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = x0 - h; x < x1; x += 7) { ctx.moveTo(Math.max(x, x0), Math.max(0, x0 - x) + 0); ctx.lineTo(Math.min(x + h, x1), h - Math.max(0, x + h - x1)); }
    ctx.stroke();
  }
  if (S.edits) {
    ctx.fillStyle = "#fbb315";
    for (const t of S.edits.splits) ctx.fillRect(Math.round(X(t)) - 1, 0, 3, h);
  }
  if (S.cutFrom != null) {
    const a = Math.min(S.cutFrom, S.t), b = Math.max(S.cutFrom, S.t);
    ctx.fillStyle = "rgba(220, 60, 61, 0.35)";
    ctx.fillRect(X(a), 0, Math.max(2, X(b) - X(a)), h);
  }
  // Playhead.
  ctx.fillStyle = "#efefef";
  ctx.fillRect(Math.round(X(S.t)) - 1, 0, 2, h);
}

function bindTimeline() {
  const c = $("timeline");
  let dragging = false;
  const at = (ev) => {
    const r = c.getBoundingClientRect();
    return S.t0 + Math.min(Math.max((ev.clientX - r.left) / r.width, 0), 1) * (S.t1 - S.t0);
  };
  c.addEventListener("pointerdown", (ev) => { dragging = true; c.setPointerCapture(ev.pointerId); setPlaying(false); seek(at(ev)); });
  c.addEventListener("pointermove", (ev) => {
    if (dragging) { seek(at(ev)); return; }
    const t = at(ev);
    const r = c.getBoundingClientRect();
    const near = [];
    const tol = (8 / r.width) * (S.t1 - S.t0);
    for (const m of S.ann ? S.ann.marks : []) if (Math.abs(m.t - t) <= tol) near.push(`Mark: ${m.label || "(no label)"}`);
    for (const s of labelSteps()) if (t >= s.t_start && t <= s.t_end) near.push(`Step: ${s.label}`);
    for (const [a, b] of removedRanges()) if (t >= a && t < b) near.push("Removed by an edit");
    for (const sp of S.edits ? S.edits.splits : []) if (Math.abs(sp - t) <= tol) near.push("Split: a new episode starts here");
    for (const f of qualityFlags()) {
      if (f.t_start == null) continue;
      if (t >= f.t_start - tol && t <= (f.t_end ?? f.t_start) + tol) near.push(`${f.severity}: ${f.check}${f.message ? `: ${f.message}` : ""}`);
    }
    const tip = $("tooltip");
    if (!near.length) { tip.hidden = true; return; }
    tip.replaceChildren(el("div", "muted", fmtTime(t - S.t0)), ...near.slice(0, 8).map((s) => el("div", null, s)));
    tip.hidden = false;
    tip.style.left = `${Math.min(ev.clientX + 14, window.innerWidth - 370)}px`;
    tip.style.top = `${ev.clientY + 14}px`;
  });
  c.addEventListener("pointerup", () => { dragging = false; });
  c.addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
}

// -- annotation panel ------------------------------------------------------------------------

function renderAnnotation() {
  const a = S.ann;
  const mayReview = canReview();
  for (const id of ["rate-good", "rate-bad", "rate-clear", "tag-input", "notes", "add-mark"]) $(id).disabled = !mayReview;
  if (!mayReview) $("save-state").textContent = "View only: rating needs the reviewer role on this dataset.";
  $("rate-good").classList.toggle("on", a.rating === "good");
  $("rate-bad").classList.toggle("on", a.rating === "bad");
  $("rate-good").setAttribute("aria-pressed", String(a.rating === "good"));
  $("rate-bad").setAttribute("aria-pressed", String(a.rating === "bad"));
  const tags = $("tags");
  tags.replaceChildren();
  for (const t of a.tags) {
    const chip = el("span", "tag", t);
    const x = el("button", null, "×");
    x.title = `Remove tag ${t}`;
    x.addEventListener("click", () => { a.tags = a.tags.filter((v) => v !== t); renderAnnotation(); save(); });
    chip.append(x);
    tags.append(chip);
  }
  if (document.activeElement !== $("notes")) $("notes").value = a.notes;
  renderMarks();
  $("save-state").textContent = a.updated ? `Saved ${new Date(a.updated).toLocaleString()}` : "Not reviewed yet";
  $("save-state").classList.remove("error");
}

function renderMarks() {
  const ul = $("marks");
  ul.replaceChildren();
  S.ann.marks.forEach((m, k) => {
    const li = el("li");
    const tb = el("button", "t", fmtTime(m.t - S.t0));
    tb.title = "Jump to this mark";
    tb.addEventListener("click", () => { setPlaying(false); seek(m.t); });
    const input = el("input");
    input.value = m.label;
    input.placeholder = "label";
    input.addEventListener("input", () => { m.label = input.value; save(600); });
    const x = el("button", "x", "×");
    x.title = "Delete mark";
    x.addEventListener("click", () => { if (S.ann) { S.ann.marks.splice(k, 1); afterMarksChange(); } });
    li.append(tb, input, x);
    ul.append(li);
  });
  if (!S.ann.marks.length) ul.append(el("li", "muted small", "No marks. Press m to mark the current moment."));
}

function afterMarksChange() {
  S.ann.marks.sort((a, b) => a.t - b.t);
  renderMarks();
  for (const p of S.plots) drawPlot(p);
  drawCursor();
  save();
}

function addMark() {
  if (!S.ann) return;
  S.ann.marks.push({ t: +S.t.toFixed(4), label: "" });
  afterMarksChange();
  const inputs = $("marks").querySelectorAll("input");
  const k = S.ann.marks.findIndex((m) => m.t === +S.t.toFixed(4));
  if (inputs[k]) inputs[k].focus();
}

function setRating(r) {
  if (!S.ann) return;
  S.ann.rating = S.ann.rating === r ? null : r;
  renderAnnotation();
  save();
}

function addTag(raw) {
  const t = raw.trim().replace(/\s+/g, " ");
  if (!t || !S.ann || S.ann.tags.includes(t)) return;
  S.ann.tags.push(t);
  renderAnnotation();
  save();
}

// Save now (delay 0) or after a pause in typing. Each save sends the whole annotation.
function save(delay = 0) {
  if (!S.ann) return; // an episode is loading
  if (!canReview()) return;
  clearTimeout(S.saveTimer);
  const pos = S.pos;
  const body = () => JSON.stringify({ rating: S.ann.rating, tags: S.ann.tags, notes: S.ann.notes, marks: S.ann.marks });
  $("save-state").textContent = "Saving...";
  $("save-state").classList.remove("error");
  const run = () => {
    S.saveTimer = null;
    if (!S.ann || S.pos !== pos) return; // flushSave already sent it when the episode changed
    const payload = body();
    const prev = S.saving;
    S.saving = prev.then(() => doSave(pos, payload)); // keep writes in order
  };
  if (delay) S.saveTimer = setTimeout(run, delay);
  else run();
}

async function doSave(pos, payload) {
  try {
    const saved = await api(`${epURL(pos)}/annotation`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: payload,
    });
    S.episodes[pos].annotation = saved;
    Team.afterSave(pos, saved);
    if (S.pos === pos && S.ann) {
      S.ann.updated = saved.updated;
      $("save-state").textContent = `Saved ${new Date(saved.updated).toLocaleTimeString()}`;
    }
    updateListItem(pos);
    const before = $("f-tag").options.length;
    refreshTagFilter();
    if ($("f-tag").options.length !== before) applyFilters();
  } catch (e) {
    if (S.pos === pos) {
      $("save-state").textContent = `Not saved: ${e.message}`;
      $("save-state").classList.add("error");
    }
  }
}

async function flushSave() {
  if (S.saveTimer) {
    clearTimeout(S.saveTimer);
    S.saveTimer = null;
    const payload = JSON.stringify({ rating: S.ann.rating, tags: S.ann.tags, notes: S.ann.notes, marks: S.ann.marks });
    const pos = S.pos;
    S.saving = S.saving.then(() => doSave(pos, payload));
  }
  if (S.stepTimer) {
    clearTimeout(S.stepTimer);
    S.saveStepsNow();
  }
  await S.saving;
}

// Before another episode or dataset is opened: saves what is still to be saved. False if the user
// stays, because edited masks could not be.
async function leaveEpisode() {
  await flushSave();
  return typeof masksLeave !== "function" || masksLeave();
}

// -- episode edits (edits.json) and subtask steps (labels.json) ---------------------------------

// Timestamps of the stream the cursor steps through: the first camera, else the first plot.
function frameTimes() {
  if (S.videos[0] && S.videos[0].ts.length) return S.videos[0].ts;
  if (S.plots[0] && S.plots[0].ts.length) return S.plots[0].ts;
  return null;
}

// Time of the frame under the cursor, and of the frame after it (Infinity at the last one).
function cursorFrame() {
  const ts = frameTimes();
  if (!ts) return { t: S.t, next: Infinity, first: true, last: true };
  const i = sampleAt(ts, S.t);
  return { t: ts[i], next: i + 1 < ts.length ? ts[i + 1] : Infinity, first: i === 0, last: i === ts.length - 1 };
}

// Time ranges an edit removes, for drawing: before start, after end, and the cuts.
function removedRanges() {
  const e = S.edits;
  if (!e) return [];
  const out = [];
  if (e.start != null) out.push([-Infinity, e.start]);
  if (e.end != null) out.push([e.end, Infinity]);
  for (const c of e.cuts) out.push([c[0], c[1]]);
  for (const d of e.dropped || []) out.push([d.t_start ?? -Infinity, d.t_end ?? Infinity]);
  return out;
}

function canEdit() {
  return !Team.on || Team.canEdit;
}

// Viewers (on-prem server) see episodes and the team's ratings but cannot rate.
function canReview() {
  return !Team.on || Team.canReview;
}

function renderEdits() {
  const e = S.edits;
  const ul = $("edit-list");
  ul.replaceChildren();
  const ok = canEdit();
  for (const id of ["edit-start", "edit-end", "edit-cut", "edit-split", "edit-revert", "step-add"]) $(id).disabled = !ok || !e;
  if (!e) return;
  const item = (cls, text, t, onRemove) => {
    const li = el("li", cls);
    const span = el("span", null, text);
    li.append(span);
    if (t != null && isFinite(t)) {
      li.title = "Click to jump here";
      li.addEventListener("click", () => { setPlaying(false); seek(t); });
    }
    if (onRemove && ok) {
      const x = el("button", "x", "×");
      x.title = "Undo this edit";
      x.addEventListener("click", (ev) => { ev.stopPropagation(); onRemove(); saveEdits(); });
      li.append(x);
    }
    ul.append(li);
  };
  if (e.start != null) item("trim", `Starts at ${fmtTime(e.start - S.t0)}`, e.start, () => { e.start = null; });
  if (e.end != null) item("trim", `Ends before ${fmtTime(e.end - S.t0)}`, e.end, () => { e.end = null; });
  e.cuts.forEach((c, k) => item("cut", `Cut ${fmtTime(c[0] - S.t0)} to ${fmtTime(c[1] - S.t0)}`, c[0], () => { e.cuts.splice(k, 1); }));
  e.splits.forEach((t, k) => item("split", `Split at ${fmtTime(t - S.t0)}`, t, () => { e.splits.splice(k, 1); }));
  for (const d of e.dropped || []) {
    const li = el("li", "dropped small", `Dropped ${fmtTime((d.t_start ?? S.t0) - S.t0)} to ${fmtTime((d.t_end ?? S.t1) - S.t0)}: too short for ${d.missing.join(", ")}`);
    ul.append(li);
  }
  const n = (e.pieces || []).length;
  const edited = e.start != null || e.end != null || e.cuts.length || e.splits.length;
  if (!edited) ul.append(el("li", "muted small", "Not edited. Trim, cut or split at the cursor."));
  const st = $("edit-status");
  st.textContent = edited ? `${n} episode${n === 1 ? "" : "s"} · ${(e.pieces || []).reduce((a, p) => a + p.length, 0)} frames` : "";
  st.className = `status ${edited ? "warn" : ""}`;
  const p = $("edit-pending");
  p.hidden = S.cutFrom == null;
  if (S.cutFrom != null) p.textContent = `Cutting from ${fmtTime(S.cutFrom - S.t0)}: move to the last frame to drop and press x again (Esc cancels).`;
  if (!ok) $("edit-state").textContent = Team.sso ? "Editing needs the editor or admin role on this dataset." : "Only admins edit episodes in team mode.";
}

function editsBody() {
  const e = S.edits;
  return JSON.stringify({ start: e.start, end: e.end, cuts: e.cuts, splits: e.splits });
}

async function saveEdits() {
  if (!S.edits || !canEdit()) return;
  const pos = S.pos;
  const payload = editsBody();
  $("edit-state").textContent = "Saving...";
  $("edit-state").classList.remove("error");
  const prev = S.saving;
  S.saving = prev.then(async () => {
    try {
      const saved = await api(`${epURL(pos)}/edits`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: payload,
      });
      const edited = saved.start != null || saved.end != null || saved.cuts.length || saved.splits.length;
      if (S.episodes[pos]) { S.episodes[pos].edited = !!edited; updateListItem(pos); }
      if (S.pos !== pos) return;
      S.edits = saved;
      $("edit-state").textContent = edited ? `Saved ${new Date().toLocaleTimeString()}` : "No edits";
      renderEdits();
      drawCursor();
    } catch (err) {
      if (S.pos === pos) {
        $("edit-state").textContent = `Not saved: ${err.message}`;
        $("edit-state").classList.add("error");
      }
    }
  });
  renderEdits();
  drawCursor();
  await S.saving;
}

function editStart() {
  if (!S.edits || !canEdit()) return;
  const f = cursorFrame();
  S.edits.start = f.first ? null : f.t;
  if (S.edits.end != null && S.edits.start != null && S.edits.end <= S.edits.start) S.edits.end = null;
  saveEdits();
}

function editEnd() {
  if (!S.edits || !canEdit()) return;
  const f = cursorFrame();
  S.edits.end = f.last ? null : f.next;
  if (S.edits.start != null && S.edits.end != null && S.edits.end <= S.edits.start) S.edits.start = null;
  saveEdits();
}

function editCut() {
  if (!S.edits || !canEdit()) return;
  const f = cursorFrame();
  if (S.cutFrom == null) {
    S.cutFrom = f.t;
    renderEdits();
    drawCursor();
    return;
  }
  const ts = frameTimes();
  const a = Math.min(S.cutFrom, f.t);
  const lastT = Math.max(S.cutFrom, f.t);
  let b = Infinity;
  if (ts) { const i = sampleAt(ts, lastT); b = i + 1 < ts.length ? ts[i + 1] : Infinity; }
  S.cutFrom = null;
  if (!isFinite(b)) S.edits.end = a; // cutting to the last frame is a trim
  else if (!ts || a <= ts[0]) S.edits.start = b; // and from the first frame too
  else S.edits.cuts.push([a, b]);
  S.edits.cuts.sort((x, y) => x[0] - y[0]);
  saveEdits();
}

function editSplit() {
  if (!S.edits || !canEdit()) return;
  const f = cursorFrame();
  if (f.first || S.edits.splits.some((t) => Math.abs(t - f.t) < 1e-9)) return;
  S.edits.splits.push(f.t);
  S.edits.splits.sort((x, y) => x - y);
  saveEdits();
}

function revertEdits() {
  if (!S.edits || !canEdit()) return;
  S.cutFrom = null;
  Object.assign(S.edits, { start: null, end: null, cuts: [], splits: [] });
  saveEdits();
}

// Subtask steps are labels.json segments: boundaries split the episode into named steps.
function stepSegments() {
  return (S.ep && S.ep.labels && Array.isArray(S.ep.labels.segments)) ? S.ep.labels.segments : [];
}

function renderSteps() {
  const ul = $("step-list");
  ul.replaceChildren();
  const ok = canEdit();
  stepSegments().forEach((sg, k) => {
    const li = el("li");
    const tb = el("button", "t", fmtTime(sg.t_start - S.t0));
    tb.title = `${fmtTime(sg.t_start - S.t0)} to ${fmtTime(sg.t_end - S.t0)}. Click to jump.`;
    tb.addEventListener("click", () => { setPlaying(false); seek(sg.t_start); });
    const input = el("input");
    input.value = sg.label || "";
    input.placeholder = `step ${k + 1}`;
    input.disabled = !ok;
    input.addEventListener("input", () => { sg.label = input.value; saveSteps(600); });
    const x = el("button", "x", "×");
    x.title = k === 0 ? "Remove this boundary (merge with the next step)" : "Remove this boundary (merge with the previous step)";
    x.disabled = !ok;
    x.addEventListener("click", () => removeStep(k));
    li.append(tb, input, x);
    ul.append(li);
  });
  if (!stepSegments().length) ul.append(el("li", "muted small", "No steps. Press p at the start of each subtask."));
}

function addStepBoundary() {
  if (!S.ep || !canEdit()) return;
  if (!S.ep.labels) S.ep.labels = { segments: [] };
  if (!Array.isArray(S.ep.labels.segments)) S.ep.labels.segments = [];
  const segs = S.ep.labels.segments;
  const t = cursorFrame().t;
  if (!segs.length) {
    if (t <= S.t0 + 1e-9) segs.push({ t_start: S.t0, t_end: S.t1, label: "" });
    else segs.push({ t_start: S.t0, t_end: t, label: "" }, { t_start: t, t_end: S.t1, label: "" });
  } else {
    if (segs.some((s) => Math.abs(s.t_start - t) < 1e-9)) return;
    const k = segs.findIndex((s) => t > s.t_start && t < s.t_end);
    if (k >= 0) {
      segs.splice(k + 1, 0, { t_start: t, t_end: segs[k].t_end, label: "" });
      segs[k].t_end = t;
    } else if (t >= segs[segs.length - 1].t_end) {
      segs.push({ t_start: t, t_end: S.t1, label: "" });
    } else if (t < segs[0].t_start) {
      segs.unshift({ t_start: t, t_end: segs[0].t_start, label: "" });
    } else return;
  }
  afterStepsChange();
  const inputs = $("step-list").querySelectorAll("input");
  const k = segs.findIndex((s) => Math.abs(s.t_start - t) < 1e-9);
  if (inputs[k]) inputs[k].focus();
}

function removeStep(k) {
  const segs = stepSegments();
  if (!segs[k]) return;
  if (segs.length === 1) segs.splice(0, 1);
  else if (k === 0) { segs[1].t_start = segs[0].t_start; segs.splice(0, 1); }
  else { segs[k - 1].t_end = segs[k].t_end; segs.splice(k, 1); }
  afterStepsChange();
}

function afterStepsChange() {
  renderSteps();
  renderLabels();
  drawCursor();
  saveSteps();
}

function saveSteps(delay = 0) {
  if (!S.ep || !canEdit()) return;
  clearTimeout(S.stepTimer);
  const pos = S.pos, url = `${epURL(pos)}/steps`;
  const payload = JSON.stringify({ segments: stepSegments().map((s) => ({ t_start: s.t_start, t_end: s.t_end, label: s.label || "" })) });
  const run = () => {
    S.stepTimer = null;
    $("edit-state").textContent = "Saving steps...";
    S.saving = S.saving.then(async () => {
      try {
        const saved = await api(url, {
          method: "PUT", headers: { "Content-Type": "application/json" }, body: payload,
        });
        if (S.pos === pos) $("edit-state").textContent = `Steps saved ${new Date().toLocaleTimeString()}`;
        if (S.episodes[pos]) {
          S.episodes[pos].labels = { ...(S.episodes[pos].labels || {}), steps: (saved.segments || []).map((x) => x.label) };
        }
        if (!S.ds.has_labels) { S.ds.has_labels = true; if (S.pos === pos) renderLabels(); }
      } catch (err) {
        if (S.pos === pos) {
          $("edit-state").textContent = `Steps not saved: ${err.message}`;
          $("edit-state").classList.add("error");
        }
      }
    });
  };
  S.saveStepsNow = run;
  if (delay) S.stepTimer = setTimeout(run, delay);
  else run();
}

// -- model labels panel ----------------------------------------------------------------------

function renderLabels() {
  const L = S.ep.labels;
  $("labels-card").hidden = !S.ds.has_labels;
  const st = $("labels-status");
  const ul = $("labels-steps");
  ul.replaceChildren();
  if (!L) {
    st.textContent = "";
    st.className = "status";
    $("labels-caption").textContent = "";
    $("labels-meta").textContent = "";
    ul.append(el("li", "muted small", "Not labelled. Run gripstream label on this dataset."));
    for (const id of ["labels-to-notes", "labels-to-marks"]) $(id).disabled = true;
    return;
  }
  for (const id of ["labels-to-notes", "labels-to-marks"]) $(id).disabled = false;
  const p = L.success_p != null ? ` ${(L.success_p * 100).toFixed(0)}%` : "";
  st.textContent = L.success === true ? `success${p}` : L.success === false ? `failure${p}` : "outcome ?";
  st.className = `status ${L.success === true ? "pass" : L.success === false ? "fail" : ""}`;
  st.title = "The model's guess whether the task was completed (P(yes) in percent)";
  $("labels-caption").textContent = L.caption || "";
  for (const s of L.segments || []) {
    const li = el("li", "seekable");
    li.dataset.t0 = s.t_start;
    li.dataset.t1 = s.t_end;
    li.append(el("span", "t", `${fmtTime(s.t_start - S.t0)}`), el("span", null, s.label || "(no label)"));
    li.title = `${fmtTime(s.t_start - S.t0)} to ${fmtTime(s.t_end - S.t0)}. Click to jump.`;
    li.addEventListener("click", () => { setPlaying(false); seek(s.t_start); });
    ul.append(li);
  }
  if (!(L.segments || []).length) ul.append(el("li", "muted small", "No steps."));
  const meta = [L.model, L.camera, L.seconds != null ? `${L.seconds.toFixed(0)} s` : null].filter(Boolean);
  $("labels-meta").textContent = meta.join(" · ");
}

function highlightStep() {
  for (const li of $("labels-steps").children) {
    if (li.dataset.t0 === undefined) continue;
    li.classList.toggle("now", S.t >= Number(li.dataset.t0) && S.t <= Number(li.dataset.t1));
  }
}

function labelsToNotes() {
  const L = S.ep && S.ep.labels;
  if (!S.ann || !L || !L.caption) return;
  if (S.ann.notes.includes(L.caption)) return;
  S.ann.notes = S.ann.notes ? `${S.ann.notes}\n${L.caption}` : L.caption;
  renderAnnotation();
  save();
}

function labelsToMarks() {
  const L = S.ep && S.ep.labels;
  if (!S.ann || !L) return;
  for (const s of L.segments || []) {
    const t = +Number(s.t_start).toFixed(4);
    if (!S.ann.marks.some((m) => Math.abs(m.t - t) < 1e-3)) S.ann.marks.push({ t, label: s.label || "" });
  }
  afterMarksChange();
}

// -- quality panel ---------------------------------------------------------------------------

function renderQuality() {
  const q = S.ep.quality;
  $("quality-card").hidden = !S.ds.has_quality;
  const ul = $("quality-flags");
  ul.replaceChildren();
  const st = $("quality-status");
  if (!q) {
    st.textContent = "";
    st.className = "status";
    ul.append(el("li", "muted small", "No quality report for this episode."));
    return;
  }
  st.textContent = q.status ? `${q.status}${q.score != null ? ` · ${(q.score * 100).toFixed(0)}` : ""}` : "";
  st.className = `status ${q.status || ""}`;
  const flags = Array.isArray(q.flags) ? q.flags : [];
  if (!flags.length) ul.append(el("li", "muted small", "No flags."));
  const checks = S.ds.quality_checks || {};
  for (const f of flags) {
    const li = el("li", f.severity || "info");
    const icon = f.severity === "fail" ? "✗ " : f.severity === "warn" ? "! " : "i ";
    li.append(el("div", "check", icon + f.check + (f.stream ? ` · ${f.stream}` : "")));
    if (f.message) li.append(el("div", "msg", f.message));
    if (f.t_start != null) {
      li.classList.add("seekable");
      const range = f.t_end != null && f.t_end !== f.t_start ? `${fmtTime(f.t_start - S.t0)} to ${fmtTime(f.t_end - S.t0)}` : fmtTime(f.t_start - S.t0);
      li.append(el("div", "msg", range));
      li.title = "Jump to this moment";
      li.addEventListener("click", () => { setPlaying(false); seek(f.t_start); });
    }
    if (checks[f.check] && checks[f.check].description) li.title = `${checks[f.check].description}${li.title ? `\n${li.title}` : ""}`;
    ul.append(li);
  }
}

// -- visual search, similar episodes, duplicates -------------------------------------------

function setVisual(on) {
  S.visual = on;
  const b = $("search-mode");
  b.setAttribute("aria-pressed", String(on));
  $("search").placeholder = on ? "Describe a moment, e.g. gripper drops the cube  (Enter)" :
    "Search task, caption, tag, note, index  ( / )";
  if (!on && S.hits) S.hits = null;
  showHitsBar();
  applyFilters();
}

function showHitsBar(message, isError) {
  const bar = $("hits-bar");
  const text = message || (S.hits ? S.hits.label : "");
  bar.hidden = !text;
  bar.classList.toggle("error", !!isError);
  $("hits-label").textContent = text;
  $("hits-clear").hidden = !S.hits && !isError;
}

function setHits(label, list) {
  const byPos = new Map();
  for (const h of list) if (!byPos.has(h.position)) byPos.set(h.position, h);
  S.hits = { label, list, byPos };
  showHitsBar();
  applyFilters();
  $("episodes").scrollTop = 0;
}

function clearHits() {
  S.hits = null;
  S.searchSeq++;
  showHitsBar();
  applyFilters();
}

async function runVisualSearch() {
  const q = $("search").value.trim();
  if (!q) { clearHits(); return; }
  const seq = ++S.searchSeq;
  showHitsBar(S.ds._searched ? `Searching for "${q}"...` : `Loading the search model (first search only), then searching for "${q}"...`);
  try {
    const res = await api(`/api/datasets/${encodeURIComponent(S.ds.id)}/search?q=${encodeURIComponent(q)}&k=100`);
    if (seq !== S.searchSeq) return;
    S.ds._searched = true;
    setHits(`Best matches for "${res.query}" (${res.hits.length})`, res.hits);
  } catch (e) {
    if (seq !== S.searchSeq) return;
    S.hits = null;
    applyFilters();
    showHitsBar(`Visual search failed: ${e.message}`, true);
  }
}

async function findMoments() {
  if (!S.ep || !S.ds.has_embeddings) return;
  const cam = S.videos[0] ? S.videos[0].name : "";
  const seq = ++S.searchSeq;
  const pos = S.pos, t = S.t, index = S.ep.index;
  showHitsBar("Looking for similar moments...");
  try {
    const hits = await api(`${epURL(pos)}/moments?t=${t.toFixed(3)}&camera=${encodeURIComponent(cam)}&k=100`);
    if (seq !== S.searchSeq) return;
    setHits(`Moments like episode ${index} at ${fmtTime(t - S.t0)} (${shortCam(cam)})`, hits);
  } catch (e) {
    if (seq === S.searchSeq) showHitsBar(`Could not find similar moments: ${e.message}`, true);
  }
}

async function renderSimilar(token) {
  const card = $("similar-card");
  card.hidden = !S.ds.has_embeddings;
  const ul = $("similar-list");
  ul.replaceChildren();
  if (!S.ds.has_embeddings) return;
  let list;
  try {
    list = await api(`${epURL(S.pos)}/similar?k=6`);
  } catch (e) {
    if (token === S.loadToken) ul.append(el("li", "muted small", e.message));
    return;
  }
  if (token !== S.loadToken) return;
  if (!list.length) ul.append(el("li", "muted small", "No similar episodes."));
  for (const s of list) {
    const e = S.episodes[s.position];
    const li = el("li");
    li.append(el("span", null, e ? `Episode ${e.index}${e.task ? ` · ${e.task}` : ""}` : `Position ${s.position}`), el("span", "score", s.score.toFixed(3)));
    li.title = "Cosine of the mean frame embeddings. Click to open.";
    li.addEventListener("click", () => openEpisode(s.position));
    ul.append(li);
  }
}

function renderDuplicates() {
  const d = S.ep.duplicates;
  const card = $("dup-card");
  card.hidden = !S.ds.has_duplicates;
  const ul = $("dup-list");
  ul.replaceChildren();
  const st = $("dup-status");
  if (!d) {
    st.textContent = "";
    st.className = "status";
    ul.append(el("li", "muted small", "No duplicates of this episode."));
    return;
  }
  const keeper = d.duplicate_of == null;
  st.textContent = keeper ? `kept · ${d.size} copies` : "redundant copy";
  st.className = `status ${keeper ? "pass" : "warn"}`;
  st.title = keeper ? "First of its group: subset --drop-duplicates keeps it" : "subset --drop-duplicates drops it";
  for (const p of d.pairs || []) {
    const other = p.a === S.pos ? p.b : p.a;
    const e = S.episodes[other];
    const li = el("li", "seekable");
    li.append(el("div", "check", `Episode ${e ? e.index : other}${other === d.duplicate_of ? " (kept)" : ""}`));
    const bits = [p.exact ? "exact copy" : "near copy"];
    if (p.visual != null && !p.exact) bits.push(`visual ${p.visual.toFixed(3)}`);
    if (p.trajectory != null && !p.exact) bits.push(`trajectory ${p.trajectory.toFixed(3)} sd`);
    if (p.duration_ratio && p.duration_ratio !== 1) bits.push(`length x${p.duration_ratio.toFixed(2)}`);
    li.append(el("div", "msg", bits.join(" · ")));
    li.title = "Open this episode";
    li.addEventListener("click", () => openEpisode(other));
    ul.append(li);
  }
}

// -- influence (influence.json) ---------------------------------------------------------------

function renderInfluence() {
  const inf = S.ep ? S.ep.influence : null;
  const card = $("influence-card");
  card.hidden = !(S.ds && S.ds.has_influence);
  if (card.hidden) return;
  const st = $("influence-status");
  const dl = $("influence-detail");
  dl.replaceChildren();
  if (!inf) {
    st.textContent = "";
    dl.append(el("dd", "muted", "No score for this episode (held out, or added after scoring)."));
    return;
  }
  st.textContent = inf.score <= -2 ? "hurts" : inf.score >= 2 ? "helps" : "typical";
  st.className = `status ${inf.score <= -2 ? "fail" : inf.score >= 2 ? "pass" : ""}`;
  const kv = (k, v) => dl.append(el("dt", null, k), el("dd", null, v));
  kv("Score", `${inf.score >= 0 ? "+" : ""}${inf.score.toFixed(2)}`);
  if (inf.rank != null) kv("Rank", `${inf.rank + 1} of ${inf.of} (1 = most harmful)`);
  if (inf.heldout_term != null) kv("Held-out term", fmtNum(inf.heldout_term));
  if (inf.loss_term != null) kv("Loss term", fmtNum(-inf.loss_term));
  if (inf.final_loss != null) kv("Policy loss", fmtNum(inf.final_loss));
  if (inf.method) kv("Method", inf.method);
}

// -- policy evaluation (evals.json) ----------------------------------------------------------

const evalPct = (v) => (v == null ? "-" : `${Math.round(v * 100)}%`);
const shortHash = (h) => (h ? String(h).slice(0, 12) : "-");

function runLabel(r) {
  return r.name ? `${r.name} (${r.run})` : r.run;
}

function fillEvalFilter(runs) {
  const sel = $("f-eval");
  const cur = sel.value;
  sel.replaceChildren();
  const add = (value, label) => { const o = el("option", null, label); o.value = value; sel.append(o); };
  add("", "Any rollout");
  if (runs.length) {
    add("rollout", "Rollouts only");
    add("success", "Rollout: success");
    add("failure", "Rollout: failure");
    for (const r of runs) add(`run:${r.run}`, `Run ${runLabel(r)} · ${evalPct(r.success_rate)}`);
  }
  sel.hidden = !runs.length;
  sel.value = [...sel.options].some((o) => o.value === cur) ? cur : "";
}

function renderEval() {
  const card = $("eval-card");
  const runs = (S.ds && S.ds.eval_runs) || [];
  const ev = S.ep ? S.ep.eval : null;
  card.hidden = !runs.length && !ev;
  if (card.hidden) return;
  const st = $("eval-status");
  st.textContent = !ev ? "" : ev.success == null ? "unjudged" : ev.success ? "success" : "failure";
  st.className = `status ${!ev || ev.success == null ? "" : ev.success ? "pass" : "fail"}`;
  const dl = $("eval-detail");
  dl.replaceChildren();
  const run = ev ? runs.find((r) => r.run === ev.run) : null;
  const kv = (k, v, title) => {
    const dt = el("dt", null, k), dd = el("dd", null, v);
    if (title) dd.title = title;
    dl.append(dt, dd);
  };
  if (!ev) {
    dl.append(el("dd", "muted", "Not a policy rollout."));
  } else {
    kv("Run", runLabel({ run: ev.run, name: ev.run_name }));
    if (run) {
      kv("Checkpoint", shortHash(run.checkpoint), `${run.checkpoint_path || ""}\nsha256 ${run.checkpoint || ""}`);
      kv("Trained on", `${shortHash(run.train_fingerprint)}${run.train_name ? ` (${run.train_name})` : ""}`, `dataset fingerprint ${run.train_fingerprint || "unknown"}`);
      if (run.env) kv("Environment", run.env);
    }
    if (ev.seed != null) kv("Seed", String(ev.seed));
    for (const [k, v] of Object.entries(ev.metrics || {})) kv(k.replace(/_/g, " "), fmtNum(v));
  }
  const table = $("eval-runs");
  table.replaceChildren();
  const head = el("tr");
  for (const h of ["Run", "Checkpoint", "Trained on", "Success", "95% CI"]) head.append(el("th", null, h));
  table.append(head);
  for (const r of runs) {
    const tr = el("tr", ev && r.run === ev.run ? "current" : "");
    const name = el("td");
    const a = el("a", null, runLabel(r));
    a.href = "#";
    a.title = "Show only this run's rollouts";
    a.addEventListener("click", (e) => { e.preventDefault(); $("f-eval").value = `run:${r.run}`; applyFilters(); });
    name.append(a);
    tr.append(name, el("td", "mono", shortHash(r.checkpoint)), el("td", "mono", shortHash(r.train_fingerprint)));
    tr.append(el("td", "num", `${evalPct(r.success_rate)} (${r.successes}/${r.episodes})`));
    tr.append(el("td", "num", r.ci95 ? `${evalPct(r.ci95[0])} to ${evalPct(r.ci95[1])}` : "-"));
    table.append(tr);
  }
}

// -- learned score ---------------------------------------------------------------------------

function renderScore(message, isError) {
  const sc = S.ep ? S.ep.score : null;
  const st = $("score-status");
  const ul = $("score-reasons");
  ul.replaceChildren();
  if (!sc) {
    st.textContent = "";
    st.className = "status";
    ul.append(el("li", "muted small", S.ds.has_scores ? "No score for this episode." :
      "No learned score yet. Rate at least 4 good and 4 bad episodes, then train."));
  } else {
    const v = sc.p_good;
    st.textContent = `${Math.round(v * 100)}% good`;
    st.className = `status ${v >= 0.7 ? "pass" : v < 0.3 ? "fail" : "warn"}`;
    st.title = "The model's probability that you would rate this episode good";
    for (const r of sc.top || []) {
      const li = el("li", r.contribution > 0 ? "up" : "down");
      const dir = r.z > 0 ? "high" : "low";
      li.append(el("div", "check", `${r.feature} ${dir} (${r.z > 0 ? "+" : ""}${r.z.toFixed(1)} sd)`));
      li.append(el("div", "msg", `${r.contribution > 0 ? "raises" : "lowers"} the score`));
      li.title = r.description || r.feature;
      ul.append(li);
    }
    if (!(sc.top || []).length) ul.append(el("li", "muted small", "Close to the typical episode on every feature."));
  }
  const tr = S.ds.scores_training;
  const meta = $("score-meta");
  meta.classList.toggle("error", !!isError);
  if (message) meta.textContent = message;
  else if (tr && tr.cv_auc != null) meta.textContent = `Trained on ${tr.good} good and ${tr.bad} bad ratings · cross-validated AUC ${tr.cv_auc.toFixed(2)}`;
  else if (tr) meta.textContent = tr.labels || "";
  else meta.textContent = "";
}

async function trainScore() {
  if (!S.ds) return;
  const btn = $("score-train");
  btn.disabled = true;
  renderScore("Training...");
  try {
    await flushSave();
    await api(`/api/datasets/${encodeURIComponent(S.ds.id)}/score`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    const fresh = await api(`/api/datasets/${encodeURIComponent(S.ds.id)}`);
    Object.assign(S.ds, fresh);
    S.episodes = await api(`/api/datasets/${encodeURIComponent(S.ds.id)}/episodes`);
    $("sort-row").hidden = !S.ds.has_scores;
    applyFilters();
    if (S.pos !== null) {
      const ep = await api(epURL(S.pos));
      if (S.ep && ep.pos === S.ep.pos) S.ep.score = ep.score;
    }
    renderScore();
  } catch (e) {
    renderScore(`Not trained: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

// -- wiring ----------------------------------------------------------------------------------

function typing(target) {
  return target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT");
}

function bindUI() {
  $("dataset").addEventListener("change", (e) => openDataset(e.target.value, null, null));
  for (const id of ["f-rating", "f-quality", "f-tag", "f-success", "f-dup", "f-eval"]) $(id).addEventListener("change", applyFilters);
  $("search-mode").addEventListener("click", () => { setVisual(!S.visual); $("search").focus(); });
  $("search").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && S.visual) { e.preventDefault(); runVisualSearch(); }
  });
  $("hits-clear").addEventListener("click", () => { clearHits(); showHitsBar(); });
  $("find-moments").addEventListener("click", findMoments);
  $("sort").addEventListener("change", applyFilters);
  $("score-train").addEventListener("click", trainScore);
  $("labels-to-notes").addEventListener("click", labelsToNotes);
  $("labels-to-marks").addEventListener("click", labelsToMarks);
  $("search").addEventListener("input", () => { if (!S.visual) applyFilters(); });
  $("play").addEventListener("click", () => setPlaying(!S.playing));
  $("step-back").addEventListener("click", () => frameStep(-1));
  $("step-fwd").addEventListener("click", () => frameStep(1));
  $("prev-ep").addEventListener("click", () => stepEpisode(-1));
  $("next-ep").addEventListener("click", () => stepEpisode(1));
  $("speed").addEventListener("change", (e) => { S.speed = Number(e.target.value); if (S.playing) syncVideos(false); });
  $("normalize").addEventListener("change", (e) => { S.normalize = e.target.checked; for (const p of S.plots) drawPlot(p); drawCursor(); });
  $("rate-good").addEventListener("click", () => setRating("good"));
  $("rate-bad").addEventListener("click", () => setRating("bad"));
  $("rate-clear").addEventListener("click", () => { if (S.ann) { S.ann.rating = null; renderAnnotation(); save(); } });
  $("add-mark").addEventListener("click", addMark);
  $("tag-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); addTag(e.target.value); e.target.value = ""; }
  });
  $("notes").addEventListener("input", (e) => { if (S.ann) { S.ann.notes = e.target.value; save(700); } });
  $("help-btn").addEventListener("click", () => $("help").showModal());
  $("edit-start").addEventListener("click", editStart);
  $("edit-end").addEventListener("click", editEnd);
  $("edit-cut").addEventListener("click", editCut);
  $("edit-split").addEventListener("click", editSplit);
  $("edit-revert").addEventListener("click", revertEdits);
  $("step-add").addEventListener("click", addStepBoundary);
  bindTimeline();
  window.addEventListener("resize", () => { for (const p of S.plots) drawPlot(p); drawCursor(); });
  window.addEventListener("beforeunload", (e) => {
    if (S.saveTimer || S.stepTimer) flushSave();
    if (typeof Masks !== "undefined" && Masks.dirty.size) { e.preventDefault(); e.returnValue = ""; } // the browser asks first
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && typing(e.target)) { e.target.blur(); return; }
    if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || !S.ep) return;
    const k = e.key;
    let handled = true;
    if (k === " ") setPlaying(!S.playing);
    else if (k === "ArrowRight") e.shiftKey ? (setPlaying(false), seek(S.t + 1)) : frameStep(1);
    else if (k === "ArrowLeft") e.shiftKey ? (setPlaying(false), seek(S.t - 1)) : frameStep(-1);
    else if (k === "Home") seek(S.t0);
    else if (k === "End") seek(S.t1);
    else if (k === "j" || k === "ArrowDown") stepEpisode(1);
    else if (k === "k" || k === "ArrowUp") stepEpisode(-1);
    else if (k === "g") setRating("good");
    else if (k === "b") setRating("bad");
    else if (k === "u") { if (S.ann) { S.ann.rating = null; renderAnnotation(); save(); } }
    else if (k === "m") addMark();
    else if (k === "[") editStart();
    else if (k === "]") editEnd();
    else if (k === "x") editCut();
    else if (k === "s") editSplit();
    else if (k === "p") addStepBoundary();
    else if (k === "Escape" && S.cutFrom != null) { S.cutFrom = null; renderEdits(); drawCursor(); }
    else if (k === "t") $("tag-input").focus();
    else if (k === "n") $("notes").focus();
    else if (k === "/") $("search").focus();
    else if (k === "v" && S.ds && S.ds.has_embeddings) { setVisual(!S.visual); $("search").focus(); }
    else if (k === "f" && S.ds && S.ds.has_embeddings) findMoments();
    else if (k === "q" && Team.queue) Team.next(false);
    else if (k === "Escape" && S.hits) clearHits();
    else if (k === "?") $("help").showModal();
    else handled = false;
    if (handled) e.preventDefault();
  });
}

init();
