// gripstream catalog page: search across catalogued datasets, lineage, mixtures and subsets.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attrs) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  return e;
};

const C = { info: null, last: null, busy: false };

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (r.status === 401) { location.href = "/"; throw new Error("log in first"); }
  if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
  return body;
}

function humanBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const k = Math.min(Math.floor(Math.log(n) / Math.log(1024)), u.length - 1);
  return `${(n / 1024 ** k).toFixed(1)} ${u[k]}`;
}

// -- form <-> query ------------------------------------------------------------------------------

const FIELDS = {
  text: "q-text", task: "q-task", robot: "q-robot", camera: "q-camera", dataset: "q-dataset",
  source_format: "q-format", annotations: "q-annotations", quality: "q-quality",
  min_length: "q-min-length", max_length: "q-max-length", min_score: "q-min-score",
  eval_run: "q-eval-run", eval_success: "q-eval-success",
};

function readForm() {
  const p = {};
  for (const [k, id] of Object.entries(FIELDS)) {
    const v = $(id).value.trim();
    if (v !== "") p[k] = v;
  }
  if ($("q-dups").checked) p.drop_duplicates = "1";
  if ($("q-visual").checked && p.text) { p.visual = p.text; delete p.text; }
  return p;
}

function writeForm(p) {
  for (const [k, id] of Object.entries(FIELDS)) $(id).value = p[k] || "";
  if (p.visual) { $("q-text").value = p.visual; $("q-visual").checked = true; }
  $("q-dups").checked = !!p.drop_duplicates;
}

function fillSelect(id, values, label) {
  const s = $(id);
  const keep = s.value;
  s.replaceChildren(el("option", null, label));
  s.firstChild.value = "";
  for (const v of values) {
    const o = el("option", null, v.label || v);
    o.value = v.value || v;
    s.append(o);
  }
  s.value = keep;
}

// -- loading -------------------------------------------------------------------------------------

async function loadInfo() {
  C.info = await api("/api/catalog");
  const s = C.info.summary;
  $("cat-meta").textContent = `${s.datasets} datasets · ${s.episodes} episodes · ${s.frames} frames · ${s.path}`;
  fillSelect("q-robot", s.robots, "Any robot");
  fillSelect("q-camera", s.cameras, "Any camera");
  fillSelect("q-format", s.source_formats, "Any format");
  fillSelect("q-dataset", C.info.datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.num_episodes})` })), "Any dataset");
  $("q-visual").disabled = !s.embedding_models.length;
  $("q-visual").parentElement.title = s.embedding_models.length
    ? `Embeddings: ${s.embedding_models.join(", ")}`
    : "No catalogued dataset has embeddings (gripstream embed)";
}

async function search() {
  const p = readForm();
  history.replaceState(null, "", `#${new URLSearchParams(p)}`);
  $("cat-error").textContent = "";
  $("cat-counts").textContent = "Searching...";
  try {
    const res = await api(`/api/catalog/search?${new URLSearchParams(p)}`);
    C.last = { params: p, res };
    renderResults(res);
  } catch (e) {
    $("cat-counts").textContent = "";
    $("cat-error").textContent = e.message;
  }
}

// -- results -------------------------------------------------------------------------------------

function renderResults(res) {
  const byDs = new Map();
  for (const h of res.hits) {
    if (!byDs.has(h.dataset)) byDs.set(h.dataset, []);
    byDs.get(h.dataset).push(h);
  }
  const nDs = byDs.size;
  $("cat-counts").textContent = `${res.episodes} episodes · ${res.frames} frames · ${nDs} dataset${nDs === 1 ? "" : "s"}`;
  const box = $("cat-results");
  box.replaceChildren();
  const info = new Map((C.info ? C.info.datasets : []).map((d) => [d.location, d]));
  for (const [loc, hits] of byDs) {
    const d = info.get(loc) || {};
    const sec = el("section", "cat-ds");
    const head = el("div", "cat-ds-head");
    head.append(el("strong", null, d.name || loc));
    const bits = [d.robot, d.source_format, `${hits.length} of ${d.num_episodes} episodes`, humanBytes(d.total_bytes)].filter(Boolean);
    head.append(el("span", "muted small", bits.join(" · ")));
    head.title = loc;
    sec.append(head);
    const table = el("table", "grid cat-table");
    const tr = el("tr");
    const visual = !!res.visual;
    for (const h of [visual ? "Frame" : null, "Episode", "Task", "Frames", "Rating", "Quality", visual ? "Match" : "Score", "Caption"].filter(Boolean)) tr.append(el("th", null, h));
    table.append(tr);
    for (const h of hits) {
      const row = el("tr");
      if (visual) {
        const td = el("td");
        if (h.review_id && h.camera) {
          const img = el("img", "th");
          img.loading = "lazy";
          img.alt = "";
          img.src = `/api/datasets/${encodeURIComponent(h.review_id)}/episodes/${h.pos}/frame/${encodeURIComponent(h.camera)}.jpg?t=${h.t.toFixed(3)}&w=96`;
          td.append(img);
        }
        row.append(td);
      }
      const ep = el("td");
      if (h.review_id) {
        const a = el("a", null, `#${h.index}`);
        a.href = `/#ds=${encodeURIComponent(h.review_id)}&ep=${h.pos}${h.t != null ? `&t=${h.t}` : ""}`;
        a.title = `Open position ${h.pos} in the review dashboard`;
        ep.append(a);
      } else {
        ep.textContent = `#${h.index}`;
        ep.title = "Remote dataset: not served by this dashboard";
      }
      row.append(ep, el("td", "task", h.task || ""), el("td", "num", String(h.length)));
      row.append(el("td", `rating ${h.rating || ""}`, h.rating || ""));
      row.append(el("td", `q ${h.quality || ""}`, h.quality || ""));
      let score = "";
      if (visual) score = h.probability != null ? `${(h.probability * 100).toFixed(0)}%` : (h.score != null ? h.score.toFixed(3) : "");
      else if (h.p_good != null) score = h.p_good.toFixed(2);
      row.append(el("td", "num", score), el("td", "caption", h.caption || ""));
      table.append(row);
    }
    sec.append(table);
    box.append(sec);
  }
  if (!res.hits.length) box.append(el("p", "muted", "No episodes match."));
  $("mix-btn").disabled = !res.hits.length;
  $("subset-btn").disabled = !res.hits.length;
}

// -- policy evaluations ----------------------------------------------------------------------------

const pct = (v) => (v == null ? "-" : `${Math.round(v * 100)}%`);
const short = (h) => (h ? String(h).slice(0, 12) : "-");

async function renderEvals() {
  const res = await api("/api/catalog/evals");
  const runs = res.runs || [];
  $("evals-sec").hidden = !runs.length;
  fillSelect("q-eval-run", runs.map((r) => ({ value: r.run, label: `${r.name || r.run} · ${pct(r.success_rate)}` })), "Any eval run");
  const box = $("evals");
  box.replaceChildren();
  if (!runs.length) return;
  const metricNames = [...new Set(runs.flatMap((r) => Object.keys(r.metrics || {})))]
    .filter((m) => ["return", "max_reward", "max_coverage", "steps"].includes(m));
  const table = el("table", "grid cat-table cat-evals");
  const head = el("tr");
  for (const h of ["Run", "Rollouts in", "Checkpoint", "Trained on", "Env", "Success", "95% CI", ...metricNames.map((m) => m.replace(/_/g, " "))]) head.append(el("th", null, h));
  table.append(head);
  for (const r of runs) {
    const tr = el("tr");
    const name = el("td");
    const a = el("a", null, r.name ? `${r.name} (${r.run})` : r.run);
    a.href = "#";
    a.title = "List this run's rollouts";
    a.addEventListener("click", (e) => { e.preventDefault(); writeForm({ eval_run: r.run }); search(); });
    name.append(a);
    const where = el("td");
    if (r.review_id) {
      const l = el("a", null, r.dataset_name || r.dataset);
      l.href = `/#ds=${encodeURIComponent(r.review_id)}`;
      l.title = `Open the rollouts in the review dashboard\n${r.dataset}`;
      where.append(l);
    } else {
      where.textContent = r.dataset_name || r.dataset;
      where.title = r.dataset;
    }
    const ck = el("td", "mono", short(r.checkpoint));
    ck.title = `${r.checkpoint_path || ""}\nsha256 ${r.checkpoint || "unknown"}`;
    const train = el("td");
    const fp = `${short(r.train_fingerprint)}${r.train_name ? ` (${r.train_name})` : ""}`;
    if (r.train_dataset) {
      const l = el("a", null, fp);
      l.href = r.train_dataset.review_id ? `/#ds=${encodeURIComponent(r.train_dataset.review_id)}` : "#";
      if (!r.train_dataset.review_id) l.addEventListener("click", (e) => { e.preventDefault(); writeForm({ dataset: r.train_dataset.name }); search(); });
      l.title = `Training dataset ${r.train_dataset.location}\nfingerprint ${r.train_fingerprint}`;
      train.append(l);
    } else {
      train.textContent = fp;
      train.title = r.train_fingerprint ? `fingerprint ${r.train_fingerprint} (training dataset not catalogued)` : "training dataset unknown";
    }
    tr.append(name, where, ck, train, el("td", null, r.env || ""));
    tr.append(el("td", "num", `${pct(r.success_rate)} (${r.successes}/${r.judged})`));
    tr.append(el("td", "num", r.ci95 ? `${pct(r.ci95[0])} to ${pct(r.ci95[1])}` : "-"));
    for (const m of metricNames) {
      const v = (r.metrics || {})[m];
      tr.append(el("td", "num", v == null ? "" : Number(v).toPrecision(3)));
    }
    table.append(tr);
  }
  box.append(table);
}

// -- building --------------------------------------------------------------------------------------

async function downloadMixture() {
  if (!C.last) return;
  const body = { ...C.last.params, weighting: $("mix-weighting").value };
  try {
    const spec = await api("/api/catalog/mixture", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const blob = new Blob([JSON.stringify(spec, null, 1)], { type: "application/json" });
    const a = el("a");
    a.href = URL.createObjectURL(blob);
    a.download = "mixture.json";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    const n = spec.sources.length;
    $("build-msg").textContent = `Mixture of ${n} source${n === 1 ? "" : "s"} downloaded. Load it with gripstream.catalog.load_mixture("mixture.json", chunk_len=16).`;
    $("build-msg").classList.remove("error-text");
  } catch (e) {
    $("build-msg").textContent = e.message;
    $("build-msg").classList.add("error-text");
  }
}

async function buildSubset() {
  if (!C.last) return;
  const name = $("subset-name").value.trim();
  if (!name) { $("subset-name").focus(); return; }
  $("build-msg").textContent = "Copying episodes...";
  $("build-msg").classList.remove("error-text");
  try {
    const r = await api("/api/catalog/subset", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...C.last.params, name }),
    });
    $("build-msg").textContent = `Wrote ${r.episodes} episodes, ${r.frames} frames to ${r.path} (catalogued).`;
    await loadInfo();
    renderEvals();
    renderLineage();
  } catch (e) {
    $("build-msg").textContent = e.message;
    $("build-msg").classList.add("error-text");
  }
}

async function reindex() {
  $("cat-update").disabled = true;
  try {
    const res = await api("/api/catalog/update", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const changed = res.filter((r) => r.status === "reindexed" || r.status === "indexed").length;
    $("cat-counts").textContent = `Re-indexed ${changed} of ${res.length} datasets.`;
    await loadInfo();
    renderEvals();
    renderLineage();
  } catch (e) {
    $("cat-error").textContent = e.message;
  } finally {
    $("cat-update").disabled = false;
  }
}

// -- lineage ---------------------------------------------------------------------------------------

async function renderLineage() {
  const g = await api("/api/catalog/lineage");
  const box = $("lineage");
  box.replaceChildren();
  if (!g.nodes.length) { box.append(el("p", "muted small", "Nothing catalogued.")); return; }
  const parents = new Map(g.nodes.map((n) => [n.id, []]));
  for (const e of g.edges) if (parents.has(e.to)) parents.get(e.to).push(e.from);
  const depth = new Map();
  const visit = (id, seen) => {
    if (depth.has(id)) return depth.get(id);
    if (seen.has(id)) return 0;
    seen.add(id);
    const ps = parents.get(id) || [];
    const d = ps.length ? 1 + Math.max(...ps.map((p) => visit(p, seen))) : 0;
    depth.set(id, d);
    return d;
  };
  for (const n of g.nodes) visit(n.id, new Set());
  const cols = new Map();
  for (const n of g.nodes) {
    const d = depth.get(n.id);
    if (!cols.has(d)) cols.set(d, []);
    cols.get(d).push(n);
  }
  const W = 190, H = 40, GX = 80, GY = 16;
  const pos = new Map();
  let maxRows = 0;
  for (const [d, list] of cols) {
    list.sort((a, b) => String(a.name).localeCompare(String(b.name)));
    list.forEach((n, i) => pos.set(n.id, { x: 10 + d * (W + GX), y: 10 + i * (H + GY) }));
    maxRows = Math.max(maxRows, list.length);
  }
  const width = 20 + cols.size * (W + GX), height = 20 + maxRows * (H + GY);
  const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Lineage graph" });
  for (const e of g.edges) {
    const a = pos.get(e.from), b = pos.get(e.to);
    if (!a || !b) continue;
    const x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x, y2 = b.y + H / 2, mx = (x1 + x2) / 2;
    root.append(svg("path", { d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, class: "edge" }));
    const t = svg("text", { x: mx, y: (y1 + y2) / 2 - 4, class: "edge-label", "text-anchor": "middle" });
    t.textContent = e.op;
    root.append(t);
  }
  for (const n of g.nodes) {
    const p = pos.get(n.id);
    const grp = svg("g", { class: `node ${n.catalogued ? "in" : "out"}`, transform: `translate(${p.x},${p.y})` });
    const title = svg("title");
    title.textContent = `${n.location || n.name}${n.episodes != null ? `\n${n.episodes} episodes` : ""}\n${n.id}`;
    grp.append(title, svg("rect", { width: W, height: H, rx: 6 }));
    const label = svg("text", { x: 10, y: 17 });
    label.textContent = String(n.name).length > 26 ? `${String(n.name).slice(0, 25)}…` : n.name;
    const sub = svg("text", { x: 10, y: 32, class: "sub" });
    sub.textContent = n.catalogued ? `${n.episodes} episodes` : n.source ? "source" : "not catalogued";
    grp.append(label, sub);
    if (n.catalogued) {
      grp.style.cursor = "pointer";
      grp.addEventListener("click", () => { writeForm({ dataset: n.name }); search(); });
    }
    root.append(grp);
  }
  box.append(root);
}

// -- start -------------------------------------------------------------------------------------------

async function init() {
  $("cat-form").addEventListener("submit", (e) => { e.preventDefault(); search(); });
  $("q-clear").addEventListener("click", () => { writeForm({}); search(); });
  $("mix-btn").addEventListener("click", downloadMixture);
  $("subset-btn").addEventListener("click", buildSubset);
  $("cat-update").addEventListener("click", reindex);
  for (const id of ["q-robot", "q-camera", "q-dataset", "q-format", "q-annotations", "q-quality", "q-dups", "q-eval-run", "q-eval-success"]) $(id).addEventListener("change", search);
  try {
    const me = await fetch("/api/me").then((r) => r.json());
    if (me.team && !me.user) { location.href = "/"; return; }
    if (me.team && me.user && me.user.role !== "admin") {
      $("subset-btn").disabled = true;
      $("cat-update").hidden = true;
    }
    await loadInfo();
    await renderEvals();
  } catch (e) {
    $("cat-error").textContent = `Could not load the catalog: ${e.message}`;
    return;
  }
  writeForm(Object.fromEntries(new URLSearchParams(location.hash.slice(1))));
  await search();
  await renderLineage();
}

init();
