// Status page of the on-prem server: recorder status (from `gripstream record --status-file`)
// and, for admins, the audit log of writes.
"use strict";

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

async function api(path) {
  const r = await fetch(path, { headers: { Accept: "application/json" } });
  if (r.status === 401) {
    location.href = `/auth/login?next=${encodeURIComponent(location.pathname)}`;
    throw new Error("signed out");
  }
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}

function table(id, head, rows, empty) {
  const t = $(id);
  t.replaceChildren();
  const tr = el("tr");
  for (const h of head) tr.append(el("th", null, h));
  t.append(tr);
  for (const r of rows) {
    const row = el("tr");
    for (const c of r) row.append(el("td", null, c == null ? "" : String(c)));
    t.append(row);
  }
  if (!rows.length) {
    const row = el("tr");
    const td = el("td", "muted", empty);
    td.colSpan = head.length;
    row.append(td);
    t.append(row);
  }
}

async function loadRecordings() {
  let recs;
  try {
    recs = await api("/api/recordings");
  } catch (e) {
    $("rec-meta").textContent = e.message;
    return;
  }
  $("rec-meta").textContent = `${recs.length} recorder${recs.length === 1 ? "" : "s"}`;
  table("rec-table", ["Recorder", "Dataset", "State", "Episode", "Duration", "Packed", "Pending", "Updated"],
    recs.map((r) => {
      const s = r.status || {};
      const state = r.error ? r.error : (r.stale ? "no update" : (s.recording ? "recording" : "idle"));
      return [r.name, r.dataset || "", state, s.episode ?? "", s.duration_s != null ? `${s.duration_s.toFixed(1)} s` : "",
        s.packed ?? "", s.pending ?? "", r.age_s != null ? `${r.age_s} s ago` : ""];
    }), "No recorders you can see.");
}

async function loadAudit() {
  const q = new URLSearchParams({ limit: "300" });
  if ($("audit-ds").value) q.set("dataset", $("audit-ds").value);
  if ($("audit-user").value.trim()) q.set("user", $("audit-user").value.trim().toLowerCase());
  let rows;
  try {
    rows = await api(`/api/audit?${q}`);
  } catch (e) {
    table("audit-table", ["Error"], [[e.message]], "");
    return;
  }
  table("audit-table", ["Time (UTC)", "User", "Role", "Action", "Dataset", "Episode", "Outcome", "Status"],
    rows.map((r) => [r.ts, r.user || "", r.role || "", r.action || r.path || "", r.dataset || "",
      r.episode ?? "", r.outcome, r.status ?? ""]), "No writes yet.");
}

async function init() {
  const me = await api("/api/me");
  if (!me.user) {
    location.href = "/auth/login?next=/status";
    return;
  }
  $("who").textContent = `${me.user.display} (${me.user.name})`;
  $("catalog-link").hidden = !me.catalog;
  const adminOf = Object.entries(me.roles || {}).filter(([, r]) => r === "admin").map(([d]) => d);
  if (me.global_admin || adminOf.length) {
    $("audit-card").hidden = false;
    if (me.global_admin) $("audit-ds").options[0].textContent = "All datasets and sign-ins";
    for (const d of adminOf) {
      const o = el("option", null, d);
      o.value = d;
      $("audit-ds").append(o);
    }
    $("audit-ds").addEventListener("change", loadAudit);
    $("audit-user").addEventListener("change", loadAudit);
    $("audit-refresh").addEventListener("click", loadAudit);
    loadAudit();
  }
  loadRecordings();
  setInterval(loadRecordings, 2000);
}

init();
