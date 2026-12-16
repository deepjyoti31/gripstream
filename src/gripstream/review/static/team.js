// Team mode of the review dashboard (`gripstream review --team STATE_DIR`): login, review
// queues, other reviewers' ratings, final ratings, and the admin views of agreement, queues
// and accounts. app.js calls the Team hooks below; outside team mode they do nothing.
// This file loads before app.js and uses its helpers ($, el, api, S, ...) only when called.
"use strict";

const JSON_HEADERS = { "Content-Type": "application/json" };

function dsURL() {
  return `/api/datasets/${encodeURIComponent(S.ds.id)}`;
}

function pct(v) {
  return v == null ? "n/a" : `${Math.round(v * 100)}%`;
}

function finalRating(t) {
  if (!t || !t.final) return null;
  return typeof t.final === "object" ? t.final.rating : t.final;
}

function gridTable(id, head, rows, empty) {
  const table = $(id);
  table.replaceChildren();
  const tr = el("tr");
  for (const h of head) tr.append(el("th", null, h));
  table.append(tr);
  for (const r of rows) {
    const row = el("tr");
    for (const c of r) {
      const td = el("td");
      if (c instanceof Node) td.append(c);
      else td.textContent = c == null ? "" : String(c);
      row.append(td);
    }
    table.append(row);
  }
  if (!rows.length) {
    const row = el("tr");
    const td = el("td", "muted", empty || "Nothing yet.");
    td.colSpan = head.length;
    row.append(td);
    table.append(row);
  }
}

const Team = {
  on: false,
  me: null, // {name, display, role}
  blind: true,
  minVotes: 1,
  queues: [],
  queue: null, // id of the selected queue
  queueSet: null, // positions of the selected queue, for the list filter
  skip: new Set(), // queue episodes skipped this session
  fromQueue: null, // position the queue handed out last (auto-next applies to it)
  names: {}, // user name -> display name (admins only know everyone's)
  loginWaiters: [],
  bound: false,

  sso: false, // on-prem server: OIDC sign-in, one role per dataset
  roles: {}, // dataset id -> role (sso)
  globalAdmin: false,

  get admin() {
    return !!(this.me && this.me.role === "admin");
  },

  get canEdit() {
    return !!(this.me && (this.me.role === "admin" || (this.sso && this.me.role === "editor")));
  },

  get canReview() {
    return !!(this.me && (!this.sso || this.me.role !== "viewer"));
  },

  displayName(name) {
    if (this.me && name === this.me.name) return "you";
    return this.names[name] || name;
  },

  // -- login --------------------------------------------------------------------------------

  // Resolves once someone is logged in, at once outside team mode.
  async start() {
    let me;
    try {
      me = await fetch("/api/me").then((r) => r.json());
    } catch {
      return;
    }
    if (!me || !me.team) return;
    this.on = true;
    if (me.sso) {
      if (!me.user) {
        location.href = `/auth/login?next=${encodeURIComponent(location.pathname)}`;
        await new Promise(() => {}); // the page is leaving
      }
      this.sso = true;
      this.roles = me.roles || {};
      this.globalAdmin = !!me.global_admin;
      $("status-link").hidden = !(me.recordings || me.global_admin || Object.values(this.roles).includes("admin"));
      $("password-form").querySelectorAll(".pw").forEach((n) => { n.hidden = true; });
      for (const b of $("team-dialog").querySelectorAll('.tab[data-tab="users"]')) b.hidden = !this.globalAdmin;
      $("user-form").hidden = true;
    }
    this.blind = me.blind;
    this.minVotes = me.min_votes;
    this.bind();
    if (me.user) this.setMe(me.user);
    else await this.askLogin();
  },

  askLogin(message) {
    $("login").hidden = false;
    $("login-error").textContent = message || "";
    $("login-password").value = "";
    if (!$("login-name").value) $("login-name").focus();
    else $("login-password").focus();
    return new Promise((resolve) => this.loginWaiters.push(resolve));
  },

  async submitLogin(e) {
    e.preventDefault();
    const name = $("login-name").value.trim().toLowerCase();
    const password = $("login-password").value;
    $("login-error").textContent = "";
    try {
      const me = await api("/api/login", {
        method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ name, password }),
      });
      $("login-password").value = "";
      const switched = this.me && this.me.name !== me.user.name;
      if (switched) {
        location.reload(); // another person on this browser: start from a clean state
        return;
      }
      $("login").hidden = true;
      this.setMe(me.user);
      const waiters = this.loginWaiters.splice(0);
      for (const w of waiters) w();
      if (S.ann && $("save-state").classList.contains("error")) save(); // retry a lost save
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-password").select();
    }
  },

  // An API call answered 401: the session ended (expired, logged out elsewhere, disabled).
  expired() {
    if (this.sso) {
      location.href = `/auth/login?next=${encodeURIComponent(location.pathname)}`;
      return;
    }
    if (!this.on || !$("login").hidden) return;
    if (this.me) $("login-name").value = this.me.name;
    this.askLogin("Your session ended. Log in again to keep reviewing.");
  },

  setMe(user) {
    this.me = user;
    this.names[user.name] = user.display;
    $("team-bar").hidden = false;
    const shown = this.sso ? (user.role !== "none" ? ` (${user.role})` : "") : (user.role === "admin" ? " (admin)" : "");
    $("me-btn").textContent = `${user.display}${shown}`;
    $("team-btn").hidden = !this.admin;
    $("f-team").hidden = false;
    $("score-train").hidden = !this.admin; // only admins retrain the shared score
    if (this.admin) this.loadNames();
  },

  async loadNames() {
    try {
      const users = await api("/api/users");
      for (const u of users) this.names[u.name] = u.display;
      this.users = users;
    } catch {
      /* the names are cosmetic */
    }
  },

  async logout() {
    if (this.sso) {
      const r = await fetch("/auth/logout", { method: "POST", headers: JSON_HEADERS, body: "{}" }).then((x) => x.json()).catch(() => ({}));
      location.href = r.redirect || "/";
      return;
    }
    await fetch("/api/logout", { method: "POST", headers: JSON_HEADERS, body: "{}" }).catch(() => {});
    location.reload();
  },

  async changePassword(e) {
    e.preventDefault();
    const msg = $("pw-msg");
    msg.className = "small";
    if ($("pw-new").value !== $("pw-new2").value) {
      msg.textContent = "The new passwords differ.";
      msg.classList.add("error-text");
      return;
    }
    try {
      await api("/api/me/password", {
        method: "PUT", headers: JSON_HEADERS,
        body: JSON.stringify({ old: $("pw-old").value, new: $("pw-new").value }),
      });
      for (const id of ["pw-old", "pw-new", "pw-new2"]) $(id).value = "";
      msg.textContent = "Password changed. Your other sessions are logged out.";
    } catch (err) {
      msg.textContent = err.message;
      msg.classList.add("error-text");
    }
  },

  // -- queues -------------------------------------------------------------------------------

  async datasetOpened() {
    if (!this.on) return;
    if (this.sso) this.setMe({ ...this.me, role: this.roles[S.ds.id] || "viewer" });
    const saved = sessionStorage.getItem(`gs-queue:${S.ds.id}`) || this.queue;
    this.queue = saved;
    await this.loadQueues();
  },

  async loadQueues() {
    if (!this.on || !S.ds) return;
    try {
      this.queues = await api(`${dsURL()}/queues`);
    } catch {
      this.queues = [];
    }
    const sel = $("queue");
    const cur = this.queue;
    const none = el("option", null, this.queues.length ? "No queue" : "No queues yet");
    none.value = "";
    sel.replaceChildren(none);
    for (const q of this.queues) {
      if (q.closed && q.id !== cur) continue;
      const o = el("option", null, `${q.name}${q.closed ? " (closed)" : ""}`);
      o.value = q.id;
      sel.append(o);
    }
    sel.disabled = sel.options.length === 1;
    this.selectQueue(this.queues.some((q) => q.id === cur) ? cur : "", false);
  },

  selectQueue(id, apply = true) {
    this.queue = id || null;
    if (S.ds) {
      if (id) sessionStorage.setItem(`gs-queue:${S.ds.id}`, id);
      else sessionStorage.removeItem(`gs-queue:${S.ds.id}`);
    }
    $("queue").value = id || "";
    const q = this.queues.find((x) => x.id === id);
    this.queueSet = q ? new Set(q.episodes) : null;
    this.skip = new Set();
    for (const k of ["queue-next", "queue-skip", "queue-auto-label"]) $(k).hidden = !q;
    this.showProgress(q ? q.progress : null);
    if (apply) applyFilters();
  },

  showProgress(p, extra) {
    const box = $("queue-progress");
    if (!p) {
      box.textContent = "";
      return;
    }
    box.textContent = `${p.left_for_me} left for you · ${p.done_episodes}/${p.episodes} done` +
      `${extra ? ` · ${extra}` : ""}`;
    box.title = [`You rated ${p.mine} of ${p.episodes}; ${p.reviews_done} of ${p.reviews_needed} ratings done`,
      ...Object.entries(p.by_reviewer || {}).map(([u, n]) => `${this.displayName(u)}: ${n}`)].join("\n");
  },

  async next(skipCurrent) {
    if (!this.queue || !S.ds) return;
    await flushSave();
    if (skipCurrent && S.pos !== null) this.skip.add(S.pos);
    try {
      const r = await api(`${dsURL()}/queues/${encodeURIComponent(this.queue)}/next`, {
        method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ skip: [...this.skip] }),
      });
      const q = this.queues.find((x) => x.id === this.queue);
      if (q) q.progress = r.progress;
      if (r.pos === null) {
        this.fromQueue = null;
        const why = r.closed ? "the queue is closed" : this.skip.size ? "only skipped episodes are left" : "nothing left for you";
        this.showProgress(r.progress, why);
        return;
      }
      this.showProgress(r.progress);
      this.fromQueue = r.pos;
      await openEpisode(r.pos);
    } catch (err) {
      $("queue-progress").textContent = `Queue: ${err.message}`;
    }
  },

  // -- episode list and episode view hooks ---------------------------------------------------

  matches(e) {
    if (!this.on) return true;
    if (this.queueSet && !this.queueSet.has(e.pos)) return false;
    const f = $("f-team").value;
    if (!f) return true;
    const t = e.team || { hidden: true, n: 0 };
    if (f === "needs-me") return !e.annotation.rating && t.n > 0;
    if (t.hidden) return false; // blind: the others' ratings are unknown until you rate
    if (f === "disputed") return !!t.disputed;
    if (f === "good" || f === "bad") return t.rating === f;
    if (f === "open") return !t.rating;
    if (f === "final") return !!finalRating(t);
    return true;
  },

  badges(e, box) {
    const t = this.on && e.team;
    if (!t) return;
    if (t.hidden) {
      if (!t.n) return;
      const b = el("span", "badge team", `${t.n} rated`);
      b.title = "Other reviewers rated this episode. Rate it to see their ratings.";
      box.prepend(b);
      return;
    }
    const fin = finalRating(t);
    if (!t.n && !fin) return;
    const cls = t.rating === "good" ? "pass" : t.rating === "bad" ? "fail" : "warn";
    const b = el("span", `badge team ${cls}`, fin ? `final ${fin}` : `${t.votes.good}:${t.votes.bad}`);
    b.title = `Team: ${t.votes.good} good, ${t.votes.bad} bad. Consensus: ${t.rating || "none"} (${t.source}).`;
    box.prepend(b);
  },

  afterSave(pos, saved) {
    if (!this.on || !saved.team) return;
    S.episodes[pos].team = saved.team;
    if (S.pos === pos && S.ep) {
      S.ep.team = saved.team;
      this.renderEpisode();
    }
    if (this.queue && pos === this.fromQueue && saved.rating && $("queue-auto").checked) {
      this.fromQueue = null;
      this.next(false);
    } else if (this.queueSet && this.queueSet.has(pos)) {
      this.refreshProgress();
    }
  },

  async refreshProgress() {
    const id = this.queue;
    try {
      const qs = await api(`${dsURL()}/queues`);
      const q = qs.find((x) => x.id === id);
      if (q && this.queue === id) this.showProgress(q.progress);
    } catch {
      /* progress is cosmetic */
    }
  },

  renderEpisode() {
    const card = $("team-card");
    if (!this.on || !S.ep) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    const t = S.ep.team || { hidden: true, n: 0 };
    const row = S.episodes[S.ep.pos];
    if (row && JSON.stringify(row.team) !== JSON.stringify(t)) {
      row.team = t; // the list was loaded earlier: show what others did since
      updateListItem(S.ep.pos);
    }
    const st = $("team-status");
    const ul = $("team-reviews");
    ul.replaceChildren();
    if (t.hidden) {
      st.textContent = "";
      st.className = "status";
      $("team-votes").textContent = t.n
        ? `${t.n} rating${t.n === 1 ? "" : "s"} by others, hidden until you rate this episode.`
        : "Nobody has rated this episode yet.";
    } else {
      const v = t.votes;
      const fin = finalRating(t);
      st.textContent = t.rating ? `${t.rating}${t.source === "final" ? " (final)" : ""}` : t.source === "tie" ? "tie" : "open";
      st.className = `status ${t.rating === "good" ? "pass" : t.rating === "bad" ? "fail" : "warn"}`;
      st.title = t.source === "final" ? "An admin set the final rating" :
        t.source === "majority" ? "Majority of the ratings" :
        t.source === "tie" ? "As many good as bad ratings: no consensus" : `Needs ${this.minVotes} ratings`;
      const need = !fin && t.n < this.minVotes ? ` · consensus after ${this.minVotes} ratings` : "";
      $("team-votes").textContent = `${v.good} good · ${v.bad} bad${t.disputed ? " · disputed" : ""}${need}`;
      for (const r of t.reviews || []) {
        const li = el("li", r.rating === "good" ? "pass" : r.rating === "bad" ? "fail" : "");
        li.append(el("div", "check", `${this.displayName(r.reviewer)}: ${r.rating || "no rating"}`));
        const bits = [];
        if (r.tags && r.tags.length) bits.push(r.tags.join(", "));
        if (r.notes) bits.push(r.notes);
        if (bits.length) li.append(el("div", "msg", bits.join(" · ")));
        if (r.marks && r.marks.length) {
          const row = el("div", "mark-row");
          for (const m of r.marks) {
            const b = el("button", "ghost small-btn", `${fmtTime(m.t - S.t0)}${m.label ? ` ${m.label}` : ""}`);
            b.title = "Jump to this mark";
            b.addEventListener("click", () => { setPlaying(false); seek(m.t); });
            row.append(b);
          }
          li.append(row);
        }
        ul.append(li);
      }
      if (t.final && typeof t.final === "object") {
        const f = t.final;
        const li = el("li", "info");
        li.append(el("div", "check", `Final by ${this.displayName(f.by)}: ${f.rating || "no rating"}`));
        if (f.note) li.append(el("div", "msg", f.note));
        ul.append(li);
      }
      if (!ul.children.length) ul.append(el("li", "muted small", "No reviews by others yet."));
    }
    $("team-final").hidden = !this.admin;
    if (this.admin) {
      const fin = finalRating(t);
      $("final-good").classList.toggle("on", fin === "good");
      $("final-bad").classList.toggle("on", fin === "bad");
      const note = t.final && typeof t.final === "object" ? t.final.note || "" : "";
      if (document.activeElement !== $("final-note")) $("final-note").value = note;
    }
  },

  async saveFinal(rating) {
    if (!S.ep) return;
    const pos = S.pos;
    const note = rating === null ? "" : $("final-note").value.trim();
    try {
      const detail = await api(`${epURL(pos)}/final`, {
        method: "PUT", headers: JSON_HEADERS, body: JSON.stringify({ rating, note }),
      });
      S.episodes[pos].team = detail;
      if (S.pos === pos) {
        S.ep.team = detail;
        if (rating === null) $("final-note").value = "";
        this.renderEpisode();
      }
      updateListItem(pos);
    } catch (err) {
      $("team-votes").textContent = `Final rating not saved: ${err.message}`;
    }
  },

  // -- admin dialog -------------------------------------------------------------------------

  async openTeam(tab) {
    this.showTab(tab || this.tab || "agreement");
    $("team-dialog").showModal();
  },

  showTab(tab) {
    this.tab = tab;
    for (const b of $("team-dialog").querySelectorAll(".tab")) b.classList.toggle("on", b.dataset.tab === tab);
    for (const s of $("team-dialog").querySelectorAll("[data-pane]")) s.hidden = s.dataset.pane !== tab;
    if (tab === "agreement") this.showAgreement();
    else if (tab === "queues") this.showQueues();
    else this.showUsers();
  },

  async showAgreement() {
    let a;
    try {
      a = await api(`${dsURL()}/agreement`);
    } catch (err) {
      $("agr-summary").textContent = `Could not load: ${err.message}`;
      return;
    }
    Object.assign(this.names, a.names || {});
    const stat = (label, value, title) => {
      const d = el("div", "stat");
      d.append(el("div", "v", String(value)), el("div", "small muted", label));
      if (title) d.title = title;
      return d;
    };
    $("agr-summary").replaceChildren(
      stat("Krippendorff's alpha", a.alpha == null ? "n/a" : a.alpha.toFixed(2),
        "Agreement beyond chance over all reviewers: 1 is perfect, 0 is chance. Above 0.8 is reliable; 0.67 to 0.8 is tentative."),
      stat("Pairwise agreement", pct(a.pairwise_agreement), "Share of reviewer pairs on the same episode who gave the same rating"),
      stat("Episodes rated", a.episodes_rated),
      stat("Rated by 2 or more", a.episodes_multi),
      stat("Disputed", a.disputed.length, "Rated both good and bad"),
    );
    gridTable("agr-people", ["Reviewer", "Rated", "Good", "Bad", "Agrees with the others"],
      a.people.map((p) => [this.displayName(p.reviewer), p.rated, p.good, p.bad,
        p.agrees_with_others == null ? "n/a" : `${pct(p.agrees_with_others)} of ${p.compared}`]),
      "No ratings yet.");
    gridTable("agr-pairs", ["Reviewers", "Shared episodes", "Agreement", "Cohen's kappa"],
      a.pairs.filter((p) => p.episodes).map((p) => [
        `${this.displayName(p.a)} and ${this.displayName(p.b)}`, p.episodes, pct(p.agreement),
        p.kappa == null ? "n/a" : p.kappa.toFixed(2)]),
      "No episode has two ratings yet.");
    const box = $("agr-disputed");
    box.replaceChildren();
    for (const pos of a.disputed) {
      const e = S.episodes[pos];
      const b = el("button", "ghost small-btn", `Episode ${e ? e.index : pos}`);
      b.addEventListener("click", () => { $("team-dialog").close(); openEpisode(pos); });
      box.append(b);
    }
    if (!a.disputed.length) box.append(el("span", "muted small", "None."));
  },

  async showQueues() {
    await this.loadQueues();
    if (!this.users) await this.loadNames();
    const rows = this.queues.map((q) => {
      const p = q.progress;
      const by = Object.entries(p.by_reviewer).map(([u, n]) => `${this.displayName(u)} ${n}`).join(", ");
      const act = el("button", "ghost small-btn", q.closed ? "Reopen" : "Close");
      act.addEventListener("click", async () => {
        await api(`${dsURL()}/queues/${encodeURIComponent(q.id)}/close`, {
          method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ closed: !q.closed }),
        });
        this.showQueues();
      });
      return [q.name, q.episodes.length, q.reviews_per_episode,
        q.assignees ? q.assignees.map((u) => this.displayName(u)).join(", ") : "everyone",
        `${p.reviews_done} of ${p.reviews_needed}`, by || "none", q.closed ? "closed" : "open", act];
    });
    gridTable("queue-table", ["Queue", "Episodes", "Ratings each", "Assigned to", "Ratings done", "By reviewer", "Status", ""],
      rows, "No queues yet. Create one below.");
    const box = $("q-assignees");
    box.replaceChildren();
    for (const u of this.users || []) {
      if (u.disabled) continue;
      const lab = el("label", "chip");
      const cb = el("input");
      cb.type = "checkbox";
      cb.value = u.name;
      lab.append(cb, document.createTextNode(` ${u.display}`));
      box.append(lab);
    }
  },

  async createQueue(e) {
    e.preventDefault();
    const msg = $("q-msg");
    msg.className = "small";
    const source = $("q-source").value;
    const pick = {
      list: () => true, // filled from the current list below
      unrated: (x) => !(x.team && (x.team.n || finalRating(x.team))),
      flagged: (x) => !!(x.quality && (x.quality.status === "fail" || x.quality.status === "warn")),
      disputed: (x) => !!(x.team && x.team.disputed && !finalRating(x.team)),
      all: () => true,
    }[source];
    let eps = source === "list" ? [...S.filtered] : S.episodes.filter(pick).map((x) => x.pos);
    if (!eps.length) {
      msg.textContent = "No episodes match.";
      msg.classList.add("error-text");
      return;
    }
    const n = Number($("q-sample").value);
    if (n > 0 && n < eps.length) {
      for (let i = eps.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [eps[i], eps[j]] = [eps[j], eps[i]];
      }
      eps = eps.slice(0, n).sort((a, b) => a - b);
    }
    const assignees = [...$("q-assignees").querySelectorAll("input:checked")].map((c) => c.value);
    try {
      const q = await api(`${dsURL()}/queues`, {
        method: "POST", headers: JSON_HEADERS,
        body: JSON.stringify({
          name: $("q-name").value, episodes: eps,
          reviews_per_episode: Number($("q-k").value) || 1, assignees: assignees.length ? assignees : null,
        }),
      });
      msg.textContent = `Created "${q.name}" with ${q.episodes.length} episodes.`;
      $("q-name").value = "";
      this.showQueues();
    } catch (err) {
      msg.textContent = err.message;
      msg.classList.add("error-text");
    }
  },

  async showUsers() {
    let users;
    try {
      users = await api("/api/users");
    } catch (err) {
      $("u-msg").textContent = err.message;
      return;
    }
    this.users = users;
    for (const u of users) this.names[u.name] = u.display;
    if (this.sso) { // accounts and groups live in the identity provider: read only here
      $("u-msg").textContent = "People who signed in. Roles come from the server config and identity provider groups.";
      gridTable("user-table", ["User", "Name shown", "Groups", "Roles", "Last sign-in", "Reviews"], users.map((u) => [
        u.name, u.display, (u.groups || []).join(", "),
        Object.entries(u.roles || {}).map(([d, r]) => `${d}: ${r}`).join(", ") || "none",
        u.last_login || "", u.reviews,
      ]));
      return;
    }
    const msg = $("u-msg");
    const put = async (name, body) => {
      msg.className = "small";
      try {
        await api(`/api/users/${encodeURIComponent(name)}`, { method: "PUT", headers: JSON_HEADERS, body: JSON.stringify(body) });
        msg.textContent = `Saved ${name}.`;
      } catch (err) {
        msg.textContent = err.message;
        msg.classList.add("error-text");
      }
      this.showUsers();
    };
    gridTable("user-table", ["User", "Name shown", "Role", "Reviews", "Status", "Reset password"], users.map((u) => {
      const role = el("select");
      for (const r of ["reviewer", "admin"]) {
        const o = el("option", null, r);
        o.value = r;
        role.append(o);
      }
      role.value = u.role;
      role.addEventListener("change", () => put(u.name, { role: role.value }));
      const status = el("button", "ghost small-btn", u.disabled ? "Enable" : "Disable");
      status.title = u.disabled ? "Let this account log in again" : "Log this account out and block it";
      status.addEventListener("click", () => put(u.name, { disabled: !u.disabled }));
      const reset = el("span", "row");
      const pw = el("input");
      pw.type = "password";
      pw.placeholder = "new password";
      pw.autocomplete = "new-password";
      const set = el("button", "ghost small-btn", "Set");
      set.addEventListener("click", () => { if (pw.value) put(u.name, { password: pw.value }); });
      reset.append(pw, set);
      const st = el("span", null, u.disabled ? "disabled " : "active ");
      st.append(status);
      return [u.name, u.display, role, u.reviews, st, reset];
    }));
  },

  async addUser(e) {
    e.preventDefault();
    const msg = $("u-msg");
    msg.className = "small";
    try {
      const u = await api("/api/users", {
        method: "POST", headers: JSON_HEADERS,
        body: JSON.stringify({
          name: $("u-name").value, display: $("u-display").value,
          password: $("u-password").value, role: $("u-role").value,
        }),
      });
      msg.textContent = `Added ${u.name}.`;
      for (const id of ["u-name", "u-display", "u-password"]) $(id).value = "";
      this.showUsers();
    } catch (err) {
      msg.textContent = err.message;
      msg.classList.add("error-text");
    }
  },

  // -- wiring -------------------------------------------------------------------------------

  bind() {
    if (this.bound) return;
    this.bound = true;
    $("login-form").addEventListener("submit", (e) => this.submitLogin(e));
    $("queue").addEventListener("change", (e) => {
      this.selectQueue(e.target.value);
      if (e.target.value) this.next(false);
    });
    $("queue-next").addEventListener("click", () => this.next(false));
    $("queue-skip").addEventListener("click", () => this.next(true));
    $("queue-auto").checked = localStorage.getItem("gs-queue-auto") === "1";
    $("queue-auto").addEventListener("change", (e) => localStorage.setItem("gs-queue-auto", e.target.checked ? "1" : "0"));
    $("team-btn").addEventListener("click", () => this.openTeam());
    $("me-btn").addEventListener("click", () => {
      $("me-title").textContent = `${this.me.display} (${this.me.name}, ${this.me.role})`;
      $("pw-msg").textContent = "";
      $("me-dialog").showModal();
    });
    $("password-form").addEventListener("submit", (e) => this.changePassword(e));
    $("logout").addEventListener("click", () => this.logout());
    for (const b of document.querySelectorAll("dialog [data-close]")) {
      b.addEventListener("click", () => b.closest("dialog").close());
    }
    for (const b of $("team-dialog").querySelectorAll(".tab")) b.addEventListener("click", () => this.showTab(b.dataset.tab));
    $("queue-form").addEventListener("submit", (e) => this.createQueue(e));
    $("user-form").addEventListener("submit", (e) => this.addUser(e));
    $("f-team").addEventListener("change", () => applyFilters());
    $("final-good").addEventListener("click", () => this.saveFinal(finalRating(S.ep && S.ep.team) === "good" ? null : "good"));
    $("final-bad").addEventListener("click", () => this.saveFinal(finalRating(S.ep && S.ep.team) === "bad" ? null : "bad"));
    $("final-clear").addEventListener("click", () => this.saveFinal(null));
    $("final-note").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        this.saveFinal(finalRating(S.ep && S.ep.team));
        e.target.blur();
      }
    });
  },
};
