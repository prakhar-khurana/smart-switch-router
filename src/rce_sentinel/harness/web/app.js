import { $, el, markdown, diffView, counts } from "./dom.js";

const hash = new URLSearchParams(location.hash.slice(1));
if (hash.get("t")) sessionStorage.setItem("token", hash.get("t"));
const token = sessionStorage.getItem("token") || "";

const app = { state: null, sid: null, stream: null, seq: 0, busy: false, steps: [], cards: new Map(),
  who: "", mode: "", live: null, max: 0, cost: 0, ended: "" };
const feed = $("feed");
const n = (x) => Math.round(x).toLocaleString("en-US");
const usd = (x) => (x === 0 ? "$0" : x < 0.01 ? `$${x.toFixed(4)}` : `$${x.toFixed(2)}`);
const ms = (x) => (x < 0.1 ? "under 0.1 ms" : `${x.toFixed(1)} ms`);
const short = (id) => id.split("/").pop();
const family = (id) => app.state?.models.find((m) => m.id === id)?.family || "";

async function api(path, body) {
  const res = await fetch(`/api/${path}`, {
    method: body ? "POST" : "GET",
    headers: { "X-Harness-Token": token, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function problem(text) {
  add(el("div", { class: "problem", role: "alert" }, text));
}

// --- feed -----------------------------------------------------------------------------
function add(node) {
  const log = $("log");
  const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 90;
  feed.querySelector(".empty")?.remove();
  const work = $("working");
  if (work) feed.insertBefore(node, work.parentNode); else feed.append(node);
  if (stick) log.scrollTop = log.scrollHeight;
  return node;
}

function follow(change) {
  const log = $("log");
  const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 90;
  change();
  if (stick) log.scrollTop = log.scrollHeight;
}

const rail = (...kids) => el("div", { class: "on-rail", data: { family: app.who } }, ...kids);

function working(text) {
  $("working")?.parentNode.remove();
  if (!text) return;
  add(rail(el("div", { id: "working" }, el("i"), text)));
}

function reads(v) {
  if (v.mode === "full") return `the whole conversation, ${n(v.tokens)} tokens`;
  return `a signed pack of the older part plus recent messages, ${n(v.tokens)} tokens`;
}

const what = {
  read_file: (a) => ["Read ", el("code", {}, a.path)],
  list_files: (a) => ["List files ", a.glob && el("code", {}, a.glob)],
  search: (a) => ["Search ", el("code", {}, a.pattern)],
  write_file: (a) => ["Write ", el("code", {}, a.path)],
  edit_file: (a) => ["Edit ", el("code", {}, a.path)],
  bash: (a) => ["Run ", el("code", {}, a.command)],
  note: (a) => [`Note ${a.kind || ""}: ${a.text || ""}`],
  recall: (a) => ["Recall ", el("code", {}, a.id || a.query || "")],
};

function card(call) {
  const state = el("span", { class: "state" }, "running");
  const body = el("div", { class: "body" });
  const label = (what[call.name] || (() => [call.name || "Unreadable tool call"]))(call.args || {});
  const box = el("details", { class: "card" },
    el("summary", {}, el("span", { class: "what" }, ...label.filter(Boolean)), state), body);
  app.cards.set(call.id, { box, state, body, call });
  add(rail(box));
}

const on = {
  settings(ev) {
    $("model").value = ev.model;
    $("approve").value = ev.approve;
  },
  user(ev) {
    app.ended = "";
    setBusy(true);   // the log is the truth; "live" corrects this after a replay
    if ($("title").textContent === "New session") {
      $("title").textContent = ev.text.slice(0, 80);
      const row = app.state.sessions.find((s) => s.id === app.sid);
      if (row) { row.title = ev.text.slice(0, 80); list(); }
    }
    const box = el("div", { class: "user", data: { seq: ev.seq } }, el("div", { class: "said" }, ev.text));
    box.append(el("button", { class: "btn quiet rewind", type: "button", title: "Go back to just before this message",
      onclick: () => rewind(ev, box) }, "Rewind"));
    add(box);
  },
  rewind(ev) {
    const from = [...feed.querySelectorAll(".user")].find((x) => Number(x.dataset.seq) >= ev.to);
    while (from?.nextSibling) from.nextSibling.remove();
    from?.remove();
    on.reset();
    app.steps = app.steps.filter((s) => s.seq < ev.to);
    const last = app.steps.at(-1);
    Object.assign(app, { model: last?.model || "", mode: last?.mode || "", who: last?.family || "", ended: "", cost: ev.cost });
    spend();
    if (!feed.querySelector(".user")) $("title").textContent = "New session";
    add(el("div", { class: "rewound" }, ["Rewound.",
      ev.files === null ? "Files were left as they are." : ev.files.length ? `Restored ${ev.files.join(", ")}.` : "No files needed restoring.",
      ev.commands ? `${ran(ev.commands)} were not undone.` : ""].filter(Boolean).join(" ")));
    context();
    changes();
  },
  step(ev) {
    if (!app.busy) setBusy(true);
    app.steps.push(ev);
    const packed = ev.mode === "packed" && app.mode === "full" && !ev.switched_from;
    if (ev.model !== app.model || packed) {
      app.who = ev.family;
      add(el("div", { class: "splice", data: { family: ev.family } },
        el("b", {}, short(ev.model)),
        ev.switched_from ? ` takes over from ${short(ev.switched_from)}` : "",
        ev.switched_from || packed ? el("div", { class: "meta num" }, `Reads ${reads(ev)}. Context ready in ${ms(ev.ms)}.`) : "",
        ev.reason === "chosen by you" ? "" : el("div", { class: "meta" }, ev.reason)));
    }
    app.model = ev.model;
    app.mode = ev.mode;
    working(`${short(ev.model)} is working`);
    context();
  },
  delta(ev) {
    follow(() => {
      if (!app.live) app.live = add(rail(el("div", { class: "live" })));
      app.live.firstChild.append(ev.text);
    });
  },
  reset() {
    app.live?.remove();
    app.live = null;
  },
  assistant(ev) {
    on.reset();
    app.who = ev.family;
    app.cost += ev.cost || 0;
    spend();
    const step = app.steps.at(-1);
    if (step) step.reply = ev;
    if (ev.text) {
      const facts = [ev.ttft_ms && `first words after ${(ev.ttft_ms / 1000).toFixed(1)} s`,
        ev.tokens_in && `${n(ev.tokens_in)} in${ev.cached ? ` (${n(ev.cached)} cached)` : ""}, ${n(ev.tokens_out)} out`,
        ev.cost > 0 && usd(ev.cost), ev.stop === "length" && "cut at the output limit",
        ev.stop === "refusal" && "declined by the model", ev.stop === "stopped" && "stopped"];
      add(rail(markdown(ev.text), el("div", { class: "meta num" }, facts.filter(Boolean).join(" · "))));
    }
    (ev.calls || []).forEach(card);
    context();
  },
  ask(ev) {
    const c = app.cards.get(ev.call_id);
    if (!c) return;
    working("");
    c.box.classList.add("waiting");
    c.box.open = true;
    c.state.textContent = "needs your approval";
    const reason = el("input", { placeholder: "Reason, if you decline", "aria-label": "Reason, if you decline" });
    const reply = (ok, remember) => () => api(`sessions/${app.sid}/answer`,
      { call_id: ev.call_id, ok, remember, reason: reason.value }).catch((e) => problem(e.message));
    const verb = { write: "Apply change", exec: "Run command", secret: "Allow access" }[ev.risk];
    c.body.replaceChildren(
      ev.risk === "secret" ? el("p", {}, "This file may hold secrets. Its content would be sent to the model.") : "",
      ev.diff ? diffView(ev.diff) : el("pre", {}, ev.args.command || ev.args.path),
      el("div", { class: "ask" },
        el("button", { class: "btn main", type: "button", onclick: reply(true, false) }, verb),
        ev.risk === "exec" && el("button", { class: "btn", type: "button", onclick: reply(true, true) },
          "Run, and stop asking for this command"),
        el("button", { class: "btn", type: "button", onclick: reply(false, false) }, "Decline"), reason));
    c.box.scrollIntoView({ block: "nearest" });
  },
  answer(ev) {
    const c = app.cards.get(ev.call_id);
    if (!c) return;
    c.box.classList.remove("waiting");
    c.body.querySelector(".ask")?.remove();
    c.state.textContent = ev.ok ? "running" : "declined";
    if (app.busy) working(`${short(app.model)} is working`);
  },
  tool(ev) {
    const c = app.cards.get(ev.call_id);
    if (!c) return;
    c.box.open = false;
    c.box.classList.toggle("failed", !ev.ok);
    if (ev.diff) {
      const [plus, minus] = counts(ev.diff);
      c.state.replaceChildren(el("span", { class: "plus" }, `+${plus}`), " ", el("span", { class: "minus" }, `−${minus}`));
    } else {
      const code = ev.text.match(/\[(exit code \d+|stopped [^\]]+)\]\s*$/);
      c.state.textContent = ev.name === "bash" && code ? code[1] : ev.ok ? "done" : "failed";
    }
    c.body.replaceChildren(ev.diff ? diffView(ev.diff) : el("pre", {}, ev.text));
    if (ev.diff) changes();
  },
  error(ev) {
    on.reset();
    problem(ev.model ? `${short(ev.model)}: ${ev.text}` : ev.text);
  },
  done(ev) {
    app.ended = ev.reason;
    setBusy(false);
    context();
    refresh();
  },
  live(ev) {
    setBusy(ev.busy);
    if (!ev.busy) {
      on.reset();
      for (const c of app.cards.values()) c.body.querySelector(".ask")?.remove();
    }
    context();
    changes();
    $("log").scrollTop = $("log").scrollHeight;
  },
  warming(ev) { $("next").textContent = `${short(ev.model)} is reading the conversation while you type`; },
  warmed(ev) {
    if (ev.ms !== null) $("next").textContent = `${short(ev.model)} has read the conversation (${(ev.ms / 1000).toFixed(1)} s) and is ready`;
    else context();
  },
};

// --- rewind ---------------------------------------------------------------------------
const ran = (k) => (k === 1 ? "1 command ran after this point; its effects" : `${k} commands ran after this point; their effects`);

async function rewind(ev, box) {
  if (app.busy || box.querySelector(".ask")) return;
  let plan;
  try { plan = await api(`sessions/${app.sid}/rewind?to=${ev.seq}`); } catch (e) { problem(e.message); return; }
  const go = (files) => async () => {
    try {
      await api(`sessions/${app.sid}/rewind`, { to: ev.seq, files });
      if (!$("text").value.trim()) { $("text").value = ev.text; grow(); }
      $("text").focus();
      refresh();
    } catch (e) { bar.remove(); problem(e.message); }
  };
  const lines = ["Go back to just before this message? Everything from here on leaves the conversation."];
  if (plan.clash.length) lines.push(`${plan.clash.join(", ")} changed since by something other than this session's edits, so files cannot be restored.`);
  else if (plan.files.length) lines.push(`Restores ${plan.files.join(", ")}.`);
  if (plan.commands) lines.push(`${ran(plan.commands)} cannot be undone.`);
  const bar = el("div", { class: "ask" }, el("p", {}, lines.join(" ")),
    !plan.clash.length && el("button", { class: "btn main", type: "button", onclick: go(true) },
      plan.files.length ? "Rewind and restore files" : "Rewind"),
    (plan.clash.length > 0 || plan.files.length > 0) && el("button", { class: "btn", type: "button", onclick: go(false) }, "Rewind, keep files as they are"),
    el("button", { class: "btn", type: "button", onclick: () => bar.remove() }, "Cancel"));
  box.append(bar);
  bar.querySelector("button").focus();
}

// --- stream ---------------------------------------------------------------------------
async function watch(sid) {
  app.stream?.abort();
  const ctrl = app.stream = new AbortController();
  while (!ctrl.signal.aborted) {
    try {
      const res = await fetch(`/api/sessions/${sid}/events?after=${app.seq}`,
        { headers: { "X-Harness-Token": token }, signal: ctrl.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += value;
        let at;
        while ((at = buf.indexOf("\n\n")) >= 0) {
          const chunk = buf.slice(0, at);
          buf = buf.slice(at + 2);
          if (ctrl.signal.aborted) return;
          if (!chunk.startsWith("data: ")) continue;
          const ev = JSON.parse(chunk.slice(6));
          if (ev.seq) app.seq = ev.seq;
          on[ev.type]?.(ev);
        }
      }
    } catch (e) {
      if (ctrl.signal.aborted) return;
      $("next").textContent = "Lost the connection to the app. Is it still running in the terminal? Trying again.";
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
}

function open(sid) {
  app.stream?.abort();
  Object.assign(app, { sid, seq: 0, steps: [], cards: new Map(), who: "", model: "", mode: "", live: null, cost: 0, ended: "" });
  feed.replaceChildren();
  const s = app.state.sessions.find((x) => x.id === sid);
  $("title").textContent = s?.title || "New session";
  history.replaceState(null, "", sid ? `#s=${sid}` : "#");
  document.body.classList.remove("side");
  spend();
  setBusy(false);
  list();
  if (sid) {
    if (s) on.settings(s);
    watch(sid);
  } else {
    blank();
    context();
    changes();
  }
}

function blank() {
  const up = app.state.models.filter((m) => m.available).length;
  const name = app.state.workspace.split("/").pop();
  feed.replaceChildren(el("div", { class: "empty" },
    el("h2", {}, `What should change in ${name}?`),
    up ? el("p", {}, `${up} models are ready. Switch between them at any point: the next one reads the same conversation, files and decisions.`)
      : el("p", {}, "No model is ready yet. Start Ollama, sign in with the claude CLI, or set an API key, then check again under Models.")));
}

// --- side and panel -------------------------------------------------------------------
function list() {
  $("sessions").replaceChildren(...app.state.sessions.map((s) => el("button",
    { type: "button", "aria-current": String(s.id === app.sid), onclick: () => open(s.id) },
    el("b", {}, s.title),
    el("small", {}, s.busy ? "working" : [new Date(s.updated * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short" }),
      s.models.map(short).join(", ")].filter(Boolean).join(" · ")))));
}

function models() {
  const pick = $("model");
  const keep = pick.value || "auto";
  const ready = app.state.models.filter((m) => m.available);
  const groups = Map.groupBy(ready, (m) => (m.local ? "On this computer" : m.provider === "seat" ? "Claude login" : m.provider));
  pick.replaceChildren(el("option", { value: "auto" }, "Automatic"),
    ...[...groups].map(([label, rows]) => el("optgroup", { label }, rows.map((m) => el("option", { value: m.id }, short(m.id))))));
  pick.value = [...pick.options].some((o) => o.value === keep) ? keep : "auto";

  const row = (m) => el("li", { data: { family: m.family } }, el("span", { class: "chip" }), short(m.id),
    el("small", {}, `${m.provider}, ${n(m.window / 1000)}K window, ${m.price_out ? `$${m.price_in} in and $${m.price_out} out per 1M tokens` : "no per-token price"}`));
  const missing = Map.groupBy(app.state.models.filter((m) => !m.available), (m) => m.why);
  $("pane-models").replaceChildren(
    el("h2", {}, `Ready (${ready.length})`), el("ul", { class: "rows" }, ready.map(row)),
    el("h2", {}, "Not ready"),
    el("ul", { class: "rows" }, [...missing].map(([why, rows]) => el("li", {}, why, el("small", {}, rows.map((m) => short(m.id)).join(", "))))),
    el("button", { class: "btn", type: "button", onclick: async (e) => {
      e.target.disabled = true;
      try { app.state = await api("models/refresh", {}); models(); } catch (err) { problem(err.message); e.target.disabled = false; }
    } }, "Check again"));
}

async function context() {
  const pane = $("pane-context");
  const sid = app.sid;
  if (!sid) {
    $("next").textContent = "";
    pane.replaceChildren(el("p", { class: "dim" }, "Shows what the next model will read, once a conversation has started."));
    return;
  }
  let v;
  try {
    v = await api(`sessions/${sid}/context?model=${encodeURIComponent($("model").value)}`);
  } catch { return; }
  if (sid !== app.sid) return;
  const name = short(v.model);
  if (!app.busy) $("next").textContent = v.tokens > 1 && v.model !== "auto" ? `Next: ${name} reads ${reads(v)}` : "";
  const fill = el("div");
  fill.style.width = `${Math.min(100, (100 * v.tokens) / Math.max(v.budget, 1))}%`;
  const moves = app.steps.filter((s) => s.switched_from);
  pane.replaceChildren(
    el("h2", {}, v.model === "auto" ? "Next model is picked when you send" : `What ${name} reads next`),
    v.model !== "auto" && el("div", { data: { family: family(v.model) } },
      el("div", { class: "gauge" }, fill),
      el("p", { class: "num" }, `${n(v.tokens)} of ${n(v.budget)} tokens`)),
    v.model !== "auto" && el("p", {}, v.mode === "full"
      ? "The full conversation fits, so nothing is summarised or left out."
      : `The full conversation does not fit this model. It reads a signed pack of the first ${v.recallable} messages, then the rest as written. It can fetch any original with recall.`),
    el("h2", {}, "Handoffs in this session"),
    moves.length ? el("ul", { class: "rows" }, moves.map((s) => el("li", { data: { family: s.family } },
      el("span", { class: "chip" }), `${short(s.switched_from)} to ${short(s.model)}`,
      el("small", { class: "num" }, `${s.mode === "full" ? "whole conversation" : "pack"}, ${n(s.tokens)} tokens, built in ${ms(s.ms)}`
        + (s.reply?.ttft_ms ? `, first words after ${(s.reply.ttft_ms / 1000).toFixed(1)} s` : ""))))) 
      : el("p", { class: "dim" }, "None yet. Pick another model below and send a message."),
    v.pack && el("h2", {}, "Context pack"), v.pack && el("pre", {}, v.pack));
  pane.replaceChildren(...[...pane.childNodes].filter((x) => x.nodeType === 1));
}

async function changes() {
  const pane = $("pane-changes");
  const sid = app.sid;
  const none = el("p", { class: "dim" }, "No files changed in this session.");
  if (!sid) { pane.replaceChildren(none); return; }
  let files;
  try { ({ files } = await api(`sessions/${sid}/changes`)); } catch { return; }
  if (sid !== app.sid) return;
  $("tab-changes").textContent = files.length ? `Changes (${files.length})` : "Changes";
  pane.replaceChildren(...(files.length ? files.map((f) => el("details", { class: "card" },
    el("summary", {}, el("span", { class: "what" }, el("code", {}, f.path)),
      el("span", { class: "state" }, f.created ? "new " : f.deleted ? "deleted " : "",
        el("span", { class: "plus" }, `+${f.added}`), " ", el("span", { class: "minus" }, `−${f.removed}`))),
    el("div", { class: "body" }, diffView(f.diff)))) : [none]));
}

function spend() {
  $("spend").textContent = app.sid ? `${usd(app.cost)} of ${usd(app.state.max_usd)}` : "";
}

function setBusy(busy) {
  app.busy = busy;
  document.body.classList.toggle("busy", busy);
  $("send").hidden = busy;
  $("stop").hidden = !busy;
  $("again").hidden = busy || !["stopped", "error", "limit", "length"].includes(app.ended);
  if (!busy) working("");
}

async function refresh() {
  try { app.state = await api("state"); } catch { return; }
  list();
  models();
}

// --- actions --------------------------------------------------------------------------
async function send(text) {
  const pick = { model: $("model").value, approve: $("approve").value };
  try {
    if (!app.sid) {
      const s = await api("sessions", pick);
      app.state.sessions.unshift(s);
      open(s.id);
    }
    setBusy(true);
    await api(`sessions/${app.sid}/send`, { text, ...pick });
    return true;
  } catch (e) {
    setBusy(false);
    problem(e.message);
    return false;
  }
}

$("dock").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("text").value;
  if (!text.trim() || app.busy) return;
  if (await send(text)) { $("text").value = ""; grow(); }
});
$("again").addEventListener("click", () => send(""));
$("stop").addEventListener("click", () => api(`sessions/${app.sid}/stop`, {}).catch((e) => problem(e.message)));
$("text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("dock").requestSubmit(); }
});
function grow() {
  const t = $("text");
  t.style.height = "auto";
  t.style.height = `${t.scrollHeight}px`;
}
$("text").addEventListener("input", grow);
for (const id of ["model", "approve"]) {
  $(id).addEventListener("change", async (e) => {
    if (!app.sid) return;
    try { await api(`sessions/${app.sid}/settings`, { [id]: e.target.value }); } catch (err) { problem(err.message); }
    if (id === "model") context();
  });
}
$("new").addEventListener("click", () => { open(null); $("text").focus(); });
$("show-side").addEventListener("click", (e) => {
  e.target.setAttribute("aria-expanded", String(document.body.classList.toggle("side")));
});
$("show-panel").addEventListener("click", (e) => {
  e.target.setAttribute("aria-expanded", String(!document.body.classList.toggle("no-panel")));
});
const tabs = [...document.querySelectorAll("[role=tab]")];
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => tabs.forEach((t) => {
    t.setAttribute("aria-selected", String(t === tab));
    $(t.getAttribute("aria-controls")).hidden = t !== tab;
  }));
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) { const t = tabs[(i + step + tabs.length) % tabs.length]; t.focus(); t.click(); }
  });
});

// --- start ----------------------------------------------------------------------------
if (matchMedia("(max-width: 1080px)").matches) $("show-panel").click();
try {
  app.state = await api("state");
  $("folder").textContent = app.state.workspace;
  models();
  const want = hash.get("s");
  open(app.state.sessions.some((s) => s.id === want) ? want : null);
} catch (e) {
  feed.replaceChildren(el("div", { class: "empty" }, el("h2", {}, "The app did not open"), el("p", {}, e.message)));
}
