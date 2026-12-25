// Dialogs and side-panel sections: settings, import, export, and the state of the work.
import { $, el } from "./dom.js";

export const short = (id) => id.split("/").pop();
const files = (k) => (k === 1 ? "1 file" : `${k} files`);
const button = (text, onclick, cls = "btn") => el("button", { class: cls, type: "button", onclick }, text);

function dialog(title, ...kids) {
  const box = $("dialog");
  box.replaceChildren(el("h2", { id: "dialog-title" }, title), ...kids.filter(Boolean));
  if (!box.open) box.showModal();
  box.scrollTop = 0;
  return box;
}

// --- settings -------------------------------------------------------------------------
const WORK = { build: "Build something new", edit: "Change existing code", debug: "Fix bugs", refactor: "Restructure code",
  test: "Write tests", explain: "Ask about code", design: "Plan and design", chore: "Commits, docs and config" };
const PRIORITY = { balanced: ["Balanced", "A fair trade between quality, waiting and price"],
  quality: ["Quality", "Stronger models, even when they cost more"],
  speed: ["Speed", "Less waiting"], cost: ["Price", "Cheaper models, even if some answers need a second try"] };

export function settings(state, save) {
  const p = state.prefs;
  const work = Object.keys(state.kinds).map((k) => el("input", { type: "checkbox", value: k, checked: p.work.includes(k) }));
  const first = Object.keys(PRIORITY).map((k) => el("input", { type: "radio", name: "priority", value: k, checked: p.priority === k }));
  const local = el("input", { type: "checkbox", checked: p.local_only });
  const limit = el("input", { type: "number", min: "0.1", max: "1000", step: "0.1", value: p.max_usd ?? "", placeholder: p.default_usd.toFixed(2) });
  const wrong = el("p", { class: "problem", role: "alert", hidden: true });
  const send = async (body) => {
    try { await save(body); $("dialog").close(); } catch (e) { wrong.textContent = e.message; wrong.hidden = false; }
  };
  const line = (input, name, more) => el("label", { class: "choice" }, input, el("span", {}, name, more && el("small", {}, more)));
  dialog(p.asked ? "Your settings" : "What will you use this for?",
    el("p", { class: "dim" }, "Your answers set the first model suggestions. After that the suggestions follow what works for you: checks that pass or fail, work you undo, and your own yes or no. All of it stays on this computer. Your messages and code are not kept with it."),
    el("fieldset", {}, el("legend", {}, "Kinds of work"), el("div", { class: "two" }, work.map((i) => line(i, WORK[i.value] || state.kinds[i.value])))),
    el("fieldset", {}, el("legend", {}, "What matters most"), first.map((i) => line(i, ...PRIORITY[i.value]))),
    el("fieldset", {}, el("legend", {}, "Limits"),
      line(local, "Use only models that run on this computer", "Your code is not sent to any provider. Commands you allow can still use the network."),
      el("label", { class: "choice" }, limit, el("span", {}, "dollars per session at most"))),
    wrong,
    el("div", { class: "ask" },
      button("Save", () => send({ work: work.filter((i) => i.checked).map((i) => i.value), priority: first.find((i) => i.checked).value,
        local_only: local.checked, max_usd: limit.value === "" ? null : Number(limit.value) }), "btn main"),
      p.asked ? button("Cancel", () => $("dialog").close()) : button("Skip", () => send({}))));
}

// --- import and export ----------------------------------------------------------------
export async function importing(api, done) {
  const wrong = el("p", { class: "problem", role: "alert", hidden: true });
  const take = (body) => async (e) => {
    const all = $("dialog").querySelectorAll("button, input");
    all.forEach((x) => { x.disabled = true; });
    try { done(await api("imports", await body(e))); $("dialog").close(); } catch (err) {
      wrong.textContent = err.message; wrong.hidden = false;
      all.forEach((x) => { x.disabled = false; });
    }
  };
  const rows = el("ul", { class: "rows" }, el("li", { class: "dim" }, "Looking for conversations"));
  dialog("Go on from another tool",
    el("p", { class: "dim" }, "Any model here can pick up a conversation another tool held in this folder. The original stays as it is. Secret values are removed from the copy. What the other tool says it tested is marked as not seen here."),
    wrong, rows,
    el("label", { class: "file" }, "Or open a handoff file (.atif.jsonl)",
      el("input", { type: "file", accept: ".jsonl,.ndjson,.json", onchange: take(async (e) => ({ content: await e.target.files[0].text() })) })),
    el("div", { class: "ask" }, button("Close", () => $("dialog").close())));
  try {
    const { found } = await api("imports");
    rows.replaceChildren(...(found.length ? found.map((r) => el("li", { class: "pick" },
      el("span", {}, r.title, el("small", {}, `${r.name}, ${new Date(r.updated * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}, ${r.size < 1e6 ? `${Math.ceil(r.size / 1000)} KB` : `${(r.size / 1e6).toFixed(1)} MB`}`)),
      button("Import", take(() => ({ source: r.source, id: r.id })))))
      : [el("li", { class: "dim" }, "No Claude Code or Codex conversations were held in this folder.")]));
  } catch (e) { wrong.textContent = e.message; wrong.hidden = false; rows.replaceChildren(); }
}

export function exporting(api, sid) {
  const wrong = el("p", { class: "problem", role: "alert", hidden: true });
  const save = (format) => async () => {
    try {
      const { name, text } = await api(`sessions/${sid}/export?format=${format}`);
      const url = URL.createObjectURL(new Blob([text], { type: "application/octet-stream" }));
      el("a", { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      $("dialog").close();
    } catch (e) { wrong.textContent = e.message; wrong.hidden = false; }
  };
  dialog("Take this conversation elsewhere",
    el("p", {}, "The handoff file holds the whole conversation in the open ATIF v2.0 format, with what was checked and what was left unfinished. HANDOFF.md is a short summary that any tool or person can read."),
    el("p", { class: "dim" }, "Known kinds of secret values, the path of your folder and the models' private reasoning are left out. Everything else is as written, so read it before you share it."),
    wrong,
    el("div", { class: "ask" }, button("Save handoff file", save("atif"), "btn main"), button("Save HANDOFF.md", save("md")),
      button("Cancel", () => $("dialog").close())));
}

// --- the state of the work --------------------------------------------------------------
const HEAD = { failing: "A check is failing", unchecked: "Changed, and not checked since", checked: "Checked, and nothing changed since" };

function headline(w) {
  if (w.state === "interrupted") return `The last turn did not finish: ${w.why.replace("the user", "you")}`;
  return HEAD[w.state] || (w.changed.length ? "Files changed" : "Nothing changed or checked yet");
}

function result(c) {
  if (c.kind === "unclear") return ["", "ran, but written so that it hides whether it passed"];
  const word = c.ok ? "passed" : c.code === null ? "was stopped" : `failed with exit code ${c.code}`;
  if (c.imported) return ["", `${word}, says the other tool; not seen here`];
  if (c.since.length) return ["", `${word}, but ${files(c.since.length)} changed after it: ${c.since.slice(0, 4).join(", ")}`];
  return [c.ok ? "good" : "bad", word];
}

export function work(w) {
  const rows = w.checks.filter((c) => c.kind === "check" || !c.ok || c.kind === "unclear").slice(-6).reverse().map((c) => {
    const [mark, text] = result(c);
    return el("li", { class: mark }, el("code", {}, c.command.length > 90 ? `${c.command.slice(0, 90)}...` : c.command), el("small", {}, text));
  });
  const say = (label, list) => list.length > 0 && el("li", {}, label, el("small", {}, `${list.slice(0, 8).join(", ")}${list.length > 8 ? ` and ${list.length - 8} more` : ""}`));
  return [el("h2", {}, "State of the work"), el("p", { class: `state-of ${w.state}` }, headline(w)),
    el("ul", { class: "rows" }, rows,
      say(w.half.some((p) => w.unchecked.includes(p)) ? "Changed by that turn, maybe half done" : "Changed by that turn, and checked after", w.half), say("Stopped part way", w.killed), say("Asked for, never run", w.not_run),
      say("Not as the other tool left them, or missing", w.differs),
      say("No passing check since these changed", w.unchecked.filter((p) => !w.outside.includes(p))),
      say("Changed by something other than this session", w.outside))];
}

export function readsAlso(v) {
  const p = v.project;
  const out = [];
  if (p.files?.length) out.push(el("li", {}, `Project instructions: ${p.files.join(" and ")}`, p.cut > 0 && el("small", {}, `${p.cut} secret values removed`)));
  if (v.hidden.length) out.push(el("li", {}, "Kept away from commands", el("small", {}, `${v.hidden.join(", ")}. Allow one under session.allow_env in harness.yaml.`)));
  return out.length ? [el("h2", {}, "Rules for every model"), el("ul", { class: "rows" }, out)] : [];
}

// --- suggestions ------------------------------------------------------------------------
export function suggested(state, use) {
  const rows = state.suggested.map((r) => el("li", { class: "pick" },
    el("span", {}, `${WORK[r.task] || r.what}: `, el("b", {}, short(r.model)),
      el("small", {}, r.graded ? `from ${r.graded} graded ${r.graded === 1 ? "turn" : "turns"} of yours and the starting estimate` : "starting estimate, no graded turns yet")),
    button("Use", () => use(r.model))));
  const pairs = state.pairs.filter((r) => r.a !== r.b).map((r) => el("li", { class: r.worse ? "bad" : "" },
    `${short(r.a)} to ${short(r.b)}${r.mode === "stopped" ? ", stopped half way" : ""}`,
    el("small", { class: "num" }, `${r.ok} of ${r.n} tasks passed${r.alone_n ? `; ${short(r.b)} alone ${r.alone_ok} of ${r.alone_n}` : ""}${r.worse ? ". Worse than chance explains." : ""}`)));
  return [el("h2", {}, "Suggested for your work"),
    rows.length ? el("ul", { class: "rows" }, rows) : el("p", { class: "dim" }, "No model is ready, so there is nothing to suggest."),
    el("h2", {}, "Your switch tests"),
    pairs.length ? el("ul", { class: "rows" }, pairs) : el("p", { class: "dim" }, "None yet. ", el("code", {}, "rce-sentinel switch-test"), " measures whether a switch between two of your models costs quality.")];
}
