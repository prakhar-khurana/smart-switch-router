// Small DOM helpers. Model output only ever enters the page as text nodes.

export const $ = (id) => document.getElementById(id);

export function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "data") Object.assign(node.dataset, v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k in node && k !== "list") node[k] = v;
    else node.setAttribute(k, v);
  }
  node.append(...kids.flat().filter((x) => x !== undefined && x !== null && x !== false));
  return node;
}

const INLINE = /(`+)(.+?)\1|\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])/g;

function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    out.push(text.slice(at, m.index));
    if (m[2] !== undefined) out.push(el("code", {}, m[2].trim()));
    else if (m[3] !== undefined) out.push(el("strong", {}, ...inline(m[3])));
    else if (m[4] !== undefined) {
      out.push(el("a", { href: m[5], target: "_blank", rel: "noopener noreferrer" }, m[4]));
    } else out.push(el("em", {}, m[6]));
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out.filter((x) => x !== "");
}

const cells = (row) => row.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim());

export function markdown(text) {
  const box = el("div", { class: "prose" });
  const lines = text.split("\n");
  let i = 0;
  const take = (test) => {
    const got = [];
    while (i < lines.length && test(lines[i])) got.push(lines[i++]);
    return got;
  };
  const special = /^\s*(```|#{1,6}\s|[-*+]\s|\d+[.)]\s|>)/;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (/^\s*```/.test(line)) {
      i++;
      const body = take((l) => !/^\s*```\s*$/.test(l));
      i++;
      box.append(el("pre", { class: /```\s*$/.test(line) ? "wrap" : "" }, el("code", {}, body.join("\n"))));
    } else if (/^#{1,6}\s/.test(line)) {
      const deep = line.match(/^#+/)[0].length;
      box.append(el(deep < 3 ? "h3" : "h4", {}, ...inline(line.replace(/^#+\s*/, ""))));
      i++;
    } else if (/^\s*([-*+]|\d+[.)])\s/.test(line)) {
      const mark = /^\s*([-*+]|\d+[.)])\s+/;
      const list = el(/^\s*\d/.test(line) ? "ol" : "ul");
      if (list.tagName === "OL") list.start = parseInt(line.trim(), 10);
      for (const row of take((l) => mark.test(l) || /^\s{2,}\S/.test(l))) {
        if (mark.test(row)) list.append(el("li", {}, ...inline(row.replace(mark, ""))));
        else list.lastChild.append(" ", ...inline(row.trim()));
      }
      box.append(list);
    } else if (/^\s*>/.test(line)) {
      const body = take((l) => /^\s*>/.test(l)).map((l) => l.replace(/^\s*>\s?/, ""));
      box.append(el("blockquote", {}, ...inline(body.join(" "))));
    } else if (line.includes("|") && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || "")) {
      const [head, , ...rows] = take((l) => l.includes("|"));
      box.append(el("div", { class: "scroll" }, el("table", {},
        el("thead", {}, el("tr", {}, cells(head).map((c) => el("th", {}, ...inline(c))))),
        el("tbody", {}, rows.map((r) => el("tr", {},
          cells(r).map((c) => el("td", {}, ...inline(c)))))))));
    } else {
      const body = [lines[i++], ...take((l) => l.trim() && !special.test(l))];
      box.append(el("p", {}, ...inline(body.join("\n"))));
    }
  }
  return box;
}

export function diffView(diff) {
  const kind = (l) => (l.startsWith("@@") ? "h" : l.startsWith("+") ? "a" : l.startsWith("-") ? "d" : "");
  return el("pre", { class: "diff" },
    diff.split("\n").slice(2).map((l) => el("span", { class: kind(l) }, l || " ")));
}

export function counts(diff) {
  const rows = diff.split("\n").slice(2);
  return [rows.filter((r) => r.startsWith("+")).length, rows.filter((r) => r.startsWith("-")).length];
}
