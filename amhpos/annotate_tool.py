"""Offline click-to-tag page for the manual GPAC annotation (Task 6.5).

Writes outputs/task6/manual_eval/annotate.html: a single file that opens in any browser
without a server or internet. It contains only the words of annotation_sheet.tsv and the
tag guide; it never shows the model's predictions, so annotators are not biased by them.

Workflow
  1. Annotator A and annotator B each open annotate.html, choose their letter, tag every
     word (work is saved in the browser automatically) and click "Download my tags".
  2. Together, open annotate.html, choose "Adjudicate", load both files, settle the
     disagreements, and click "Download annotation_sheet.tsv".
  3. Replace outputs/task6/manual_eval/annotation_sheet.tsv with that file and run
     python -m amhpos.gpac --evaluate

Usage:  python -m amhpos.annotate_tool
"""
import collections
import json
import os

import pandas as pd

from .guidelines import DESC
from .preprocess import PROC, ROOT, read_tsv
from .tokenizer import is_punct

MAN = os.path.join(ROOT, "outputs", "task6", "manual_eval")
OUT = os.path.join(MAN, "annotate.html")


def main():
    sheet = pd.read_csv(os.path.join(MAN, "annotation_sheet.tsv"), sep="\t", dtype=str,
                        keep_default_na=False)
    tokens = [{"s": r.sent_id, "t": r.token_id, "w": r.word, "p": bool(is_punct(r.word))}
              for r in sheet.itertuples()]
    by_tag = collections.defaultdict(collections.Counter)
    for s in read_tsv(os.path.join(PROC, "train.tsv")):
        for w, t in s:
            by_tag[t][w] += 1
    groups = [{"g": g, "tags": [{"tag": t, "d": d, "ex": [w for w, _ in by_tag[t].most_common(5)]}
                                for t, d in tags]} for g, tags in DESC]
    data = json.dumps({"tokens": tokens, "groups": groups}, ensure_ascii=False).replace("</", "<\\/")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", data))
    return OUT


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>GPAC manual POS annotation</title>
<style>
  :root { --ink:#1b1b1b; --muted:#5f6b63; --line:#d6ddd8; --bg:#f4f7f5; --accent:#2e7d6b; --dark:#1f3b2d; --warn:#b5523b; --gold:#d9a441; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.45 system-ui, "Segoe UI", Calibri, sans-serif; color:var(--ink); background:#fff; }
  header { background:var(--dark); color:#fff; padding:12px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:18px; margin:0 12px 0 0; font-weight:600; }
  header .spacer { flex:1; }
  button, select, input { font:inherit; }
  .btn { border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:6px; padding:5px 12px; cursor:pointer; }
  .btn:hover { border-color:var(--accent); }
  .btn.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  header .btn { background:transparent; color:#fff; border-color:#ffffff66; }
  header .btn.on { background:var(--gold); color:var(--dark); border-color:var(--gold); }
  main { display:grid; grid-template-columns: minmax(0,1fr) 420px; gap:20px; padding:18px 20px; }
  .eth { font-family:"Noto Sans Ethiopic","Abyssinica SIL","Ebrima","Nyala",sans-serif; }
  .sent { font-size:22px; line-height:2.3; }
  .tok { display:inline-block; margin:0 3px 6px 0; padding:0 8px; border-radius:6px; border:1px solid var(--line); cursor:pointer; line-height:1.5; text-align:center; vertical-align:top; }
  .tok .tg { display:block; font:600 11px/1.3 system-ui, sans-serif; color:var(--accent); min-height:14px; }
  .tok.cur { border:2px solid var(--accent); background:#e8f3ef; }
  .tok.empty .tg { color:var(--warn); }
  .tok.diff { background:#fbeee9; border-color:var(--warn); }
  .nav { display:flex; gap:8px; align-items:center; margin:12px 0; flex-wrap:wrap; }
  .muted { color:var(--muted); font-size:13px; }
  .card { border:1px solid var(--line); border-radius:8px; padding:12px; background:var(--bg); }
  #filter { width:100%; padding:7px 10px; border:1px solid var(--line); border-radius:6px; margin-bottom:8px; }
  .grp { margin:8px 0 2px; font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  .tagbtn { display:inline-block; margin:2px; padding:3px 8px; border-radius:5px; border:1px solid var(--line); background:#fff; cursor:pointer; font:600 13px system-ui, sans-serif; }
  .tagbtn:hover, .tagbtn.hit { background:var(--accent); color:#fff; border-color:var(--accent); }
  .tagbtn.sel { background:var(--dark); color:#fff; }
  #help { margin-top:10px; font-size:13px; min-height:60px; }
  .bar { height:6px; background:var(--line); border-radius:3px; overflow:hidden; margin-top:6px; }
  .bar > div { height:100%; background:var(--gold); }
  #adj { display:none; }
  table { border-collapse:collapse; width:100%; }
  td, th { border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }
  .pick { margin-right:4px; }
  .hidden { display:none !important; }
  kbd { border:1px solid var(--line); border-bottom-width:2px; border-radius:4px; padding:0 4px; font-size:12px; background:#fff; }
</style></head>
<body>
<header>
  <h1>GPAC manual POS annotation</h1>
  <span>I am:</span>
  <button class="btn" data-role="A">Annotator A</button>
  <button class="btn" data-role="B">Annotator B</button>
  <button class="btn" data-role="ADJ">Adjudicate</button>
  <span class="spacer"></span>
  <span id="progress"></span>
</header>

<div id="pick" style="padding:30px 20px; max-width:760px">
  <h2 style="margin-top:0">Choose who you are</h2>
  <p><b>Annotator A</b> and <b>Annotator B</b> tag all words on their own, without looking at each other's tags. Your work is saved in this browser as you go; when you are done, click <b>Download my tags</b> and send the file to the group.</p>
  <p><b>Adjudicate</b>: when both files exist, sit together, load them, settle every disagreement, and download <code>annotation_sheet.tsv</code>.</p>
  <p class="muted">Keys: type a tag (e.g. <kbd>n</kbd><kbd>p</kbd>) and press <kbd>Enter</kbd> to tag the highlighted word and move on · <kbd>←</kbd>/<kbd>→</kbd> previous/next word · <kbd>Page Up</kbd>/<kbd>Page Down</kbd> previous/next sentence. Punctuation is pre-filled as PUNC.</p>
</div>

<main id="work" class="hidden">
  <section>
    <div class="nav">
      <button class="btn" id="prevS">◀ Sentence</button>
      <b id="sLabel"></b>
      <button class="btn" id="nextS">Sentence ▶</button>
      <button class="btn" id="nextEmpty">Next untagged word</button>
      <span class="spacer" style="flex:1"></span>
      <button class="btn" id="reset">Start over</button>
      <button class="btn" id="load">Load a tags file…</button>
      <button class="btn primary" id="download">Download my tags</button>
    </div>
    <div class="bar"><div id="barFill" style="width:0"></div></div>
    <div id="sent" class="sent eth" style="margin-top:14px"></div>
    <p class="muted" id="curInfo"></p>
    <div id="adj">
      <h3>Disagreements between A and B</h3>
      <p class="muted">Click a word above or a row below to settle it. Agreed words are filled in automatically.</p>
      <table><thead><tr><th>Sentence</th><th>Word</th><th>A</th><th>B</th><th>Agreed</th></tr></thead><tbody id="diffRows"></tbody></table>
    </div>
  </section>
  <aside>
    <div class="card">
      <input id="filter" placeholder="Type a tag, e.g. np, then Enter" autocomplete="off">
      <div id="palette"></div>
      <div id="help" class="muted">Hover a tag to see what it means and examples from WIC.</div>
    </div>
  </aside>
</main>
<input type="file" id="file" accept=".tsv,.txt" multiple class="hidden">

<script>
const DATA = __DATA__;
const T = DATA.tokens, N = T.length;
const TAGS = DATA.groups.flatMap(g => g.tags.map(t => t.tag));
const INFO = Object.fromEntries(DATA.groups.flatMap(g => g.tags.map(t => [t.tag, t])));
const sents = [...new Set(T.map(t => t.s))];
let role = null, cur = 0, tags = {}, A = null, B = null;
const $ = id => document.getElementById(id);
const key = r => "gpac-annot-" + r;

function save() { localStorage.setItem(key(role), JSON.stringify(tags)); }
function fresh() { const o = {}; T.forEach((t, i) => { if (t.p) o[i] = "PUNC"; }); return o; }

function setRole(r) {
  role = r;
  document.querySelectorAll("header [data-role]").forEach(b => b.classList.toggle("on", b.dataset.role === r));
  $("pick").classList.add("hidden"); $("work").classList.remove("hidden");
  $("adj").style.display = r === "ADJ" ? "block" : "none";
  $("download").textContent = r === "ADJ" ? "Download annotation_sheet.tsv" : "Download my tags";
  $("load").textContent = r === "ADJ" ? "Load A and B files…" : "Load a tags file…";
  const stored = localStorage.getItem(key(r));
  if (r === "ADJ") {
    const st = stored ? JSON.parse(stored) : {};
    A = st.A || null; B = st.B || null; tags = st.tags || {};
  } else tags = stored ? JSON.parse(stored) : fresh();
  cur = 0; render();
  if (r === "ADJ" && !(A && B)) alert("Click “Load A and B files…” and select both downloaded files (tags_A.tsv and tags_B.tsv).");
}
function saveAdj() { localStorage.setItem(key("ADJ"), JSON.stringify({ A, B, tags })); }
function store() { role === "ADJ" ? saveAdj() : save(); }

function value(i) { return tags[i] || ""; }
function isDiff(i) { return A && B && A[i] !== B[i]; }

function render() {
  const s = T[cur].s, idx = T.map((t, i) => i).filter(i => T[i].s === s);
  $("sLabel").textContent = `Sentence ${sents.indexOf(s) + 1} of ${sents.length}`;
  $("sent").innerHTML = "";
  idx.forEach(i => {
    const el = document.createElement("span");
    el.className = "tok" + (i === cur ? " cur" : "") + (value(i) ? "" : " empty") + (role === "ADJ" && isDiff(i) ? " diff" : "");
    let sub = value(i) || "?";
    if (role === "ADJ" && A && B && isDiff(i) && !value(i)) sub = `${A[i]} / ${B[i]}`;
    el.innerHTML = `${esc(T[i].w)}<span class="tg">${esc(sub)}</span>`;
    el.onclick = () => { cur = i; render(); $("filter").focus(); };
    $("sent").appendChild(el);
  });
  const done = T.filter((_, i) => value(i)).length;
  $("progress").textContent = `${done} / ${N} words tagged`;
  $("barFill").style.width = (100 * done / N) + "%";
  let info = `Word ${idx.indexOf(cur) + 1} of ${idx.length}: “${T[cur].w}”`;
  if (role === "ADJ" && A && B) info += isDiff(cur) ? ` — A: ${A[cur]}, B: ${B[cur]}` : ` — A and B agree`;
  $("curInfo").textContent = info;
  palette();
  if (role === "ADJ") diffTable();
}
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

function palette() {
  const q = $("filter").value.trim().toUpperCase();
  const hits = TAGS.filter(t => q && t.startsWith(q));
  $("palette").innerHTML = "";
  DATA.groups.forEach(g => {
    const h = document.createElement("div"); h.className = "grp"; h.textContent = g.g; $("palette").appendChild(h);
    g.tags.forEach(t => {
      const b = document.createElement("span");
      b.className = "tagbtn" + (value(cur) === t.tag ? " sel" : "") + (hits[0] === t.tag ? " hit" : "");
      b.textContent = t.tag;
      b.onmouseenter = () => showHelp(t.tag);
      b.onclick = () => choose(t.tag);
      $("palette").appendChild(b);
    });
  });
  if (hits[0]) showHelp(hits[0]);
}
function showHelp(tag) {
  const t = INFO[tag];
  $("help").innerHTML = `<b>${tag}</b>: ${esc(t.d)}<br><span class="eth">WIC examples: ${t.ex.map(esc).join(", ")}</span>`;
}
function choose(tag) {
  tags[cur] = tag; store();
  $("filter").value = "";
  if (cur < N - 1) cur++;
  render(); $("filter").focus();
}

function diffTable() {
  const rows = $("diffRows"); rows.innerHTML = "";
  if (!(A && B)) { rows.innerHTML = '<tr><td colspan="5" class="muted">Load both files first.</td></tr>'; return; }
  T.forEach((t, i) => {
    if (!isDiff(i)) return;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${sents.indexOf(t.s) + 1}</td><td class="eth">${esc(t.w)}</td>` +
      `<td><button class="btn pick">${esc(A[i])}</button></td><td><button class="btn pick">${esc(B[i])}</button></td><td><b>${esc(value(i))}</b></td>`;
    const [ba, bb] = tr.querySelectorAll("button");
    ba.onclick = () => { tags[i] = A[i]; saveAdj(); render(); };
    bb.onclick = () => { tags[i] = B[i]; saveAdj(); render(); };
    tr.querySelector(".eth").onclick = () => { cur = i; render(); };
    rows.appendChild(tr);
  });
  if (!rows.children.length) rows.innerHTML = '<tr><td colspan="5">A and B agree on every word.</td></tr>';
}

function parseTags(text) {
  const lines = text.trim().split(/\r?\n/), head = lines[0].split("\t");
  const col = head.indexOf("tag") >= 0 ? head.indexOf("tag") : -1;
  if (col < 0) throw new Error("not a tags file from this page (no 'tag' column)");
  const out = {};
  lines.slice(1).forEach(l => {
    const c = l.split("\t"); const i = T.findIndex(t => t.s === c[0] && t.t === c[1]);
    if (i >= 0 && c[col]) out[i] = c[col].trim();
  });
  return [head.indexOf("annotator") >= 0 ? lines[1].split("\t")[head.indexOf("annotator")] : "", out];
}
$("load").onclick = () => $("file").click();
$("reset").onclick = () => {
  const who = role === "ADJ" ? "the adjudication" : "ALL tags of annotator " + role;
  if (!confirm(`Erase ${who} saved in this browser and start from a blank sheet?\n(Download your tags first if you want to keep them.)`)) return;
  if (role === "ADJ") { A = null; B = null; tags = {}; saveAdj(); } else { tags = fresh(); save(); }
  cur = 0; render();
};
$("file").onchange = async e => {
  try {
    const files = [...e.target.files];
    if (role === "ADJ") {
      if (files.length !== 2) return alert("Select both files at once (hold Ctrl or Shift).");
      const parsed = await Promise.all(files.map(f => f.text().then(parseTags)));
      const byRole = Object.fromEntries(parsed.map(([r, o]) => [r, o]));
      if (!byRole.A || !byRole.B) return alert("Need one file from annotator A and one from annotator B.");
      A = byRole.A; B = byRole.B;
      const missing = T.filter((_, i) => !A[i] || !B[i]).length;
      if (missing) alert(`${missing} words are untagged in A or B. Ask them to finish first.`);
      T.forEach((_, i) => { if (A[i] && A[i] === B[i]) tags[i] = A[i]; });
      saveAdj();
    } else {
      const [, o] = parseTags(await files[0].text());
      tags = o; save();
    }
    render();
  } catch (err) { alert("Could not read the file: " + err.message); }
  e.target.value = "";
};

function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/tab-separated-values;charset=utf-8" }));
  a.download = name; a.click();
}
$("download").onclick = () => {
  const empty = T.filter((_, i) => !value(i)).length;
  if (role === "ADJ") {
    if (!(A && B)) return alert("Load the A and B files first.");
    if (empty && !confirm(`${empty} words have no agreed tag yet. Download anyway?`)) return;
    const lines = ["sent_id\ttoken_id\tword\tannotator_A\tannotator_B\tadjudicated"];
    T.forEach((t, i) => lines.push([t.s, t.t, t.w, A[i] || "", B[i] || "", value(i)].join("\t")));
    download("annotation_sheet.tsv", lines.join("\n") + "\n");
  } else {
    if (empty && !confirm(`${empty} words are still untagged. Download anyway?`)) return;
    const lines = ["sent_id\ttoken_id\tword\tannotator\ttag"];
    T.forEach((t, i) => lines.push([t.s, t.t, t.w, role, value(i)].join("\t")));
    download(`tags_${role}.tsv`, lines.join("\n") + "\n");
  }
};

function move(d) { cur = Math.max(0, Math.min(N - 1, cur + d)); render(); }
function moveSent(d) {
  const k = Math.max(0, Math.min(sents.length - 1, sents.indexOf(T[cur].s) + d));
  cur = T.findIndex(t => t.s === sents[k]); render();
}
$("prevS").onclick = () => moveSent(-1);
$("nextS").onclick = () => moveSent(1);
$("nextEmpty").onclick = () => { const i = T.findIndex((_, j) => !value(j)); if (i >= 0) { cur = i; render(); } else alert("All words are tagged."); };
$("filter").oninput = palette;
document.addEventListener("keydown", e => {
  if ($("work").classList.contains("hidden")) return;
  if (e.key === "ArrowRight" && !$("filter").value) { move(1); e.preventDefault(); }
  else if (e.key === "ArrowLeft" && !$("filter").value) { move(-1); e.preventDefault(); }
  else if (e.key === "PageDown") { moveSent(1); e.preventDefault(); }
  else if (e.key === "PageUp") { moveSent(-1); e.preventDefault(); }
  else if (e.key === "Enter") {
    const q = $("filter").value.trim().toUpperCase();
    const exact = TAGS.includes(q) ? q : TAGS.find(t => q && t.startsWith(q));
    if (exact) choose(exact);
    e.preventDefault();
  } else if (e.key === "Escape") { $("filter").value = ""; palette(); }
  else if (document.activeElement !== $("filter") && /^[a-zA-Z]$/.test(e.key)) $("filter").focus();
});
// annotate.html#clear-B (or -A / -ADJ): erase that role's saved tags in this browser, nothing else
const clr = location.hash.match(/^#clear-(A|B|ADJ)$/);
if (clr) {
  localStorage.removeItem(key(clr[1]));
  history.replaceState(null, "", location.pathname);
  $("pick").insertAdjacentHTML("afterbegin", `<p style="background:#e8f3ef;border:1px solid #2e7d6b;border-radius:6px;padding:10px"><b>Done:</b> the saved tags of ${clr[1] === "ADJ" ? "the adjudication" : "annotator " + clr[1]} were erased from this browser. Other annotators' tags were not touched.</p>`);
}
document.querySelectorAll("header [data-role]").forEach(b => b.onclick = () => {
  if (role && role !== b.dataset.role && !confirm("Switch role? Your tags are saved and come back when you switch again.")) return;
  setRole(b.dataset.role);
});
</script>
</body></html>
"""


if __name__ == "__main__":
    print(main())
