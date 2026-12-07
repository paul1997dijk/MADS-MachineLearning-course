"""Write my dashboard of a lesson: one page with a tab per study and a front tab.

Run it from the root of the course repository, after a study has run or been drawn:

    uv run scripts/dashboard_paul.py --lesson 3

The front tab holds the Pareto plot of every run (accuracy against FLOPs per image)
and a heatmap of the best accuracy per study and per band of FLOPs. Every study gets a
tab with its idea, its expectation, its five best runs and its design, switchable
between the drawing in words (`model-<study>.svg`) and as formulas
(`model-<study>-math.svg`), both written by `draw_page_paul.py`.

The page is written to `artefacts/dashboard/lesson<N>.html` (ignored by git), one file
with everything inside, so it opens in any browser without a server.
"""

import argparse
import ast
import base64
import html
import json
import re
from datetime import datetime
from pathlib import Path

import optuna

STORE = "sqlite:///artefacts/optuna/studies.db"
PREFIX = "paul-"


def folder_of(lesson: int) -> Path:
    found = sorted(Path("notebooks").glob(f"{lesson}_*/exercises"))
    if not found:
        raise SystemExit(f"no notebooks/{lesson}_*/exercises folder")
    return found[0]


def pending(folder: Path) -> dict | None:
    """The study in study.py, read from its text, for a study that has not run yet."""
    text = (folder / "study.py").read_text(encoding="utf-8")
    name = re.search(r'^STUDY = "([^"]+)"', text, re.MULTILINE)
    if not name:
        return None
    idea = re.search(r"IDEA = Idea\.of\(\s*((?:\"[^\"]*\"\s*)+),", text)
    expects = re.search(r"^EXPECTS = \(?\s*((?:\"[^\"]*\"\s*)+)", text, re.MULTILINE)

    def joined(m: re.Match | None) -> str:
        return "".join(re.findall(r'"([^"]*)"', m.group(1))) if m else ""

    return {"name": name.group(1), "idea": joined(idea), "expects": joined(expects)}


def trials_of(name: str) -> list[optuna.trial.FrozenTrial]:
    study = optuna.load_study(study_name=name, storage=STORE)
    return study.get_trials(states=[optuna.trial.TrialState.COMPLETE])


def best_of(
    done: list[optuna.trial.FrozenTrial], runs_name: str, summaries: dict
) -> dict | None:
    """The best run of a study: every setting it ran with (the searched ones and the
    fixed ones, from the config it logged), how long it trained, and the winner's rerun."""
    if not done:
        return None
    t = max(done, key=lambda t: t.value if t.value is not None else -1.0)
    config = t.user_attrs.get("config", {})
    if isinstance(config, str):
        config = ast.literal_eval(config)
    curve = t.user_attrs.get("accuracy")
    rerun = None
    if runs_name in summaries:
        for r in trials_of(runs_name):
            if (
                r.user_attrs.get("name") == "winner"
                or r.user_attrs.get("role") == "winner"
            ):
                rerun = r.value
    return {
        "n": t.number,
        "acc": t.value,
        "config": config,
        "epochs": len(curve) if isinstance(curve, list) else None,
        "best_epoch": curve.index(max(curve)) + 1 if isinstance(curve, list) else None,
        "seconds": t.user_attrs.get("train_seconds"),
        "rerun": rerun,
    }


def studies(lesson: int, folder: Path) -> list[dict]:
    summaries = {
        s.study_name: s
        for s in optuna.get_all_study_summaries(STORE)
        if s.study_name.startswith(f"lesson{lesson}-study-{PREFIX}")
    }
    ran = sorted(
        (s for n, s in summaries.items() if not n.endswith("-runs")),
        key=lambda s: s.datetime_start,
    )
    out = []
    for s in ran:
        name = s.study_name.removeprefix(f"lesson{lesson}-study-")
        attrs = s.user_attrs
        searched = [a for a in str(attrs.get("searched_axes", "")).split(",") if a]
        runs = []
        done = trials_of(s.study_name)
        for t in done:
            runs.append(
                {
                    "n": t.number,
                    "acc": t.value,
                    "flops": t.user_attrs.get("flops_per_image"),
                    "params": t.user_attrs.get("n_params"),
                    "set": {k: t.params[k] for k in searched if k in t.params},
                }
            )
        out.append(
            {
                "name": name,
                "idea": attrs.get("idea", ""),
                "idea_name": attrs.get("idea_name", ""),
                "parent": attrs.get("idea_parents", ""),
                "expects": attrs.get("expects", ""),
                "searched": searched,
                "runs": runs,
                "best": best_of(done, f"{s.study_name}-runs", summaries),
            }
        )
    waiting = pending(folder)
    if waiting and waiting["name"] not in {s["name"] for s in out}:
        out.append(
            {
                **waiting,
                "idea_name": "",
                "parent": "",
                "searched": [],
                "runs": [],
                "best": None,
            }
        )
    for i, s in enumerate(out, 1):
        s["label"] = f"Study {i}"
        for kind, suffix in (("words", ""), ("math", "-math")):
            path = folder / f"model-{s['name']}{suffix}.svg"
            s[kind] = (
                "data:image/svg+xml;base64,"
                + base64.b64encode(path.read_bytes()).decode()
                if path.exists()
                else ""
            )
    return out


def references(lesson: int) -> list[dict]:
    """The heads of Part 1 of the notebook, as fixed points to compare with."""
    try:
        found = trials_of(f"lesson{lesson}-notebook-runs")
    except KeyError:
        return []
    seen, out = set(), []
    for t in found:
        name = t.user_attrs.get("name", "")
        if name in seen:
            continue
        seen.add(name)
        parts = name.split()
        label = (
            "linear head, all data"
            if len(parts) < 2
            else f"plain head {parts[0]}, {parts[1].removeprefix('c')}/class"
        )
        out.append(
            {
                "label": label,
                "acc": t.value,
                "flops": t.user_attrs.get("flops_per_image"),
                "params": t.user_attrs.get("n_params"),
            }
        )
    return out


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lesson __LESSON__ · my studies</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-0: #f6f6f4; --surface-1: #ffffff; --line: #e2e2de;
  --text-primary: #191919; --text-secondary: #666666; --grid: #ececea;
  --muted-mark: #c4c4c0; --focus: #257de0; --ref: #191919;
  --seq-0: #eaf3fe; --seq-1: #cce3fd; --seq-2: #9dc8f7; --seq-3: #6aabf1;
  --seq-4: #338ced; --seq-5: #2370cd; --seq-6: #1757ac; --seq-7: #0e3d7e;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface-0: #111111; --surface-1: #191919; --line: #2e2e2e;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626;
    --muted-mark: #4a4a4a; --focus: #338ced; --ref: #efefef;
  }
}
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
.viz-root { background: var(--surface-0); color: var(--text-primary); min-height: 100vh; }
header { padding: 20px 28px 0; }
h1 { font-size: 20px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--text-secondary); margin: 0 0 14px; }
nav { display: flex; gap: 2px; flex-wrap: wrap; border-bottom: 1px solid var(--line); padding: 0 28px; }
nav button { border: 0; background: none; color: var(--text-secondary); font: inherit;
  padding: 8px 12px; cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; }
nav button:hover { color: var(--text-primary); }
nav button[aria-selected="true"] { color: var(--text-primary); border-bottom-color: var(--focus); font-weight: 600; }
main { padding: 20px 28px 40px; max-width: 1280px; }
.card { background: var(--surface-1); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; margin-bottom: 18px; }
.card h2 { font-size: 15px; margin: 0 0 2px; font-weight: 600; }
.card .hint { color: var(--text-secondary); margin: 0 0 12px; font-size: 13px; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.chip { border: 1px solid var(--line); background: var(--surface-1); color: var(--text-secondary);
  border-radius: 14px; padding: 2px 10px; font: inherit; font-size: 12px; cursor: pointer; }
.chip[aria-pressed="true"] { border-color: var(--focus); color: var(--text-primary); background: color-mix(in srgb, var(--focus) 12%, transparent); }
svg text { fill: var(--text-secondary); font-size: 11px; }
.axis line, .axis path { stroke: var(--line); }
.gridline { stroke: var(--grid); }
.tip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font-size: 12px;
  box-shadow: 0 4px 14px rgba(0,0,0,.12); display: none; max-width: 320px; z-index: 10; }
.tip b { font-weight: 600; }
.tip .k { color: var(--text-secondary); }
.heat { display: grid; gap: 2px; font-size: 12px; }
.heat .h { color: var(--text-secondary); text-align: center; padding: 4px 2px; }
.heat .r { color: var(--text-primary); padding: 6px 8px 6px 0; white-space: nowrap; cursor: pointer; }
.heat .r:hover { text-decoration: underline; }
.heat .c { border-radius: 3px; text-align: center; padding: 6px 2px; font-variant-numeric: tabular-nums; }
.heat .c.empty { background: transparent; border: 1px dashed var(--grid); }
.legend { display: flex; align-items: center; gap: 8px; color: var(--text-secondary); font-size: 12px; margin-top: 10px; }
.legend .ramp { display: flex; } .legend .ramp span { width: 22px; height: 10px; }
.legend .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 14px; margin: 0; }
dt { color: var(--text-secondary); } dd { margin: 0; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; margin-bottom: 12px; }
.seg button { border: 0; background: var(--surface-1); color: var(--text-secondary); font: inherit; padding: 5px 14px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--focus); color: #fff; }
.drawing { background: #fff; border-radius: 6px; padding: 8px; overflow: auto; }
.drawing img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 10px 6px 0; border-bottom: 1px solid var(--line); }
th { color: var(--text-secondary); font-weight: 500; }
td.num, th.num { text-align: right; }
.empty-note { color: var(--text-secondary); font-style: italic; }
.settings { max-width: 560px; }
.settings tr.on td { background: color-mix(in srgb, var(--focus) 8%, transparent); }
.settings td:first-child { padding-left: 8px; }
.tag { font-size: 11px; color: var(--focus); border: 1px solid var(--focus); border-radius: 10px; padding: 0 7px; }
.k { color: var(--text-secondary); font-size: 12px; }
.row2 { display: grid; grid-template-columns: 1fr; gap: 18px; }
</style>
</head>
<body>
<div class="viz-root">
<header>
  <h1>Lesson __LESSON__ · my studies</h1>
  <p class="sub">Accuracy against what one image costs the head. Written __WHEN__ from the Optuna store.</p>
</header>
<nav id="tabs" role="tablist"></nav>
<main id="main"></main>
<div class="tip" id="tip"></div>
</div>
<script>
const DATA = __DATA__;
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmtK = f => f >= 1e6 ? (f/1e6).toFixed(2) + "M" : f >= 1e3 ? (f/1e3).toFixed(f < 1e4 ? 1 : 0) + "k" : String(f);
const fmtInt = n => n == null ? "–" : n.toLocaleString("en-US");
const settings = s => Object.entries(s || {}).map(([k, v]) => `${k} ${v}`).join(", ");
const tip = $("#tip");
function showTip(ev, html) { tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px"; }
function hideTip() { tip.style.display = "none"; }

// every run, with its study
const RUNS = DATA.studies.flatMap((s, i) => s.runs.filter(r => r.flops && r.acc != null)
  .map(r => ({...r, study: i, label: s.label, name: s.name})));
function front(points) {
  const sorted = [...points].sort((a, b) => a.flops - b.flops || b.acc - a.acc);
  const out = []; let best = -1;
  for (const p of sorted) if (p.acc > best) { out.push(p); best = p.acc; }
  return out;
}

// ---------- tabs ----------
const tabs = [{id: "front", title: "Front page"}, ...DATA.studies.map((s, i) => ({id: "s" + (i+1), title: s.label}))];
function route() {
  const id = (location.hash || "#front").slice(1);
  const known = tabs.some(t => t.id === id) ? id : "front";
  for (const b of document.querySelectorAll("nav button")) b.setAttribute("aria-selected", b.dataset.id === known);
  hideTip();
  if (known === "front") renderFront(); else renderStudy(+known.slice(1) - 1);
}
$("#tabs").innerHTML = tabs.map(t => `<button role="tab" data-id="${t.id}">${esc(t.title)}</button>`).join("");
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) location.hash = b.dataset.id; });
addEventListener("hashchange", route);

// ---------- front page ----------
let focus = DATA.studies.findLastIndex(s => s.runs.length);
function renderFront() {
  $("#main").innerHTML = `
    <div class="row2">
    <section class="card">
      <h2>Pareto front: accuracy against FLOPs per image</h2>
      <p class="hint">Every run is a dot; the line is the front, the best accuracy for each cost. Pick a study to light it up; hover a dot for its run.</p>
      <div class="chips" id="chips"></div>
      <div id="pareto"></div>
      <div class="legend">
        <span class="dot" style="background:var(--focus)"></span> chosen study
        <span class="dot" style="background:var(--muted-mark)"></span> other studies
        <span class="dot" style="border:2px solid var(--ref);width:10px;height:10px"></span> heads of Part 1
        <svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" stroke="var(--text-primary)" stroke-width="1.5"/></svg> front
      </div>
    </section>
    <section class="card">
      <h2>Best accuracy per study, per band of FLOPs</h2>
      <p class="hint">Where each study spent its cost, and what it reached there. Darker is higher accuracy; hover a cell for its best run, click a study to open its tab.</p>
      <div id="heat"></div>
    </section>
    </div>`;
  const chips = DATA.studies.map((s, i) => s.runs.length ?
    `<button class="chip" data-i="${i}" aria-pressed="${i === focus}" title="${esc(s.name)}">${esc(s.label)}</button>` : "").join("");
  $("#chips").innerHTML = chips;
  $("#chips").addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b) return;
    focus = +b.dataset.i; for (const c of document.querySelectorAll(".chip")) c.setAttribute("aria-pressed", c === b); drawPareto(); });
  drawPareto(); drawHeat();
}

function drawPareto() {
  const el = $("#pareto"); const W = Math.max(640, el.clientWidth), H = 440;
  const m = {l: 56, r: 24, t: 14, b: 44};
  const all = [...RUNS, ...DATA.refs.map(r => ({...r, ref: true}))];
  const accs = all.map(p => p.acc), fl = all.map(p => p.flops);
  const x0 = Math.log10(Math.min(...fl) * 0.85), x1 = Math.log10(Math.max(...fl) * 1.15);
  const y0 = Math.floor(Math.min(...accs) * 20) / 20, y1 = Math.ceil(Math.max(...accs) * 50) / 50 + 0.005;
  const X = f => m.l + (Math.log10(f) - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = a => m.t + (1 - (a - y0) / (y1 - y0)) * (H - m.t - m.b);
  let g = "";
  for (let a = Math.ceil(y0 * 20) / 20; a <= y1 + 1e-9; a += 0.05) {
    g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(a)}" y2="${Y(a)}"/>
          <text x="${m.l - 8}" y="${Y(a) + 4}" text-anchor="end">${a.toFixed(2)}</text>`;
  }
  for (const d of [1e4, 2e4, 3e4, 5e4, 1e5, 2e5, 3e5, 5e5, 1e6]) {
    if (Math.log10(d) < x0 || Math.log10(d) > x1) continue;
    g += `<line class="gridline" x1="${X(d)}" x2="${X(d)}" y1="${m.t}" y2="${H - m.b}"/>
          <text x="${X(d)}" y="${H - m.b + 16}" text-anchor="middle">${fmtK(d)}</text>`;
  }
  g += `<text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">FLOPs per image (log scale) · better is up and to the left</text>
        <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">validation accuracy</text>`;
  const fr = front(all);
  const steps = fr.map((p, i) => (i ? `H${X(p.flops)}V${Y(p.acc)}` : `M${X(p.flops)},${Y(p.acc)}`)).join("") + `H${W - m.r}`;
  g += `<path d="${steps}" fill="none" stroke="var(--text-primary)" stroke-width="1.5" stroke-opacity=".7"/>`;
  const order = [...all].sort((a, b) => (a.study === focus) - (b.study === focus));
  let dots = "";
  order.forEach(p => {
    const on = p.study === focus, cx = X(p.flops), cy = Y(p.acc);
    const idx = all.indexOf(p);
    if (p.ref) dots += `<circle cx="${cx}" cy="${cy}" r="5" fill="var(--surface-1)" stroke="var(--ref)" stroke-width="2" data-i="${idx}"/>`;
    else dots += `<circle cx="${cx}" cy="${cy}" r="${on ? 5 : 4}" fill="${on ? "var(--focus)" : "var(--muted-mark)"}" stroke="var(--surface-1)" stroke-width="2" data-i="${idx}"/>`;
  });
  for (const p of fr) dots += `<circle cx="${X(p.flops)}" cy="${Y(p.acc)}" r="8" fill="none" stroke="var(--text-primary)" stroke-width="1.2" pointer-events="none"/>`;
  el.innerHTML = `<svg width="100%" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto plot">${g}${dots}</svg>`;
  el.querySelector("svg").addEventListener("mousemove", ev => {
    const c = ev.target.closest("circle[data-i]"); if (!c) return hideTip();
    const p = all[+c.dataset.i]; const onFront = fr.includes(p) ? " · <b>on the front</b>" : "";
    showTip(ev, p.ref
      ? `<b>${esc(p.label)}</b>${onFront}<br>accuracy <b>${p.acc.toFixed(3)}</b><br><span class="k">FLOPs</span> ${fmtInt(p.flops)} · <span class="k">params</span> ${fmtInt(p.params)}`
      : `<b>${esc(p.label)}</b> · trial ${p.n}${onFront}<br><span class="k">${esc(p.name)}</span><br>accuracy <b>${p.acc.toFixed(3)}</b><br><span class="k">FLOPs</span> ${fmtInt(p.flops)} · <span class="k">params</span> ${fmtInt(p.params)}${settings(p.set) ? `<br><span class="k">${esc(settings(p.set))}</span>` : ""}`);
  });
  el.querySelector("svg").addEventListener("mouseleave", hideTip);
}

const BANDS = [0, 2e4, 3e4, 5e4, 1e5, 2e5, 3e5, 5e5, Infinity];
const bandName = i => BANDS[i + 1] === Infinity ? `≥ ${fmtK(BANDS[i])}` : i === 0 ? `< ${fmtK(BANDS[1])}` : `${fmtK(BANDS[i])}–${fmtK(BANDS[i + 1])}`;
function drawHeat() {
  const used = BANDS.slice(0, -1).map((_, i) => RUNS.some(r => r.flops >= BANDS[i] && r.flops < BANDS[i + 1]));
  const cols = used.map((u, i) => u ? i : -1).filter(i => i >= 0);
  const rows = DATA.studies.map((s, i) => ({s, i})).filter(({s}) => s.runs.length);
  const best = (si, b) => RUNS.filter(r => r.study === si && r.flops >= BANDS[b] && r.flops < BANDS[b + 1]).sort((a, c) => c.acc - a.acc)[0];
  const vals = rows.flatMap(({i}) => cols.map(b => best(i, b))).filter(Boolean).map(r => r.acc);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const steps = [1, 2, 3, 4, 5, 6, 7];
  const shade = a => steps[Math.min(6, Math.floor((a - lo) / (hi - lo + 1e-9) * 7))];
  let h = `<div class="heat" style="grid-template-columns: max-content repeat(${cols.length}, minmax(64px, 1fr))"><div></div>`;
  h += cols.map(b => `<div class="h">${bandName(b)}</div>`).join("");
  for (const {s, i} of rows) {
    h += `<div class="r" data-tab="s${i + 1}" title="${esc(s.name)}">${esc(s.label)} <span style="color:var(--text-secondary)">· ${esc(s.name.replace(/^paul-/, ""))}</span></div>`;
    for (const b of cols) {
      const r = best(i, b);
      if (!r) { h += `<div class="c empty"></div>`; continue; }
      const k = shade(r.acc);
      h += `<div class="c" data-s="${i}" data-b="${b}" style="background:var(--seq-${k});color:${k >= 4 ? "#fff" : "var(--text-primary)"}">${r.acc.toFixed(3)}</div>`;
    }
  }
  h += `</div><div class="legend">accuracy ${lo.toFixed(2)} <span class="ramp">${steps.map(k => `<span style="background:var(--seq-${k})"></span>`).join("")}</span> ${hi.toFixed(2)}
        · <span class="c empty" style="display:inline-block;width:22px;height:12px;border:1px dashed var(--grid)"></span> no runs in that band</div>`;
  $("#heat").innerHTML = h;
  $("#heat").addEventListener("click", e => { const r = e.target.closest(".r"); if (r) location.hash = r.dataset.tab; });
  $("#heat").addEventListener("mousemove", e => {
    const c = e.target.closest(".c[data-s]"); if (!c) return hideTip();
    const r = best(+c.dataset.s, +c.dataset.b);
    const n = RUNS.filter(x => x.study === +c.dataset.s && x.flops >= BANDS[+c.dataset.b] && x.flops < BANDS[+c.dataset.b + 1]).length;
    showTip(e, `<b>${esc(r.label)}</b> · ${bandName(+c.dataset.b)} FLOPs<br>best accuracy <b>${r.acc.toFixed(3)}</b> of ${n} run${n === 1 ? "" : "s"}<br><span class="k">trial ${r.n} · ${fmtInt(r.flops)} FLOPs</span>${settings(r.set) ? `<br><span class="k">${esc(settings(r.set))}</span>` : ""}`);
  });
  $("#heat").addEventListener("mouseleave", hideTip);
}

// ---------- a study's tab ----------
let view = "words";
const fmtVal = v => typeof v === "number" && !Number.isInteger(v)
  ? String(+v.toPrecision(4)) : String(v);
function bestCard(s) {
  const b = s.best;
  if (!b) return `<section class="card"><h2>Settings of the best run</h2>
    <p class="empty-note">No runs yet, so no best run.</p></section>`;
  const keys = Object.keys(b.config);
  const searched = keys.filter(k => s.searched.includes(k));
  const fixed = keys.filter(k => !s.searched.includes(k));
  const row = (k, on) => `<tr${on ? ' class="on"' : ""}><td>${esc(k)}</td><td><b>${esc(fmtVal(b.config[k]))}</b></td>
    <td>${on ? '<span class="tag">searched</span>' : '<span class="k">fixed</span>'}</td></tr>`;
  const note = "expert" in b.config
    ? `<p class="hint" style="margin-top:8px">The setting <b>expert</b> sets the width of every expert and whether they share one classifier; <b>shared_classifier</b> below shows the value in <code>SPACE</code>, which <b>expert</b> overrides.</p>` : "";
  const trained = b.epochs ? ` · trained ${b.epochs} epoch${b.epochs === 1 ? "" : "s"}, best at epoch ${b.best_epoch}` : "";
  const secs = b.seconds ? ` · ${Math.round(b.seconds)} s of training` : "";
  const rerun = b.rerun != null ? ` · rerun as the winner: <b>${b.rerun.toFixed(3)}</b>` : "";
  return `<section class="card">
    <h2>Settings of the best run</h2>
    <p class="hint">Trial ${b.n}, accuracy <b>${b.acc.toFixed(3)}</b>${trained}${secs}${rerun}. The searched settings are what this study's search chose; the fixed ones were the same in every run.</p>
    <table class="settings"><thead><tr><th>setting</th><th>value</th><th></th></tr></thead><tbody>
    ${searched.map(k => row(k, true)).join("")}${fixed.map(k => row(k, false)).join("")}
    </tbody></table>${note}</section>`;
}
function renderStudy(i) {
  const s = DATA.studies[i];
  const runs = [...s.runs].sort((a, b) => b.acc - a.acc);
  const top = runs[0];
  const parent = DATA.studies.find(o => o.idea_name && o.idea_name === s.parent);
  const keys = s.searched.length ? s.searched : [];
  $("#main").innerHTML = `
    <section class="card">
      <h2>${esc(s.label)} · ${esc(s.name)}</h2>
      <p class="hint">${s.idea_name ? `idea <b>${esc(s.idea_name)}</b>` : "not run yet"}${s.parent ? ` · builds on ${parent ? `<a href="#s${DATA.studies.indexOf(parent) + 1}">${esc(parent.label)}</a> (${esc(s.parent)})` : esc(s.parent)}` : ""}</p>
      <dl>
        <dt>Idea</dt><dd>${esc(s.idea) || "–"}</dd>
        <dt>Expects</dt><dd>${esc(s.expects) || "–"}</dd>
        <dt>Searched</dt><dd>${esc(keys.join(", ")) || "–"}</dd>
        <dt>Runs</dt><dd>${runs.length}${top ? ` · best <b>${top.acc.toFixed(3)}</b> at ${fmtInt(top.flops)} FLOPs, ${fmtInt(top.params)} parameters` : ""}</dd>
      </dl>
    </section>
    <section class="card">
      <h2>Design</h2>
      <div class="seg" role="group" aria-label="drawing">
        <button data-v="words" aria-pressed="${view === "words"}">In words</button>
        <button data-v="math" aria-pressed="${view === "math"}">As formulas</button>
      </div>
      <div class="drawing" id="drawing"></div>
    </section>
    ${bestCard(s)}
    <section class="card">
      <h2>Best runs</h2>
      ${runs.length ? `<table><thead><tr><th>trial</th><th class="num">accuracy</th><th class="num">FLOPs</th><th class="num">parameters</th>${keys.map(k => `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>
      ${runs.slice(0, 5).map(r => `<tr><td>${r.n}</td><td class="num">${r.acc.toFixed(3)}</td><td class="num">${fmtInt(r.flops)}</td><td class="num">${fmtInt(r.params)}</td>${keys.map(k => `<td>${esc(r.set[k])}</td>`).join("")}</tr>`).join("")}
      </tbody></table>` : `<p class="empty-note">No runs yet: start it with <code>make study LESSON=${DATA.lesson}</code>.</p>`}
    </section>`;
  const show = () => {
    const src = s[view];
    $("#drawing").innerHTML = src ? `<img alt="${esc(s.name)} ${view === "math" ? "as formulas" : "in words"}" src="${src}">`
      : `<p class="empty-note">No drawing yet: run <code>uv run scripts/draw_page_paul.py --lesson ${DATA.lesson}</code>.</p>`;
  };
  show();
  $(".seg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    view = b.dataset.v; for (const x of document.querySelectorAll(".seg button")) x.setAttribute("aria-pressed", x === b); show(); });
}

addEventListener("resize", () => { if ((location.hash || "#front") === "#front") drawPareto(); });
route();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lesson", type=int, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folder = folder_of(args.lesson)
    data = {
        "lesson": args.lesson,
        "studies": studies(args.lesson, folder),
        "refs": references(args.lesson),
    }
    out = args.out or Path(f"artefacts/dashboard/lesson{args.lesson}.html")
    out.parent.mkdir(parents=True, exist_ok=True)

    page = (
        PAGE.replace("__LESSON__", str(args.lesson))
        .replace("__WHEN__", html.escape(datetime.now().strftime("%d %b %Y, %H:%M")))
        .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )
    out.write_text(page, encoding="utf-8")
    n_runs = sum(len(s["runs"]) for s in data["studies"])
    print(f"{out}: {len(data['studies'])} studies, {n_runs} runs")


if __name__ == "__main__":
    main()
