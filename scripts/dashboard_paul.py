"""Write my dashboard of a lesson: one page with a tab per study and a front tab.

Run it from the root of the course repository, after a study has run or been drawn:

    uv run scripts/dashboard_paul.py --lesson 3

The front tab holds the Pareto plot of every run (accuracy against FLOPs per image)
and a heatmap of the best accuracy per study and per band of FLOPs; where the runs log
macro F1 (lesson 4; lesson 5's objective is accuracy, so it leaves F1 out: NO_F1), a
toggle switches both between validation accuracy and macro F1. The x-axis of the Pareto
plot switches between FLOPs per image, parameters and, where the runs log their rows per
epoch (lesson 5 on), the FLOPs of training. Every study gets a
tab with its idea, its expectation, its five best runs and its design, switchable
between the drawing in words (`model-<study>.html`, a diagram of the diagram kit of
`pages/huiswerk/diagram-kit.html`) and as formulas
(`model-<study>-math.svg`), both written by `draw_page_paul.py`. Between the
Visualisations tab and the first study stands "My focus": the studies that matter most
to me, as `focus.toml` in the lesson's exercises folder tells them (what a study
researches, how I got there, its design stage by stage with why each part works and the
literature behind it, what it found), with a heatmap of its runs. Then "Studies": one tab
with a dropdown to pick the study. "Notes": the why questions of every study, with their
answers, how sure each is, and my own explanation, from `notes.toml` beside `focus.toml`.
"All students": every run the class handed in for the lesson, read from the class
repository's main in the clone `../mads-runs` (fetched first; `class_runs`), as a Pareto
plot coloured by student, with a study to pick (its idea, expectation and runs) and a
sortable table of every study of the class. Last "Token/energy usage": the tokens of my
conversations with Claude Code in this repository (read from its logs in
`~/.claude/projects`), per day, switchable to estimates of the energy, CO2 and water they cost,
with the totals on top; beside them the energy my laptop spent running studies, and a
counter of both in days of an average Dutch household's electricity.

The page is written to `artefacts/dashboard/lesson<N>.html` (ignored by git), one file
with everything inside, so it opens in any browser without a server.
"""

import argparse
import ast
import base64
import html
import json
import os
import re
import subprocess
import tomllib
from datetime import datetime
from functools import cache
from pathlib import Path

import optuna

STORE = "sqlite:///artefacts/optuna/studies.db"  # the laptop's own store
# A store downloaded from Colab (COLAB.md): MADS_OPTUNA_ROOT names its folder. Its studies
# are read beside the laptop's; a study in both is read from the laptop.
COLAB_ROOT = os.environ.get("MADS_OPTUNA_ROOT", "").strip()
STORES = [STORE] + (
    [f"sqlite:///{Path(COLAB_ROOT).expanduser().as_posix()}/studies.db"]
    if COLAB_ROOT
    else []
)


@cache
def all_summaries() -> dict[str, tuple[optuna.study.StudySummary, str]]:
    """Every study of every store, by name, with the store it is read from."""
    found: dict[str, tuple[optuna.study.StudySummary, str]] = {}
    for url in STORES:
        for summary in optuna.get_all_study_summaries(url):
            found.setdefault(summary.study_name, (summary, url))
    return found


def storage_of(name: str) -> str:
    """The store that holds the study `name`; KeyError when none does."""
    return all_summaries()[name][1]


PREFIX = "paul-"


def folder_of(lesson: int) -> Path:
    found = sorted(Path("notebooks").glob(f"{lesson}_*/exercises"))
    if not found:
        raise SystemExit(f"no notebooks/{lesson}_*/exercises folder")
    return found[0]


def pending(folder: Path) -> dict | None:
    """The study in study.py, read from its text, for a study that has not run yet."""
    found: dict[str, str] = {}
    tree = ast.parse((folder / "study.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        target, value = node.targets[0].id, node.value
        if target == "IDEA" and isinstance(value, ast.Call) and value.args:
            value = value.args[0]  # Idea.of("...", builds_on=...)
        if target in ("STUDY", "IDEA", "EXPECTS"):
            try:
                found[target] = str(ast.literal_eval(value))
            except ValueError:
                continue
    if "STUDY" not in found:
        return None
    return {
        "name": found["STUDY"],
        "idea": found.get("IDEA", ""),
        "expects": found.get("EXPECTS", ""),
    }


def trials_of(name: str) -> list[optuna.trial.FrozenTrial]:
    study = optuna.load_study(study_name=name, storage=storage_of(name))
    return study.get_trials(states=[optuna.trial.TrialState.COMPLETE])


def config_of(t: optuna.trial.FrozenTrial) -> dict:
    """Every setting a run ran with, as it logged them."""
    config = t.user_attrs.get("config", {})
    return ast.literal_eval(config) if isinstance(config, str) else dict(config)


def curve(t: optuna.trial.FrozenTrial, key: str) -> list[float]:
    """A loss per epoch, rounded so the page stays small."""
    values = t.user_attrs.get(key)
    return [round(float(v), 4) for v in values] if isinstance(values, list) else []


def train_flops(t: optuna.trial.FrozenTrial) -> float | None:
    """What training a run cost: 3 x its FLOPs per image (a forward and a backward pass,
    the backward about twice the forward) x the rows of an epoch x the epochs that ran
    (the length of its curve, so a run patience stopped early costs less). None when the
    run did not log its rows per epoch (the lessons before 5)."""
    per = t.user_attrs.get("flops_per_image")
    rows = t.user_attrs.get("rows_per_epoch")
    epochs = len(curve(t, "train_loss"))
    if not (isinstance(per, int | float) and isinstance(rows, int | float) and epochs):
        return None
    return 3.0 * per * rows * epochs


# The lessons whose dashboard leaves macro F1 out: their objective is accuracy.
NO_F1 = {5}


def best_of(
    done: list[optuna.trial.FrozenTrial], runs_name: str, summaries: dict
) -> dict | None:
    """The best run of a study: every setting it ran with (the searched ones and the
    fixed ones, from the config it logged), how long it trained, and the winner's rerun."""
    if not done:
        return None
    t = max(done, key=lambda t: t.value if t.value is not None else -1.0)
    config = config_of(t)
    accuracy = t.user_attrs.get("accuracy")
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
        "epochs": len(accuracy) if isinstance(accuracy, list) else None,
        "best_epoch": accuracy.index(max(accuracy)) + 1
        if isinstance(accuracy, list)
        else None,
        "seconds": t.user_attrs.get("train_seconds"),
        "rerun": rerun,
    }


def inspirations(folder: Path) -> dict[str, dict]:
    """Where the idea of each study came from, what changed compared with the previous
    study and what it showed, as `inspiration.toml` in the lesson's exercises folder says:
    per study name a `source`, a `text`, `changed` and `showed`. Empty without it."""
    path = folder / "inspiration.toml"
    if not path.exists():
        return {}
    return {
        name: {k: str(v.get(k, "")) for k in ("source", "text", "changed", "showed")}
        for name, v in tomllib.loads(path.read_text(encoding="utf-8")).items()
    }


def focus(folder: Path) -> list[dict]:
    """The studies that matter most to me, as `focus.toml` in the lesson's exercises
    folder writes them up: per study name its question, the road to it, its design, its
    findings and its references. Empty without it."""
    path = folder / "focus.toml"
    if not path.exists():
        return []
    return [
        {"name": name, **v}
        for name, v in tomllib.loads(path.read_text(encoding="utf-8")).items()
    ]


# Where Claude Code keeps the log of every conversation, one folder per repository.
CLAUDE_LOGS = Path.home() / ".claude" / "projects"
# The token kinds of a reply, as its `usage` names them.
KINDS = {
    "output": "output_tokens",
    "input": "input_tokens",
    "cache_write": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
}
# The energy of a token is not published. Estimates for large models run from about 0.1
# to 2 Wh per 1,000 output tokens (Epoch AI 2025; Microsoft Research 2025: median 0.31 Wh
# per query). The other kinds are weighted to an output token by Anthropic's price list,
# as a stand-in for their compute: input 1/5, a cache write 1.25 x input, a cache read
# 0.1 x input.
WH_PER_1K_OUTPUT = {"low": 0.1, "mid": 0.5, "high": 2.0}
WEIGHT = {"output": 1.0, "input": 0.2, "cache_write": 0.25, "cache_read": 0.02}
# What a study of two hours costs on my laptop, as measured on 12 Dec: about 50 W.
STUDY_WH = 50 * 2
# CO2 per kWh of the grid that powers the data centre: the US grid of 2024 (Ember: 0.384)
# in the middle; a grid of mostly renewables and one of mostly gas and coal at the ends.
CO2_KG_PER_KWH = {"low": 0.1, "mid": 0.38, "high": 0.6}
# Water per kWh, cooling on site plus the water of making the electricity: Microsoft's
# data centres run from 1.8 to 12 L/kWh (Li, Yang, Islam & Ren, Making AI Less Thirsty,
# 2023, as the OECD cites it); 4 in the middle.
WATER_L_PER_KWH = {"low": 1.8, "mid": 4.0, "high": 12.0}
# My laptop while it runs a study, the whole machine: about 50 W, measured on 12 Dec from
# how fast the battery emptied.
LAPTOP_W = 50
# An average Dutch home used 1,727 kWh of electricity in 2024 (net, after its own solar
# panels; CBS/PBL, De energierekening januari 2025): 4.73 kWh a day. Gas is left out.
HOUSEHOLD_KWH_PER_DAY = 1727 / 366


def laptop_usage() -> dict:
    """The hours my laptop spent training the trials of my studies, of every lesson (the
    search and its `-runs`), per day the trial started and per lesson, from the Optuna
    store. Notebook runs and the time between trials are left out. In the Colab store
    only the studies that ran on Windows count (its budget names the machine; a `-runs`
    study goes by its search)."""
    days: dict[str, float] = {}
    lessons: dict[str, float] = {}
    for storage in STORES:
        summaries = optuna.get_all_study_summaries(storage)
        machines = {
            x.study_name: x.user_attrs.get("budget", {}).get("machine", "")
            for x in summaries
        }
        for summary in summaries:
            name = summary.study_name
            if f"-study-{PREFIX}" not in name:
                continue
            machine = machines.get(name.removesuffix("-runs"), "")
            if storage != STORE and not machine.startswith("Windows"):
                continue
            add_laptop_hours(storage, name, days, lessons)
    return {
        "days": [{"day": d, "hours": h} for d, h in sorted(days.items())],
        "lessons": dict(sorted(lessons.items(), key=lambda kv: int(kv[0]))),
        "watts": LAPTOP_W,
    }


def add_laptop_hours(
    storage: str, name: str, days: dict[str, float], lessons: dict[str, float]
) -> None:
    """Add the training hours of the trials of one study to `days` and `lessons`."""
    lesson = name.split("-")[0].removeprefix("lesson")
    study = optuna.load_study(study_name=name, storage=storage)
    for t in study.get_trials(deepcopy=False):
        if t.datetime_start is None or t.datetime_complete is None:
            continue
        hours = (t.datetime_complete - t.datetime_start).total_seconds() / 3600
        day = t.datetime_start.strftime("%Y-%m-%d")
        days[day] = days.get(day, 0.0) + hours
        lessons[lesson] = lessons.get(lesson, 0.0) + hours


def token_usage() -> dict:
    """The tokens of every reply of Claude Code in this repository, summed per day and per
    kind, from the conversation logs. A reply is logged once per block of its content,
    with the same `usage`: it is counted once, by its message and request id."""
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(Path.cwd().resolve()))
    folder = CLAUDE_LOGS / slug
    if not folder.exists():
        return {"days": [], "sessions": 0}
    seen: set[tuple] = set()
    days: dict[str, dict] = {}
    sessions = 0
    for log in sorted(folder.rglob("*.jsonl")):
        sessions += "subagents" not in log.parts
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = entry.get("message")
            if entry.get("type") != "assistant" or not isinstance(message, dict):
                continue
            usage = message.get("usage")
            key = (message.get("id"), entry.get("requestId"))
            if not isinstance(usage, dict) or key in seen:
                continue
            seen.add(key)
            day = days.setdefault(
                str(entry.get("timestamp", ""))[:10],
                {"replies": 0, **dict.fromkeys(KINDS, 0)},
            )
            day["replies"] += 1
            for kind, field in KINDS.items():
                day[kind] += int(usage.get(field) or 0)
    return {
        "days": [{"day": d, **v} for d, v in sorted(days.items()) if d],
        "sessions": sessions,
        "wh_per_1k": WH_PER_1K_OUTPUT,
        "weight": WEIGHT,
        "study_wh": STUDY_WH,
        "co2": CO2_KG_PER_KWH,
        "water": WATER_L_PER_KWH,
        "laptop": laptop_usage(),
        "household_kwh": HOUSEHOLD_KWH_PER_DAY,
    }


def notes(folder: Path) -> list[dict]:
    """The why questions of my studies with their answers, as `notes.toml` in the lesson's
    exercises folder writes them: per study name a list of notes, each a question `q`, an
    answer `a`, how `sure` it is, and my own explanation `mine` or prediction `predicted`
    when I gave one. Empty without it."""
    path = folder / "notes.toml"
    if not path.exists():
        return []
    return [
        {"name": name, "notes": v.get("notes", [])}
        for name, v in tomllib.loads(path.read_text(encoding="utf-8")).items()
    ]


def scores(t: optuna.trial.FrozenTrial) -> dict:
    """A run's validation accuracy and macro F1, at the epoch it kept: from `metrics`
    when the run logged them, else its objective as accuracy (the lessons before 4)."""
    m = t.user_attrs.get("metrics")
    m = m if isinstance(m, dict) else {}
    acc, f1 = m.get("accuracy"), m.get("macro_f1")
    return {
        "acc": acc if isinstance(acc, int | float) else t.value,
        "f1": f1 if isinstance(f1, int | float) else None,
    }


def studies(lesson: int, folder: Path) -> list[dict]:
    summaries = {
        s.study_name: s
        for s, _ in all_summaries().values()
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
                    **scores(t),
                    "flops": t.user_attrs.get("flops_per_image"),
                    "train": train_flops(t),
                    "params": t.user_attrs.get("n_params"),
                    "set": {k: t.params[k] for k in searched if k in t.params},
                    "cfg": config_of(t),
                    "tl": curve(t, "train_loss"),
                    "vl": curve(t, "test_loss"),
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
    inspiration = inspirations(folder)
    for i, s in enumerate(out, 1):
        s["label"] = f"Study {i}"
        s["inspiration"] = inspiration.get(s["name"])
        # in words: the diagram of the diagram kit, as html; as formulas: the svg
        words = folder / f"model-{s['name']}.html"
        s["words"] = words.read_text(encoding="utf-8") if words.exists() else ""
        math = folder / f"model-{s['name']}-math.svg"
        s["math"] = (
            "data:image/svg+xml;base64," + base64.b64encode(math.read_bytes()).decode()
            if math.exists()
            else ""
        )
    return out


def kit_assets() -> str:
    """The diagram kit (`pages/assets/nn-kit.css` and `nn-kit.js`), inlined, so the
    `<nn-flow>` of a drawing in words draws on the dashboard."""
    assets = Path(__file__).resolve().parent.parent / "pages" / "assets"
    css = (assets / "nn-kit.css").read_text(encoding="utf-8")
    js = (assets / "nn-kit.js").read_text(encoding="utf-8")
    return f"<style>{css}</style><script>{js}</script>"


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
                **scores(t),
                "flops": t.user_attrs.get("flops_per_image"),
                "params": t.user_attrs.get("n_params"),
            }
        )
    return out


RUNS_REPO = Path(__file__).resolve().parents[1].parent / "mads-runs"  # the class clone
LESSON_PATH = re.compile(r"lesson(\d+)/([^/]+)/[^/]+\.json")


def runs_git(*args: str, data: bytes | None = None) -> bytes:
    """`git` in the clone of the class runs repository; its output, or b"" if it fails."""
    done = subprocess.run(
        ["git", "-C", str(RUNS_REPO), *args],
        input=data,
        capture_output=True,
        check=False,
    )
    return done.stdout if done.returncode == 0 else b""


def class_runs(lesson: int) -> list[dict]:
    """Every finished run of the class in this lesson, as the class repository's main holds
    them (`lesson<N>/<student>/<run_id>.json`, the files `collect_runs.py` reads), with
    who ran it, its study and idea, its score, its costs and its settings. The branch is
    fetched first (kept as it was when offline), and every file is read in one
    `git cat-file --batch`, without building an Optuna store: that is what keeps this
    fast where the class page is slow."""
    if not RUNS_REPO.is_dir():
        return []
    remote = "upstream" if runs_git("remote").split().count(b"upstream") else "origin"
    ref = f"refs/remotes/{remote}/main"
    runs_git("fetch", "--quiet", remote, f"+refs/heads/main:{ref}")
    listed = runs_git("ls-tree", "-r", "--full-tree", ref, f"lesson{lesson}/")
    blobs = []
    for line in listed.decode(errors="replace").splitlines():
        meta, path = line.split("\t", 1)
        m = LESSON_PATH.fullmatch(path)
        if m and int(m.group(1)) == lesson:
            blobs.append(meta.split()[2])
    if not blobs:
        return []
    raw = runs_git("cat-file", "--batch", data="\n".join(blobs).encode() + b"\n")
    out, at = [], 0
    while at < len(raw):
        head_end = raw.index(b"\n", at)
        size = int(raw[at:head_end].split()[2])
        body = raw[head_end + 1 : head_end + 1 + size]
        at = head_end + 2 + size
        try:
            run = class_run(json.loads(body))
        except (ValueError, KeyError, TypeError):
            continue
        if run:
            out.append(run)
    return out


def class_run(sub: dict) -> dict | None:
    """One submitted run as a point of the "All students" tab, or None if it did not
    finish or has no score or cost."""
    run = sub["run"]
    attrs, study = run.get("attrs", {}), run.get("study", {}).get("attrs", {})
    if run.get("status") != "COMPLETE":
        return None
    metrics = attrs.get("metrics") or {}
    acc = metrics.get("accuracy", run.get("value"))
    flops = attrs.get("flops_per_image")
    if acc is None or not flops:
        return None
    epochs_run = len(attrs.get("train_loss") or [])
    rows = attrs.get("rows_per_epoch")
    config = attrs.get("config") if isinstance(attrs.get("config"), dict) else {}
    setting = {
        k: float(f"{v:.3g}") if isinstance(v, float) else v
        for k, v in {**config, **run.get("params", {})}.items()
    }
    setting.pop("dataset", None)
    experiment = run.get("experiment", "")
    handed_out = bool(re.fullmatch(r"lesson\d+-notebook(-runs)?", experiment))
    # the reruns of a study (its baseline and winner) stand in "<experiment>-runs"
    own = re.sub(r"^lesson\d+-study-|-runs$", "", experiment)
    return {
        "who": sub["student"],
        "study": study.get("study") or ("handed-out notebook" if handed_out else own),
        "idea": study.get("idea", ""),
        "idea_name": study.get("idea_name", ""),
        "parents": study.get("idea_parents", ""),
        "expects": study.get("expects", ""),
        "searched": study.get("searched_axes", ""),
        "role": attrs.get("role", "trial"),
        "n": run.get("run_name", ""),
        "acc": round(float(acc), 4),
        "flops": int(flops),
        "params": attrs.get("n_params"),
        "train": 3 * int(flops) * int(rows) * epochs_run
        if rows and epochs_run
        else None,
        "epochs": epochs_run or None,
        "set": setting,
    }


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
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface-0: #111111; --surface-1: #191919; --line: #2e2e2e;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626;
    --muted-mark: #4a4a4a; --focus: #338ced; --ref: #efefef;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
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
.controls { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; color: var(--text-secondary); font-size: 13px; }
.controls select { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--line); border-radius: 6px; padding: 3px 6px; margin-left: 4px; }
.empty-note { color: var(--text-secondary); font-style: italic; }
.settings { max-width: 560px; }
.settings tr.on td { background: color-mix(in srgb, var(--focus) 8%, transparent); }
.settings td:first-child { padding-left: 8px; }
.tag { font-size: 11px; color: var(--focus); border: 1px solid var(--focus); border-radius: 10px; padding: 0 7px; }
.k { color: var(--text-secondary); font-size: 12px; }
.row2 { display: grid; grid-template-columns: 1fr; gap: 18px; }
.drawing .kit-drawing h4, .drawing .kit-idea { display: none; }
.drawing .kit-note { font-size: 12px; color: var(--text-secondary); }
.focus-cols { display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 16px; align-items: start; }
.focus-cols > div { min-width: 0; }
.focus-cols .heat { overflow-x: auto; }
.focus-cols[style*="--n:2"] .stages td.shape, .focus-cols[style*="--n:2"] .stages td:first-child { white-space: normal; width: 7em; }
@media (max-width: 900px) { .focus-cols { grid-template-columns: minmax(0, 1fr); } }
.focus-head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.road { list-style: none; margin: 0; padding: 0; border-left: 2px solid var(--line); }
.road li { position: relative; padding: 0 0 12px 18px; }
.road li::before { content: ""; position: absolute; left: -6px; top: 6px; width: 10px; height: 10px;
  border-radius: 50%; background: var(--surface-1); border: 2px solid var(--muted-mark); }
.road li.here::before { background: var(--focus); border-color: var(--focus); }
.road a { color: var(--text-primary); font-weight: 600; }
.stages td { vertical-align: top; font-size: 13px; padding-right: 14px; }
.stages td:first-child { font-weight: 600; white-space: nowrap; }
.stages td.shape { white-space: nowrap; font-variant-numeric: tabular-nums; color: var(--text-secondary); }
.stages td.why { color: var(--text-primary); }
.ref { color: var(--focus); text-decoration: none; font-size: 11px; vertical-align: super; }
.refs { padding-left: 22px; font-size: 13px; } .refs li { margin-bottom: 4px; }
.refs a { color: var(--focus); word-break: break-all; }
.findings li { margin-bottom: 8px; }
.quote { border-left: 3px solid var(--focus); padding: 4px 12px; margin: 10px 0 0; color: var(--text-secondary); }
</style>
__KIT__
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
const fmtK = f => f >= 1e12 ? +(f/1e12).toPrecision(3) + "T" : f >= 1e9 ? +(f/1e9).toPrecision(3) + "G" : f >= 1e6 ? (f/1e6).toFixed(2) + "M" : f >= 1e3 ? (f/1e3).toFixed(f < 1e4 ? 1 : 0) + "k" : String(f);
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
// the cost on the x-axis of the Pareto plot: FLOPs per image, or parameters
let costKey = "flops";
const COST = {
  flops: {title: "FLOPs per image", axis: "FLOPs per image (log scale)"},
  params: {title: "parameters", axis: "parameters (log scale)"},
  train: {title: "FLOPs of training", axis: "FLOPs of training: 3 × FLOPs per image × rows per epoch × epochs run (log scale)"},
};
const HAS_TRAIN = RUNS.some(r => r.train);
// the score on the y-axis of the front page: validation accuracy, or macro F1 where the
// runs logged it (lesson 4 on); macro F1 first there, since it is the objective
const HAS_F1 = RUNS.some(r => r.f1 != null);
let yKey = HAS_F1 ? "f1" : "acc";
const YS = {
  acc: {name: "validation accuracy", axis: "validation accuracy"},
  f1: {name: "macro F1", axis: "validation macro F1"},
};
function front(points, key = "flops") {
  const sorted = [...points].sort((a, b) => a[key] - b[key] || b[yKey] - a[yKey]);
  const out = []; let best = -1;
  for (const p of sorted) if (p[yKey] > best) { out.push(p); best = p[yKey]; }
  return out;
}

// ---------- tabs ----------
const tabs = [{id: "front", title: "Front page"}, {id: "viz", title: "Visualisations"},
  ...(DATA.focus.length ? [{id: "focus", title: "My focus"}] : []),
  {id: "studies", title: "Studies"}, ...(DATA.notes.length ? [{id: "notes", title: "Notes"}] : []),
  {id: "class", title: "All students"}, {id: "tokens", title: "Token/energy usage"}];
// a study is #s<N>, shown on the Studies tab; #studies shows the one picked last
let picked = Math.max(0, DATA.studies.findLastIndex(s => s.runs.length));
function route() {
  const id = (location.hash || "#front").slice(1);
  const study = /^s\d+$/.test(id) && DATA.studies[+id.slice(1) - 1] ? +id.slice(1) - 1 : null;
  const known = study != null ? "studies" : tabs.some(t => t.id === id) ? id : "front";
  for (const b of document.querySelectorAll("nav button")) b.setAttribute("aria-selected", b.dataset.id === known);
  hideTip();
  if (study != null) picked = study;
  if (known === "front") renderFront(); else if (known === "viz") renderViz(); else if (known === "focus") renderFocus();
  else if (known === "tokens") renderTokens(); else if (known === "class") renderClass(); else if (known === "notes") renderNotes(); else if (DATA.studies.length) renderStudy(picked);
  else $("#main").innerHTML = `<p class="empty-note">No studies yet.</p>`;
}
$("#tabs").innerHTML = tabs.map(t => `<button role="tab" data-id="${t.id}">${esc(t.title)}</button>`).join("");
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
  location.hash = b.dataset.id === "studies" ? "s" + (picked + 1) : b.dataset.id; });
addEventListener("hashchange", route);

// ---------- front page ----------
let focus = DATA.studies.findLastIndex(s => s.runs.length);
function renderFront() {
  $("#main").innerHTML = `
    <div class="row2">
    <section class="card">
      <h2 id="paretotitle">Pareto front: ${YS[yKey].name} against ${COST[costKey].title}</h2>
      <p class="hint">Every run is a dot. Pick a study: its runs light up, and the solid line is the front as it stood after that study (the best ${YS[yKey].name} for each cost among the studies up to it); the dashed line is the front of all studies. Hover a dot for its run.</p>
      <div class="controls" style="display:grid;grid-template-columns:max-content max-content;gap:8px 14px">
        <span>cost on the x-axis</span><span class="seg" id="costseg" style="margin:0">
        <button data-c="flops" aria-pressed="${costKey === "flops"}">FLOPs per image</button>
        <button data-c="params" aria-pressed="${costKey === "params"}">parameters</button>${HAS_TRAIN ? `
        <button data-c="train" aria-pressed="${costKey === "train"}">FLOPs of training</button>` : ""}</span>
        ${HAS_F1 ? `<span>score on the y-axis</span><span class="seg" id="yseg" style="margin:0">
        <button data-y="acc" aria-pressed="${yKey === "acc"}">validation accuracy</button>
        <button data-y="f1" aria-pressed="${yKey === "f1"}">macro F1</button></span>` : ""}</div>
      <div class="chips" id="chips"></div>
      <div id="pareto"></div>
      <div class="legend">
        <span class="dot" style="background:var(--focus)"></span> chosen study
        <span class="dot" style="background:var(--muted-mark)"></span> other studies
        <span class="dot" style="border:2px solid var(--ref);width:10px;height:10px"></span> heads of Part 1
        <svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" stroke="var(--text-primary)" stroke-width="1.5"/></svg> front up to the chosen study
        <svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" stroke="var(--text-secondary)" stroke-width="1.2" stroke-dasharray="4 4"/></svg> front of all studies
        <span class="dot" style="background:var(--muted-mark);opacity:.35"></span> later studies
      </div>
    </section>
    <section class="card">
      <h2>Best ${YS[yKey].name} per study, per band of FLOPs</h2>
      <p class="hint">Where each study spent its cost, and what it reached there. Darker is higher ${YS[yKey].name}; hover a cell for its best run, click a study to open its tab.</p>
      <div id="heat"></div>
    </section>
    </div>`;
  const chips = DATA.studies.map((s, i) => s.runs.length ?
    `<button class="chip" data-i="${i}" aria-pressed="${i === focus}" title="${esc(s.name)}">${esc(s.label)}</button>` : "").join("");
  $("#chips").innerHTML = chips;
  $("#chips").addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b) return;
    focus = +b.dataset.i; for (const c of document.querySelectorAll(".chip")) c.setAttribute("aria-pressed", c === b); drawPareto(); });
  $("#costseg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    costKey = b.dataset.c; for (const x of document.querySelectorAll("#costseg button")) x.setAttribute("aria-pressed", x === b);
    $("#paretotitle").textContent = `Pareto front: ${YS[yKey].name} against ${COST[costKey].title}`; drawPareto(); });
  if (HAS_F1) $("#yseg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    yKey = b.dataset.y; renderFront(); });
  drawPareto(); drawHeat();
}

function drawPareto() {
  const el = $("#pareto"); const W = Math.max(640, el.clientWidth), H = 440;
  const m = {l: 56, r: 24, t: 14, b: 44};
  const all = [...RUNS, ...DATA.refs.map(r => ({...r, ref: true}))].filter(p => p[costKey] > 0 && p[yKey] != null);
  const accs = all.map(p => p[yKey]), fl = all.map(p => p[costKey]);
  const x0 = Math.log10(Math.min(...fl) * 0.85), x1 = Math.log10(Math.max(...fl) * 1.15);
  const y0 = Math.floor(Math.min(...accs) * 20) / 20, y1 = Math.ceil(Math.max(...accs) * 50) / 50 + 0.005;
  const X = f => m.l + (Math.log10(f) - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = a => m.t + (1 - (a - y0) / (y1 - y0)) * (H - m.t - m.b);
  let g = "";
  for (let a = Math.ceil(y0 * 20) / 20; a <= y1 + 1e-9; a += 0.05) {
    g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(a)}" y2="${Y(a)}"/>
          <text x="${m.l - 8}" y="${Y(a) + 4}" text-anchor="end">${a.toFixed(2)}</text>`;
  }
  const ticks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].flatMap(e => [1, 2, 3, 5].map(f => f * 10 ** e));
  for (const d of ticks) {
    if (Math.log10(d) < x0 || Math.log10(d) > x1) continue;
    g += `<line class="gridline" x1="${X(d)}" x2="${X(d)}" y1="${m.t}" y2="${H - m.b}"/>
          <text x="${X(d)}" y="${H - m.b + 16}" text-anchor="middle">${fmtK(d)}</text>`;
  }
  g += `<text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">${COST[costKey].axis} · better is up and to the left</text>
        <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">${YS[yKey].axis}</text>`;
  // the front as it stood after the chosen study: the heads of Part 1 and the studies up to it
  const upto = all.filter(p => p.ref || p.study <= focus);
  const fr = front(upto, costKey), whole = front(all, costKey);
  const later = whole.some(p => !fr.includes(p));
  const stair = pts => pts.map((p, i) => (i ? `H${X(p[costKey])}V${Y(p[yKey])}` : `M${X(p[costKey])},${Y(p[yKey])}`)).join("") + `H${W - m.r}`;
  if (later) g += `<path d="${stair(whole)}" fill="none" stroke="var(--text-secondary)" stroke-width="1.2" stroke-dasharray="4 4" stroke-opacity=".8"/>`;
  g += `<path d="${stair(fr)}" fill="none" stroke="var(--text-primary)" stroke-width="1.5" stroke-opacity=".8"/>`;
  const order = [...all].sort((a, b) => (a.study === focus) - (b.study === focus));
  let dots = "";
  order.forEach(p => {
    const on = p.study === focus, cx = X(p[costKey]), cy = Y(p[yKey]);
    const idx = all.indexOf(p);
    if (p.ref) dots += `<circle cx="${cx}" cy="${cy}" r="5" fill="var(--surface-1)" stroke="var(--ref)" stroke-width="2" data-i="${idx}"/>`;
    else dots += `<circle cx="${cx}" cy="${cy}" r="${on ? 5 : 4}" fill="${on ? "var(--focus)" : "var(--muted-mark)"}"${p.study > focus ? ' fill-opacity=".35"' : ""} stroke="var(--surface-1)" stroke-width="2" data-i="${idx}"/>`;
  });
  for (const p of fr) dots += `<circle cx="${X(p[costKey])}" cy="${Y(p[yKey])}" r="8" fill="none" stroke="var(--text-primary)" stroke-width="1.2" pointer-events="none"/>`;
  el.innerHTML = `<svg width="100%" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto plot">${g}${dots}</svg>`;
  el.querySelector("svg").addEventListener("mousemove", ev => {
    const c = ev.target.closest("circle[data-i]"); if (!c) return hideTip();
    const p = all[+c.dataset.i];
    const onFront = fr.includes(p) ? ` · <b>on the front up to ${esc(DATA.studies[focus].label)}</b>` : !p.ref && p.study > focus ? " · <span class=\"k\">a later study</span>" : "";
    showTip(ev, p.ref
      ? `<b>${esc(p.label)}</b>${onFront}<br>${YS[yKey].name} <b>${p[yKey].toFixed(3)}</b><br><span class="k">FLOPs</span> ${fmtInt(p.flops)} · <span class="k">params</span> ${fmtInt(p.params)}`
      : `<b>${esc(p.label)}</b> · trial ${p.n}${onFront}<br><span class="k">${esc(p.name)}</span><br>${YS[yKey].name} <b>${p[yKey].toFixed(3)}</b><br><span class="k">FLOPs</span> ${fmtInt(p.flops)} · <span class="k">params</span> ${fmtInt(p.params)}${p.train ? ` · <span class="k">training</span> ${fmtK(p.train)}` : ""}${settings(p.set) ? `<br><span class="k">${esc(settings(p.set))}</span>` : ""}`);
  });
  el.querySelector("svg").addEventListener("mouseleave", hideTip);
}

const BANDS = [0, 2e4, 3e4, 5e4, 1e5, 2e5, 3e5, 5e5, Infinity];
const bandName = i => BANDS[i + 1] === Infinity ? `≥ ${fmtK(BANDS[i])}` : i === 0 ? `< ${fmtK(BANDS[1])}` : `${fmtK(BANDS[i])}–${fmtK(BANDS[i + 1])}`;
function drawHeat() {
  const used = BANDS.slice(0, -1).map((_, i) => RUNS.some(r => r.flops >= BANDS[i] && r.flops < BANDS[i + 1]));
  const cols = used.map((u, i) => u ? i : -1).filter(i => i >= 0);
  const rows = DATA.studies.map((s, i) => ({s, i})).filter(({s}) => s.runs.length);
  const best = (si, b) => RUNS.filter(r => r[yKey] != null && r.study === si && r.flops >= BANDS[b] && r.flops < BANDS[b + 1]).sort((a, c) => c[yKey] - a[yKey])[0];
  const vals = rows.flatMap(({i}) => cols.map(b => best(i, b))).filter(Boolean).map(r => r[yKey]);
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
      const k = shade(r[yKey]);
      h += `<div class="c" data-s="${i}" data-b="${b}" style="background:var(--seq-${k});color:${k >= 4 ? "#fff" : "var(--text-primary)"}">${r[yKey].toFixed(3)}</div>`;
    }
  }
  h += `</div><div class="legend">${YS[yKey].name} ${lo.toFixed(2)} <span class="ramp">${steps.map(k => `<span style="background:var(--seq-${k})"></span>`).join("")}</span> ${hi.toFixed(2)}
        · <span class="c empty" style="display:inline-block;width:22px;height:12px;border:1px dashed var(--grid)"></span> no runs in that band</div>`;
  $("#heat").innerHTML = h;
  $("#heat").addEventListener("click", e => { const r = e.target.closest(".r"); if (r) location.hash = r.dataset.tab; });
  $("#heat").addEventListener("mousemove", e => {
    const c = e.target.closest(".c[data-s]"); if (!c) return hideTip();
    const r = best(+c.dataset.s, +c.dataset.b);
    const n = RUNS.filter(x => x.study === +c.dataset.s && x.flops >= BANDS[+c.dataset.b] && x.flops < BANDS[+c.dataset.b + 1]).length;
    showTip(e, `<b>${esc(r.label)}</b> · ${bandName(+c.dataset.b)} FLOPs<br>best ${YS[yKey].name} <b>${r[yKey].toFixed(3)}</b> of ${n} run${n === 1 ? "" : "s"}<br><span class="k">trial ${r.n} · ${fmtInt(r.flops)} FLOPs</span>${settings(r.set) ? `<br><span class="k">${esc(settings(r.set))}</span>` : ""}`);
  });
  $("#heat").addEventListener("mouseleave", hideTip);
}

// ---------- all students ----------
// every run of the class (DATA.class), coloured by who ran it; a study can be picked to
// light up its runs, and the table below lists every study with its idea and best run
const WHO = [...new Set(DATA.class.map(r => r.who))].sort();
const whoColour = w => { const i = WHO.indexOf(w); return i < 8 ? `var(--series-${i + 1})` : "var(--muted-mark)"; };
const STUDIES = Object.values(DATA.class.reduce((acc, r) => {
  const k = r.who + "\u0000" + r.study;
  const s = acc[k] ||= {key: k, who: r.who, study: r.study, idea: "", idea_name: "", parents: "", expects: "", searched: "", runs: []};
  for (const f of ["idea", "idea_name", "parents", "expects", "searched"]) if (!s[f] && r[f]) s[f] = r[f];
  s.runs.push(r); return acc; }, {})).map(s => ({...s, best: [...s.runs].sort((a, b) => b.acc - a.acc)[0]}));
let classCost = "flops", classShown = new Set(WHO), classPick = null, classSort = {k: "acc", dir: -1};
const studyKey = r => r.who + "\u0000" + r.study;
const searchedOf = (s, set) => { const axes = (s.searched || "").split(",").map(a => a.trim()).filter(Boolean);
  return axes.length ? Object.fromEntries(axes.filter(a => a in set).map(a => [a, set[a]])) : {}; };
function renderClass() {
  if (!DATA.class.length) { $("#main").innerHTML = `<p class="empty-note">No runs of the class found: the clone <code>../mads-runs</code> is missing or has no lesson ${DATA.lesson} on its main.</p>`; return; }
  const hasTrain = DATA.class.some(r => r.train);
  $("#main").innerHTML = `
    <section class="card">
      <h2 id="cparetotitle"></h2>
      <p class="hint">Every finished run the class handed in for lesson ${DATA.lesson} (${DATA.class.length} runs, ${STUDIES.length} studies), coloured by who ran it, as the class repository's main held them when this page was built. The line is the class's front: the best accuracy for each cost. Toggle a student with the chips, pick a study below (or click a dot) to light up its runs; hover a dot for its study, idea and settings.</p>
      <div class="controls" style="display:grid;grid-template-columns:max-content 1fr;gap:8px 14px;align-items:center">
        <span>cost on the x-axis</span><span class="seg" id="ccostseg" style="margin:0">
        <button data-c="flops">FLOPs per image</button><button data-c="params">parameters</button>${hasTrain ? `<button data-c="train">FLOPs of training</button>` : ""}</span>
        <span>students</span><div class="chips" id="cwho" style="margin:0">${WHO.map(w => `<button class="chip" data-w="${esc(w)}" aria-pressed="true"><span class="dot" style="background:${whoColour(w)};display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px"></span>${esc(w)} · ${DATA.class.filter(r => r.who === w).length}</button>`).join("")}</div>
        <span>study</span><select id="cpick" style="font:inherit;max-width:640px"><option value="">none picked</option>${STUDIES.slice().sort((a, b) => a.who.localeCompare(b.who) || a.study.localeCompare(b.study)).map(s => `<option value="${esc(s.key)}">${esc(s.who)} · ${esc(s.study)}</option>`).join("")}</select>
      </div>
      <div id="cpareto"></div>
      <div class="legend">${WHO.map(w => `<span class="dot" style="background:${whoColour(w)}"></span> ${esc(w)}`).join(" ")}
        <svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" stroke="var(--text-primary)" stroke-width="1.5"/></svg> front of the students shown
        <span class="dot" style="border:2px solid var(--text-primary);width:10px;height:10px"></span> runs of the picked study</div>
    </section>
    <section class="card" id="cpicked"></section>
    <section class="card">
      <h2>Every study of the class</h2>
      <p class="hint">One row per study: its idea, what it builds on, its runs and its best run, with the settings its search varied. Click a header to sort, a row to pick the study in the plot.</p>
      <div id="ctable" style="overflow-x:auto"></div>
    </section>`;
  const sync = () => { for (const b of document.querySelectorAll("#ccostseg button")) b.setAttribute("aria-pressed", b.dataset.c === classCost);
    $("#cparetotitle").textContent = `Pareto front of the class: validation accuracy against ${COST[classCost].title}`; $("#cpick").value = classPick || ""; };
  $("#ccostseg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; classCost = b.dataset.c; sync(); drawClassPareto(); });
  $("#cwho").addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b) return;
    const w = b.dataset.w; classShown.has(w) ? classShown.delete(w) : classShown.add(w); b.setAttribute("aria-pressed", classShown.has(w)); drawClassPareto(); drawClassTable(); });
  $("#cpick").addEventListener("change", e => pickClass(e.target.value || null));
  sync(); drawClassPareto(); drawClassTable(); drawClassPicked();
}
function pickClass(k) { classPick = k; $("#cpick").value = k || ""; drawClassPareto(); drawClassTable(); drawClassPicked(); }
function drawClassPareto() {
  const el = $("#cpareto"); if (!el) return;
  const W = Math.max(640, el.clientWidth), H = 460, m = {l: 56, r: 24, t: 14, b: 44};
  const all = DATA.class.filter(p => classShown.has(p.who) && p[classCost] > 0);
  if (!all.length) { el.innerHTML = `<p class="empty-note">No student shown.</p>`; return; }
  const accs = all.map(p => p.acc), fl = all.map(p => p[classCost]);
  const x0 = Math.log10(Math.min(...fl) * 0.85), x1 = Math.log10(Math.max(...fl) * 1.15);
  const y0 = Math.floor(Math.min(...accs) * 20) / 20, y1 = Math.min(1.0, Math.ceil(Math.max(...accs) * 50) / 50 + 0.005);
  const X = f => m.l + (Math.log10(f) - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = a => m.t + (1 - (a - y0) / (y1 - y0)) * (H - m.t - m.b);
  let g = "";
  for (let a = Math.ceil(y0 * 20) / 20; a <= y1 + 1e-9; a += 0.05)
    g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(a)}" y2="${Y(a)}"/><text x="${m.l - 8}" y="${Y(a) + 4}" text-anchor="end">${a.toFixed(2)}</text>`;
  const ticks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16].flatMap(e => [1, 2, 3, 5].map(f => f * 10 ** e));
  for (const d of ticks) { if (Math.log10(d) < x0 || Math.log10(d) > x1) continue;
    g += `<line class="gridline" x1="${X(d)}" x2="${X(d)}" y1="${m.t}" y2="${H - m.b}"/><text x="${X(d)}" y="${H - m.b + 16}" text-anchor="middle">${fmtK(d)}</text>`; }
  g += `<text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">${COST[classCost].axis} · better is up and to the left</text>
        <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">validation accuracy</text>`;
  const sorted = [...all].sort((a, b) => a[classCost] - b[classCost] || b.acc - a.acc);
  const fr = []; let best = -1; for (const p of sorted) if (p.acc > best) { fr.push(p); best = p.acc; }
  g += `<path d="${fr.map((p, i) => (i ? `H${X(p[classCost])}V${Y(p.acc)}` : `M${X(p[classCost])},${Y(p.acc)}`)).join("") + `H${W - m.r}`}" fill="none" stroke="var(--text-primary)" stroke-width="1.5" stroke-opacity=".8"/>`;
  const on = p => classPick && studyKey(p) === classPick;
  const order = [...all].sort((a, b) => on(a) - on(b));
  let dots = "";
  for (const p of order) {
    const i = DATA.class.indexOf(p), dim = classPick && !on(p);
    dots += `<circle cx="${X(p[classCost])}" cy="${Y(p.acc)}" r="${on(p) ? 6 : 4.5}" fill="${whoColour(p.who)}"${dim ? ' fill-opacity=".25"' : ""} stroke="${on(p) ? "var(--text-primary)" : "var(--surface-1)"}" stroke-width="${on(p) ? 2 : 1.5}" data-i="${i}" style="cursor:pointer"/>`;
  }
  for (const p of fr) dots += `<circle cx="${X(p[classCost])}" cy="${Y(p.acc)}" r="9" fill="none" stroke="var(--text-primary)" stroke-width="1" pointer-events="none"/>`;
  el.innerHTML = `<svg width="100%" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto plot of the class">${g}${dots}</svg>`;
  const svg = el.querySelector("svg");
  svg.addEventListener("mousemove", ev => { const c = ev.target.closest("circle[data-i]"); if (!c) return hideTip();
    const p = DATA.class[+c.dataset.i], s = STUDIES.find(x => x.key === studyKey(p));
    const varied = settings(searchedOf(s, p.set));
    showTip(ev, `<b>${esc(p.who)}</b> · ${esc(p.study)}${fr.includes(p) ? " · <b>on the class front</b>" : ""}<br>
      ${p.idea ? `<span class="k">${esc(p.idea)}</span><br>` : ""}${esc(p.n)}${p.role !== "trial" ? ` (${esc(p.role)})` : ""} · accuracy <b>${p.acc.toFixed(3)}</b><br>
      <span class="k">FLOPs</span> ${fmtK(p.flops)} · <span class="k">params</span> ${fmtInt(p.params)}${p.train ? ` · <span class="k">training</span> ${fmtK(p.train)}` : ""}${p.epochs ? ` · ${p.epochs} epochs` : ""}
      ${varied ? `<br><span class="k">searched:</span> ${esc(varied)}` : ""}<br><span class="k">${esc(settings(p.set))}</span>`); });
  svg.addEventListener("mouseleave", hideTip);
  svg.addEventListener("click", ev => { const c = ev.target.closest("circle[data-i]"); if (c) pickClass(studyKey(DATA.class[+c.dataset.i])); });
}
function drawClassPicked() {
  const el = $("#cpicked"); if (!el) return;
  const s = STUDIES.find(x => x.key === classPick);
  if (!s) { el.style.display = "none"; return; }
  el.style.display = "";
  const runs = [...s.runs].sort((a, b) => b.acc - a.acc);
  const axes = (s.searched || "").split(",").map(a => a.trim()).filter(Boolean);
  const fixed = Object.entries(s.best.set).filter(([k]) => !axes.includes(k));
  el.innerHTML = `<h2>${esc(s.who)} · ${esc(s.study)}${s.idea_name ? ` <span style="color:var(--text-secondary);font-weight:400">· ${esc(s.idea_name)}</span>` : ""}</h2>
    <p class="hint">${s.idea ? `<b>Idea:</b> ${esc(s.idea)}` : ""}${s.parents ? ` · <b>builds on</b> ${esc(s.parents)}` : ""}${s.expects ? `<br><b>Expects:</b> ${esc(s.expects)}` : ""}<br><b>Fixed:</b> ${esc(settings(Object.fromEntries(fixed)))}</p>
    <div style="overflow-x:auto;max-height:340px"><table><thead><tr><th>run</th><th class="num">accuracy</th><th class="num">FLOPs</th><th class="num">parameters</th><th class="num">epochs</th>${axes.map(a => `<th>${esc(a)}</th>`).join("")}</tr></thead><tbody>
    ${runs.map(r => `<tr><td>${esc(r.n)}${r.role !== "trial" ? ` <span class="k" style="color:var(--text-secondary)">(${esc(r.role)})</span>` : ""}</td><td class="num">${r.acc.toFixed(3)}</td><td class="num">${fmtK(r.flops)}</td><td class="num">${fmtInt(r.params)}</td><td class="num">${r.epochs ?? "–"}</td>${axes.map(a => `<td>${esc(r.set[a])}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div>`;
}
function drawClassTable() {
  const el = $("#ctable"); if (!el) return;
  const cols = [["who", "student"], ["study", "study"], ["idea", "idea"], ["parents", "builds on"], ["n", "runs"], ["acc", "best accuracy"], ["flops", "FLOPs of best"], ["set", "best run: what it searched"]];
  const val = (s, k) => k === "n" ? s.runs.length : k === "acc" ? s.best.acc : k === "flops" ? s.best.flops : String(s[k] || "");
  const rows = STUDIES.filter(s => classShown.has(s.who)).sort((a, b) => { const x = val(a, classSort.k), y = val(b, classSort.k);
    return (typeof x === "number" ? x - y : x.localeCompare(y)) * classSort.dir; });
  el.innerHTML = `<table><thead><tr>${cols.map(([k, t]) => `<th data-k="${k}" style="cursor:${k === "set" ? "default" : "pointer"};white-space:nowrap"${["n", "acc", "flops"].includes(k) ? ' class="num"' : ""}>${t}${classSort.k === k ? (classSort.dir < 0 ? " ↓" : " ↑") : ""}</th>`).join("")}</tr></thead><tbody>
    ${rows.map(s => `<tr data-k="${esc(s.key)}" style="cursor:pointer${s.key === classPick ? ";background:color-mix(in srgb, var(--focus) 12%, transparent)" : ""}">
      <td><span class="dot" style="background:${whoColour(s.who)};display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px"></span>${esc(s.who)}</td>
      <td>${esc(s.study)}${s.idea_name ? `<br><span style="color:var(--text-secondary);font-size:12px">${esc(s.idea_name)}</span>` : ""}</td>
      <td style="min-width:220px">${esc(s.idea)}</td><td>${esc(s.parents)}</td><td class="num">${s.runs.length}</td>
      <td class="num">${s.best.acc.toFixed(3)}</td><td class="num">${fmtK(s.best.flops)}</td><td style="font-size:12px;color:var(--text-secondary)">${esc(settings(searchedOf(s, s.best.set)) || "–")}</td></tr>`).join("")}
    </tbody></table>`;
  el.querySelector("thead").addEventListener("click", e => { const th = e.target.closest("th[data-k]"); if (!th || th.dataset.k === "set") return;
    classSort = {k: th.dataset.k, dir: classSort.k === th.dataset.k ? -classSort.dir : (["n", "acc"].includes(th.dataset.k) ? -1 : 1)}; drawClassTable(); });
  el.querySelector("tbody").addEventListener("click", e => { const tr = e.target.closest("tr[data-k]"); if (!tr) return;
    pickClass(tr.dataset.k === classPick ? null : tr.dataset.k); $("#cpareto").scrollIntoView({behavior: "smooth", block: "center"}); });
}

// ---------- the visualisations tab ----------
let vizStudy = DATA.studies.findLastIndex(s => s.runs.length);
let heatX = null, heatY = null, heatMetric = "mean";
let colorKey = null, curveKind = "both";
const hidden = new Set();
const METRICS = {
  mean: {name: "mean accuracy", get: rs => mean(rs.map(r => r.acc)), fmt: v => v.toFixed(3), high: "higher accuracy"},
  best: {name: "best accuracy", get: rs => Math.max(...rs.map(r => r.acc)), fmt: v => v.toFixed(3), high: "higher accuracy"},
  vmin: {name: "lowest validation loss", get: rs => mean(rs.filter(r => r.vl.length).map(r => Math.min(...r.vl))), fmt: v => v.toFixed(2), high: "higher loss"},
  rise: {name: "validation loss rise after its lowest point", get: rs => mean(rs.filter(r => r.vl.length).map(r => r.vl[r.vl.length - 1] - Math.min(...r.vl))), fmt: v => "+" + v.toFixed(2), high: "more overfitting"},
  tend: {name: "train loss at the last epoch", get: rs => mean(rs.filter(r => r.tl.length).map(r => r.tl[r.tl.length - 1])), fmt: v => v.toFixed(2), high: "fits its own images worse"},
  n: {name: "number of runs", get: rs => rs.length, fmt: v => String(v), high: "more runs"},
};
// "all" puts the runs of every study together, each carrying its study as a setting
let ALL = null;
function vizData() {
  if (vizStudy !== "all") return DATA.studies[vizStudy];
  if (!ALL) ALL = {label: "All studies", name: "all studies", searched: ["study"],
    runs: DATA.studies.flatMap(s => s.runs.map(r => ({...r, label: s.label, cfg: {study: s.label, ...r.cfg}})))};
  return ALL;
}
const val = (r, k) => r.cfg[k] ?? "–";
function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN; }

// the settings that differ between the runs of a study, each as labelled groups
function axesOf(s) {
  const out = {};
  const keys = [...new Set(s.runs.flatMap(r => Object.keys(r.cfg || {})))];
  for (const k of keys) {
    const vals = s.runs.map(r => val(r, k));
    const uniq = [...new Set(vals.map(v => JSON.stringify(v)))].map(v => JSON.parse(v));
    if (uniq.length < 2) continue;
    const numeric = uniq.every(v => typeof v === "number");
    if (numeric && uniq.length > 6) {
      // a range, cut in four groups of about as many runs
      const sorted = [...vals].sort((a, b) => a - b);
      const cuts = [1, 2, 3].map(q => sorted[Math.floor(q * sorted.length / 4)]);
      const edges = [sorted[0], ...cuts, sorted[sorted.length - 1]];
      const f = v => String(+v.toPrecision(3));
      const labels = [0, 1, 2, 3].map(i => `${f(edges[i])}–${f(edges[i + 1])}`);
      const of = v => labels[Math.min(3, cuts.filter(c => v >= c).length)];
      out[k] = {labels: [...new Set(labels)], of};
    } else {
      const sorted = numeric ? [...uniq].sort((a, b) => a - b) : uniq.map(String).sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
      out[k] = {labels: sorted.map(String), of: v => String(v)};
    }
  }
  return out;
}

function renderViz() {
  const withRuns = DATA.studies.map((s, i) => ({s, i})).filter(({s}) => s.runs.length);
  $("#main").innerHTML = `
    <section class="card">
      <h2>Study</h2>
      <p class="hint">Both pictures below show the runs of one study. Pick it here.</p>
      <div class="chips" id="vizchips">${withRuns.map(({s, i}) =>
        `<button class="chip" data-i="${i}" aria-pressed="${i === vizStudy}" title="${esc(s.name)}">${esc(s.label)}</button>`).join("")}
        <button class="chip" data-i="all" aria-pressed="${vizStudy === "all"}" title="every run of every study together" style="font-weight:600">All studies</button></div>
      <p class="hint" id="vizname" style="margin:0"></p>
    </section>
    <section class="card">
      <h2>Heatmap: two settings against each other</h2>
      <p class="hint">Each cell is every run with that pair of settings. Darker is more of the chosen measure; hover a cell for its runs.</p>
      <div class="controls" id="heatctl"></div>
      <div id="vheat"></div>
    </section>
    <section class="card">
      <h2>Learning curves: loss per epoch</h2>
      <p class="hint">One line per run: validation loss solid, train loss dashed. Where the solid line turns up while the dashed one keeps falling, the run starts to overfit. Click a value in the legend to hide it; hover a line for its run.</p>
      <div class="controls" id="curvectl"></div>
      <div id="curves"></div>
      <div class="legend" id="curvelegend"></div>
    </section>`;
  $("#vizchips").addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b) return;
    vizStudy = b.dataset.i === "all" ? "all" : +b.dataset.i; heatX = heatY = colorKey = null; hidden.clear();
    for (const c of document.querySelectorAll("#vizchips .chip")) c.setAttribute("aria-pressed", c === b); drawViz(); });
  drawViz();
}

function select(id, label, options, value) {
  return `<label>${label} <select id="${id}">${options.map(([v, t]) =>
    `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
}

function drawViz() {
  const s = vizData();
  const axes = axesOf(s), keys = Object.keys(axes);
  const prefer = keys.filter(k => s.searched.includes(k)).concat(keys.filter(k => !s.searched.includes(k)));
  if (!keys.includes(heatX)) heatX = prefer[0] ?? null;
  if (heatY !== "" && (!keys.includes(heatY) || heatY === heatX)) heatY = prefer.find(k => k !== heatX) ?? "";
  if (!keys.includes(colorKey)) colorKey = prefer[0] ?? null;
  $("#vizname").innerHTML = `<b>${esc(s.label)}</b>${vizStudy === "all" ? "" : ` · ${esc(s.name)}`} · ${s.runs.length} runs · settings that differ between its runs: ${esc(keys.join(", ")) || "none"}`;
  $("#heatctl").innerHTML = keys.length
    ? select("hx", "columns", keys.map(k => [k, k]), heatX) +
      select("hy", "rows", [["", "(none)"], ...keys.filter(k => k !== heatX).map(k => [k, k])], heatY) +
      select("hm", "measure", Object.entries(METRICS).map(([k, m]) => [k, m.name]), heatMetric)
    : "";
  $("#curvectl").innerHTML = (keys.length ? select("ck", "colour by", keys.map(k => [k, k]), colorKey) : "") +
    `<span class="seg" style="margin:0 0 0 8px">${[["both", "both"], ["val", "validation"], ["train", "train"]].map(([v, t]) =>
      `<button data-v="${v}" aria-pressed="${curveKind === v}">${t}</button>`).join("")}</span>`;
  const on = (id, f) => { const el = $("#" + id); if (el) el.addEventListener("change", f); };
  on("hx", e => { heatX = e.target.value; if (heatY === heatX) heatY = null; drawViz(); });
  on("hy", e => { heatY = e.target.value; drawHeatViz(); });
  on("hm", e => { heatMetric = e.target.value; drawHeatViz(); });
  on("ck", e => { colorKey = e.target.value; hidden.clear(); drawCurves(); });
  $("#curvectl .seg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    curveKind = b.dataset.v; for (const x of document.querySelectorAll("#curvectl .seg button")) x.setAttribute("aria-pressed", x === b); drawCurves(); });
  drawHeatViz(); drawCurves();
}

function drawHeatViz() {
  const s = vizData(), axes = axesOf(s), el = $("#vheat");
  if (!heatX) { el.innerHTML = `<p class="empty-note">Every run of this study had the same settings, so there is nothing to set against each other.</p>`; return; }
  const ax = axes[heatX], ay = heatY ? axes[heatY] : {labels: [""], of: () => ""};
  const M = METRICS[heatMetric];
  const cell = (xl, yl) => s.runs.filter(r => ax.of(val(r, heatX)) === xl && (!heatY || ay.of(val(r, heatY)) === yl));
  const vals = ay.labels.flatMap(yl => ax.labels.map(xl => cell(xl, yl))).filter(rs => rs.length).map(rs => M.get(rs)).filter(v => !isNaN(v));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const shade = v => 1 + Math.min(6, Math.floor((v - lo) / (hi - lo + 1e-12) * 7));
  let h = `<div class="heat" style="grid-template-columns: max-content repeat(${ax.labels.length}, minmax(72px, 1fr))">
    <div class="h" style="text-align:left">${heatY ? `${esc(heatY)} ↓ · ${esc(heatX)} →` : `${esc(heatX)} →`}</div>`;
  h += ax.labels.map(l => `<div class="h">${esc(l)}</div>`).join("");
  for (const yl of ay.labels) {
    h += `<div class="r" style="cursor:default">${heatY ? esc(yl) : esc(M.name)}</div>`;
    for (const xl of ax.labels) {
      const rs = cell(xl, yl);
      if (!rs.length) { h += `<div class="c empty"></div>`; continue; }
      const v = M.get(rs), k = shade(v);
      h += `<div class="c" data-x="${esc(xl)}" data-y="${esc(yl)}" style="background:var(--seq-${k});color:${k >= 4 ? "#fff" : "var(--text-primary)"}">${M.fmt(v)}<br><span style="font-size:10px;opacity:.75">${rs.length} run${rs.length === 1 ? "" : "s"}</span></div>`;
    }
  }
  h += `</div><div class="legend">${esc(M.name)} ${M.fmt(lo)} <span class="ramp">${[1,2,3,4,5,6,7].map(k => `<span style="background:var(--seq-${k})"></span>`).join("")}</span> ${M.fmt(hi)} · darker is ${esc(M.high)}</div>`;
  el.innerHTML = h;
  el.onmousemove = e => {
    const c = e.target.closest(".c[data-x]"); if (!c) return hideTip();
    const rs = cell(c.dataset.x, c.dataset.y).sort((a, b) => b.acc - a.acc);
    showTip(e, `<b>${esc(heatX)} ${esc(c.dataset.x)}</b>${heatY ? ` · <b>${esc(heatY)} ${esc(c.dataset.y)}</b>` : ""}<br>${esc(M.name)}: <b>${M.fmt(M.get(rs))}</b><br><span class="k">${rs.length} runs, accuracy ${rs.map(r => r.acc.toFixed(3)).join(", ")}</span>`);
  };
  el.onmouseleave = hideTip;
}

function drawCurves() {
  const el = $("#curves"); if (!el) return;
  const s = vizData(), axes = axesOf(s);
  const runs = s.runs.filter(r => r.vl.length || r.tl.length);
  if (!runs.length) { el.innerHTML = `<p class="empty-note">This study logged no losses per epoch.</p>`; $("#curvelegend").innerHTML = ""; return; }
  const ax = colorKey ? axes[colorKey] : {labels: ["all runs"], of: () => "all runs"};
  // past eight values the rest share one grey; for the studies, the eight newest keep a colour
  const labels = colorKey === "study" ? ax.labels.slice(-8) : ax.labels.slice(0, 8);
  const OTHER = "__other";
  const group = l => labels.includes(l) ? l : OTHER;
  const slot = l => labels.indexOf(l);
  const colour = l => slot(l) >= 0 ? `var(--series-${slot(l) + 1})` : "var(--muted-mark)";
  const W = Math.max(640, el.clientWidth), H = 400, m = {l: 52, r: 20, t: 12, b: 40};
  const shown = runs.filter(r => !hidden.has(group(ax.of(colorKey ? val(r, colorKey) : ""))));
  const series = r => [...(curveKind !== "train" ? [["val", r.vl]] : []), ...(curveKind !== "val" ? [["train", r.tl]] : [])];
  const ys = shown.flatMap(r => series(r).flatMap(([, c]) => c));
  const ep = Math.max(...runs.map(r => Math.max(r.vl.length, r.tl.length)));
  const y0 = 0, y1 = ys.length ? Math.max(...ys) * 1.05 : 1;
  const X = e => m.l + (e - 1) / Math.max(1, ep - 1) * (W - m.l - m.r);
  const Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  let g = "";
  const step = y1 > 2 ? 0.5 : y1 > 1 ? 0.25 : 0.1;
  for (let v = 0; v <= y1 + 1e-9; v += step)
    g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`;
  const every = ep > 40 ? 10 : ep > 15 ? 5 : 1;
  for (let e = 1; e <= ep; e++) if (e === 1 || e % every === 0)
    g += `<text x="${X(e)}" y="${H - m.b + 16}" text-anchor="middle">${e}</text>`;
  g += `<text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">epoch</text>
        <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">loss</text>`;
  let lines = "", hits = "";
  shown.forEach(r => {
    const stroke = colour(ax.of(colorKey ? val(r, colorKey) : ""));
    for (const [kind, c] of series(r)) {
      if (!c.length) continue;
      const d = c.map((v, i) => `${i ? "L" : "M"}${X(i + 1).toFixed(1)},${Y(v).toFixed(1)}`).join("");
      lines += `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${kind === "val" ? 2 : 1.5}" ${kind === "train" ? 'stroke-dasharray="5 4" stroke-opacity=".6"' : 'stroke-opacity=".85"'} stroke-linejoin="round"/>`;
      hits += `<path d="${d}" fill="none" stroke="transparent" stroke-width="10" data-r="${s.runs.indexOf(r)}" data-k="${kind}"/>`;
    }
  });
  el.innerHTML = `<svg width="100%" viewBox="0 0 ${W} ${H}" role="img" aria-label="learning curves">${g}${lines}${hits}</svg>`;
  const svg = el.querySelector("svg");
  svg.addEventListener("mousemove", ev => {
    const p = ev.target.closest("path[data-r]"); if (!p) return hideTip();
    const r = s.runs[+p.dataset.r];
    const box = svg.getBoundingClientRect();
    const x = (ev.clientX - box.left) * W / box.width;
    const e = Math.max(1, Math.min(ep, Math.round((x - m.l) / (W - m.l - m.r) * (ep - 1) + 1)));
    const tv = r.tl[e - 1], vv = r.vl[e - 1];
    const minV = Math.min(...r.vl), at = r.vl.indexOf(minV) + 1;
    showTip(ev, `<b>${r.label && vizStudy === "all" ? esc(r.label) + " · " : ""}trial ${r.n}</b> · accuracy ${r.acc.toFixed(3)}${colorKey ? `<br><span class="k">${esc(colorKey)}</span> ${esc(ax.of(val(r, colorKey)))}` : ""}<br>epoch ${e}: validation <b>${vv != null ? vv.toFixed(3) : "–"}</b> · train <b>${tv != null ? tv.toFixed(3) : "–"}</b><br><span class="k">lowest validation loss ${minV.toFixed(3)} at epoch ${at} of ${r.vl.length}</span>`);
  });
  svg.addEventListener("mouseleave", hideTip);
  const rest = ax.labels.length - labels.length;
  const more = rest > 0 ? `<button class="chip" data-l="${OTHER}" aria-pressed="${!hidden.has(OTHER)}" style="display:inline-flex;align-items:center;gap:6px">
      <svg width="18" height="8"><line x1="0" y1="4" x2="18" y2="4" stroke="var(--muted-mark)" stroke-width="2.5"/></svg>other (${rest}: ${esc(ax.labels.filter(l => !labels.includes(l)).join(", "))})</button>` : "";
  $("#curvelegend").innerHTML = (colorKey ? `<span>${esc(colorKey)}:</span>` : "") + labels.map((l, i) =>
    `<button class="chip" data-l="${esc(l)}" aria-pressed="${!hidden.has(l)}" style="display:inline-flex;align-items:center;gap:6px">
      <svg width="18" height="8"><line x1="0" y1="4" x2="18" y2="4" stroke="var(--series-${i + 1})" stroke-width="2.5"/></svg>${esc(l)}</button>`).join("") + more +
    `<span style="margin-left:8px"><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="var(--text-secondary)" stroke-width="2"/></svg> validation
     <svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="var(--text-secondary)" stroke-width="1.5" stroke-dasharray="5 4"/></svg> train</span>`;
  $("#curvelegend").onclick = e => { const b = e.target.closest(".chip"); if (!b) return;
    const l = b.dataset.l; hidden.has(l) ? hidden.delete(l) : hidden.add(l); drawCurves(); };
}

// ---------- my focus: the studies that matter most to me ----------
// [n] in a text links to the n-th reference of that study
const cites = (t, k) => String(t ?? "").replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g,
  (_, ns) => ns.split(",").map(n => `<a class="ref" href="#focus" data-ref="${k}-${n.trim()}">[${n.trim()}]</a>`).join(""));
function focusHeat(s, k) {
  // mean macro F1 (or accuracy) per setting: rows are every searched axis but the last, columns the last
  // focus.toml may name them: heat = {rows = [...], cols = "..."}
  const runs = s.runs.filter(r => (r.f1 ?? r.acc) != null);
  if (!s.searched.length || !runs.length) return "";
  const score = r => r.f1 ?? r.acc, metric = runs[0].f1 != null ? "macro F1" : "accuracy";
  const want = DATA.focus[k].heat || {};
  const col = want.cols || s.searched[s.searched.length - 1];
  const rowAxes = want.rows || s.searched.filter(a => a !== col);
  const vals = a => [...new Set(runs.map(r => r.set[a]))].sort((x, y) => typeof x === "number" ? x - y : String(x).localeCompare(String(y)));
  const cols = vals(col);
  const rowKey = r => rowAxes.map(a => r.set[a]).join(" · ");
  const rows = [...new Map(runs.map(r => [rowKey(r), rowAxes.map(a => r.set[a])])).entries()]
    .sort((a, b) => { for (let i = 0; i < rowAxes.length; i++) { const x = a[1][i], y = b[1][i];
      if (x !== y) return typeof x === "number" ? x - y : String(x).localeCompare(String(y)); } return 0; });
  const cell = new Map();
  for (const r of runs) { const key = rowKey(r) + "|" + r.set[col]; (cell.get(key) || cell.set(key, []).get(key)).push(score(r)); }
  const means = [...cell.values()].map(v => v.reduce((a, b) => a + b, 0) / v.length);
  const lo = Math.min(...means), hi = Math.max(...means);
  const base = s.best && s.best.baseline != null ? s.best.baseline : null;
  let h = `<div class="heat" style="grid-template-columns:max-content repeat(${cols.length}, minmax(70px, 1fr))">
    <div class="h" style="text-align:left">${esc(rowAxes.join(" · ") || "")} \\ ${esc(col)}</div>${cols.map(c => `<div class="h">${esc(c)}</div>`).join("")}`;
  for (const [key] of rows) {
    h += `<div class="r" style="cursor:default">${esc(key)}</div>`;
    for (const c of cols) {
      const v = cell.get(key + "|" + c);
      if (!v) { h += `<div class="c empty"></div>`; continue; }
      const m = v.reduce((a, b) => a + b, 0) / v.length;
      const kk = hi > lo ? 1 + Math.round(6 * (m - lo) / (hi - lo)) : 4;
      h += `<div class="c" style="background:var(--seq-${kk});color:${kk >= 4 ? "#fff" : "var(--text-primary)"}">${m.toFixed(3)}<br><span style="font-size:10px;opacity:.75">${v.length} run${v.length === 1 ? "" : "s"}</span></div>`;
    }
  }
  return h + `</div><div class="legend">mean ${metric} per setting ${lo.toFixed(2)} <span class="ramp">${[1,2,3,4,5,6,7].map(k => `<span style="background:var(--seq-${k})"></span>`).join("")}</span> ${hi.toFixed(2)} · darker is better</div>`;
}
// which focus studies show: the index of one, or -1 for all of them
let focusPick = DATA.focus.length > 1 ? -1 : 0;
function renderFocus() {
  const label = f => { const st = DATA.studies.find(s => s.name === f.name); return st ? st.label : f.name; };
  const pick = DATA.focus.length > 1 ? `<div class="seg" id="focusseg">${DATA.focus.map((f, k) =>
    `<button data-k="${k}" aria-pressed="${focusPick === k}">${esc(label(f))}</button>`).join("")}<button data-k="-1" aria-pressed="${focusPick === -1}">${DATA.focus.length === 2 ? "both" : "all"}</button></div>` : "";
  const shown = DATA.focus.filter((_, k) => focusPick === -1 || k === focusPick).length;
  $("#main").innerHTML = pick + `<div class="focus-cols" style="--n:${shown}">` + DATA.focus.map((f, k) => {
    if (focusPick !== -1 && k !== focusPick) return "";
    const i = DATA.studies.findIndex(s => s.name === f.name);
    const s = DATA.studies[i];
    const link = n => { const j = DATA.studies.findIndex(o => o.name === n);
      return j < 0 ? esc(n) : `<a href="#s${j + 1}">${esc(DATA.studies[j].label)}</a>`; };
    return `<div>
    <section class="card">
      <div class="focus-head"><h2>${s ? esc(s.label) + " · " : ""}${esc(f.title || f.name)}</h2>
        ${s ? `<a class="k" href="#s${i + 1}">${esc(f.name)}: open its tab →</a>` : `<span class="k">${esc(f.name)}</span>`}</div>
      ${f.why_focus ? `<p class="hint">Why it is in my focus</p><p style="margin:0 0 12px">${cites(f.why_focus, k)}</p>` : ""}
      <p class="hint">What it researches</p>
      <p style="margin:0">${cites(f.question, k)}</p>
      ${f.idea_note ? `<p class="quote">${cites(f.idea_note, k)}</p>` : ""}
    </section>
    ${f.road ? `<section class="card"><h2>How I got there</h2>
      <p class="hint">Each study answered a question and handed the next one its starting point.</p>
      <ol class="road">${f.road.map(r => `<li class="${r.study === f.name ? "here" : ""}">${link(r.study)} <span class="k">${esc(r.study.replace(/^paul-/, ""))}</span><br>${cites(r.text, k)}</li>`).join("")}</ol></section>` : ""}
    ${f.design ? `<section class="card"><h2>The design, stage by stage</h2>
      <p class="hint">What each stage does to the shape, how it works, and why it works: the numbers in brackets are the references below.</p>
      <table class="stages"><thead><tr><th>stage</th><th>shape</th><th>how it works</th><th>why it works</th></tr></thead><tbody>
      ${f.design.map(d => `<tr><td>${esc(d.stage)}</td><td class="shape">${esc(d.shape)}</td><td>${cites(d.how, k)}</td><td class="why">${cites(d.why, k)}</td></tr>`).join("")}
      </tbody></table>
      ${s && s.words ? `<div class="drawing" style="margin-top:14px">${s.words}</div>` : ""}</section>` : ""}
    ${s && s.runs.length ? `<section class="card"><h2>Its runs</h2>
      <p class="hint">The mean score of every setting of the grid, with the number of runs behind it. With 3–4 runs per setting, differences under about 0.02 are noise.</p>
      ${focusHeat(s, k)}</section>` : ""}
    ${f.findings ? `<section class="card"><h2>What it found</h2><ul class="findings">${f.findings.map(t => `<li>${cites(t, k)}</li>`).join("")}</ul>
      ${f.open_questions ? `<p class="hint" style="margin-top:12px">Still open</p><ul>${f.open_questions.map(t => `<li>${cites(t, k)}</li>`).join("")}</ul>` : ""}</section>` : ""}
    ${f.refs ? `<section class="card"><h2>References</h2><ol class="refs">${f.refs.map((r, n) => `<li id="ref-${k}-${n + 1}">${esc(r.cite)}${r.url ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.url)}</a>` : ""}</li>`).join("")}</ol></section>` : ""}</div>`;
  }).join("") + "</div>";
  $("#main").onclick = e => { const b = e.target.closest("#focusseg button");
    if (b) { focusPick = +b.dataset.k; renderFocus(); return; }
    const a = e.target.closest("a.ref"); if (!a) return;
    e.preventDefault(); const el = document.getElementById("ref-" + a.dataset.ref);
    if (el) { el.scrollIntoView({behavior: "smooth", block: "center"}); el.style.background = "color-mix(in srgb, var(--focus) 15%, transparent)"; setTimeout(() => el.style.background = "", 1600); } };
}

// ---------- notes: the why questions of my studies, with their answers ----------
const SURE = {
  "sure": {label: "sure: my runs show it", color: "var(--series-3)"},
  "fairly sure": {label: "fairly sure: my runs support it", color: "var(--series-1)"},
  "plausible": {label: "plausible: a hypothesis, not tested on its own", color: "var(--series-4)"},
  "open": {label: "open: no answer yet", color: "var(--muted-mark)"},
};
const noteHidden = new Set();
let notesMineOnly = false;
function renderNotes() {
  const all = DATA.notes.flatMap(s => s.notes);
  const count = k => all.filter(n => (n.sure || "open") === k).length;
  const mine = all.filter(n => n.mine).length;
  const chips = Object.entries(SURE).map(([k, v]) => `<button class="chip" data-k="${k}" aria-pressed="${!noteHidden.has(k)}">
    <span style="background:${v.color};width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px"></span>${esc(v.label)} (${count(k)})</button>`).join("");
  const cards = DATA.notes.map(st => {
    const j = DATA.studies.findIndex(o => o.name === st.name);
    const shown = st.notes.filter(n => !noteHidden.has(n.sure || "open") && (!notesMineOnly || !n.mine));
    if (!shown.length) return "";
    return `<section class="card"><div class="focus-head"><h2>${j < 0 ? esc(st.name) : `<a href="#s${j + 1}" style="color:inherit">${esc(DATA.studies[j].label)}</a>`}</h2>
      <span class="k">${esc(st.name.replace(/^paul-/, ""))}</span></div>
      ${shown.map(n => { const v = SURE[n.sure || "open"] || SURE.open; return `
      <div class="note" style="border-left:3px solid ${v.color}">
        <p class="nq">${esc(n.q)} <span class="tag" style="color:${v.color};border-color:${v.color}">${esc(n.sure || "open")}</span></p>
        <p class="na">${esc(n.a)}</p>
        ${n.predicted ? `<p class="nm"><span class="k">What I predicted:</span> “${esc(n.predicted)}”</p>` : ""}
        <p class="nm">${n.mine ? `<span class="k">My explanation:</span> “${esc(n.mine)}”` : `<span class="k">My explanation: not yet in my own words.</span>`}</p>
      </div>`; }).join("")}</section>`;
  }).join("");
  $("#main").innerHTML = `
    <style>.note{padding:6px 0 6px 12px;margin:10px 0 14px}.note p{margin:0 0 6px}.nq{font-weight:600}
      .na{color:var(--text-primary)}.nm{font-size:13px}</style>
    <section class="card">
      <h2>Why my studies came out as they did</h2>
      <p class="hint">${all.length} questions over ${DATA.notes.length} studies; ${mine} of them also have my own explanation. The colour says how sure the answer is. From lesson 5 on, I explain every study in my own words before the next one is designed.</p>
      <div class="chips" id="notechips">${chips}</div>
      <label class="k"><input type="checkbox" id="notesmine" ${notesMineOnly ? "checked" : ""}> only the questions I have not explained in my own words yet</label>
    </section>
    ${cards || `<p class="empty-note">No questions match.</p>`}`;
  $("#notechips").onclick = e => { const b = e.target.closest(".chip"); if (!b) return; const k = b.dataset.k;
    noteHidden.has(k) ? noteHidden.delete(k) : noteHidden.add(k); renderNotes(); };
  $("#notesmine").onchange = e => { notesMineOnly = e.target.checked; renderNotes(); };
}

// ---------- token/energy usage ----------
const TK = DATA.tokens, LAP = TK.laptop || {days: [], lessons: {}, watts: 50};
const KIND = {
  output: {name: "output (what Claude writes)", color: "var(--series-2)"},
  input: {name: "new input (what you type, tool results)", color: "var(--series-1)"},
  cache_write: {name: "cache write (context stored)", color: "var(--series-3)"},
  cache_read: {name: "cache read (the conversation re-read)", color: "var(--series-7)"},
};
const fmtTok = n => n >= 1e9 ? (n / 1e9).toFixed(2) + "B" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "k" : String(Math.round(n));
const fmtWh = wh => wh >= 1000 ? (wh / 1000).toFixed(2) + " kWh" : wh >= 10 ? wh.toFixed(0) + " Wh" : wh.toFixed(1) + " Wh";
const fmtKg = kg => kg >= 10 ? kg.toFixed(0) + " kg" : kg >= 1 ? kg.toFixed(1) + " kg" : (kg * 1000).toFixed(0) + " g";
const fmtL = l => l >= 1000 ? (l / 1000).toFixed(1) + " m³" : l >= 10 ? l.toFixed(0) + " L" : l.toFixed(1) + " L";
const fmtHh = d => d >= 10 ? d.toFixed(1) : d.toFixed(2);
// the Wh of a day's tokens of one kind, at the low, middle or high estimate
const tokWh = (d, k, l = "mid") => d[k] * TK.weight[k] * TK.wh_per_1k[l] / 1000;
const lapWh = d => d.hours * LAP.watts;
const HH_WH = TK.household_kwh * 1000;
// every day with tokens or studies, with both
const DAYS = (() => { const m = new Map();
  for (const d of TK.days) m.set(d.day, {...d, hours: 0});
  for (const d of LAP.days) m.set(d.day, {...(m.get(d.day) || {day: d.day, replies: 0, output: 0, input: 0, cache_write: 0, cache_read: 0}), hours: d.hours});
  return [...m.values()].sort((a, b) => a.day.localeCompare(b.day)); })();
const TOKEN_KINDS = Object.keys(KIND);
// what each measure plots: its stacked kinds, a day's value of a kind (at an estimate level), its format
const MEASURE = {
  households: {name: "Dutch household days", axis: "days of an average Dutch household's electricity", fmt: fmtHh, ranged: true,
    kinds: {tokens: {name: "tokens (energy, estimate)", color: "var(--series-1)"}, laptop: {name: "studies on your laptop (measured)", color: "var(--series-4)"}},
    of: (d, k, l = "mid") => (k === "tokens" ? TOKEN_KINDS.reduce((a, t) => a + tokWh(d, t, l), 0) : lapWh(d)) / HH_WH},
  tokens: {name: "tokens", axis: "tokens", fmt: fmtTok, kinds: KIND, of: (d, k) => d[k]},
  energy: {name: "energy", axis: "energy (Wh), estimate", fmt: fmtWh, ranged: true, kinds: KIND, of: tokWh},
  co2: {name: "CO₂ emission", axis: "CO₂ (kg), estimate", fmt: fmtKg, ranged: true, kinds: KIND, of: (d, k, l = "mid") => tokWh(d, k, l) / 1000 * TK.co2[l]},
  water: {name: "water used", axis: "water (litres), estimate", fmt: fmtL, ranged: true, kinds: KIND, of: (d, k, l = "mid") => tokWh(d, k, l) / 1000 * TK.water[l]},
  laptop: {name: "laptop studies", axis: "energy of your laptop (Wh)", fmt: fmtWh,
    kinds: {laptop: {name: "studies on your laptop (measured)", color: "var(--series-4)"}}, of: lapWh},
};
let tkMode = "households", tkCum = false; const tkHidden = new Set();
function renderTokens() {
  if (!DAYS.length) { $("#main").innerHTML = `<p class="empty-note">No Claude Code logs and no study runs found.</p>`; return; }
  const total = (mode, l = "mid") => DAYS.reduce((a, d) => a + Object.keys(MEASURE[mode].kinds).reduce((b, k) => b + MEASURE[mode].of(d, k, l), 0), 0);
  const sum = k => TK.days.reduce((a, d) => a + d[k], 0);
  const hours = LAP.days.reduce((a, d) => a + d.hours, 0);
  const range = mode => `range ${MEASURE[mode].fmt(total(mode, "low"))} to ${MEASURE[mode].fmt(total(mode, "high"))}`;
  // the totals only show; the buttons above the plot choose what it plots
  const tile = (mode, label, value, note, extra = "") => `<div class="card tile" data-m="${mode}"${extra}>
    <div class="k">${label}</div><div class="big">${value}</div><div class="k">${note}</div></div>`;
  const hhTok = total("energy") / HH_WH, hhLap = total("laptop") / HH_WH;
  $("#main").innerHTML = `
    <style>.tile{margin:0;padding:12px 14px}
      .tile .big{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
      .tile.hh .big{font-size:34px}</style>
    <p class="hint" style="margin:0 0 8px">Totals: ${sum("replies").toLocaleString("en-US")} replies in ${TK.sessions} conversations (${TK.days.length ? TK.days[0].day + " to " + TK.days.at(-1).day : "none"}) and ${hours.toFixed(1)} hours of study trials on your laptop.</p>
    <div id="tiles" style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:18px">
      ${tile("households", "Dutch household days of electricity", fmtHh(hhTok + hhLap),
        `tokens ${fmtHh(hhTok)} (range ${fmtHh(total("energy", "low") / HH_WH)}–${fmtHh(total("energy", "high") / HH_WH)}) + studies ${fmtHh(hhLap)} · one day = ${TK.household_kwh.toFixed(2)} kWh`, ' class="card tile hh"')}
      ${tile("laptop", "energy of studies on your laptop", fmtWh(total("laptop")),
        `${hours.toFixed(1)} h of trials × ${LAP.watts} W, measured · ${Object.entries(LAP.lessons).map(([l, h]) => `lesson ${l}: ${fmtWh(h * LAP.watts)}`).join(", ")}`)}
      ${tile("tokens", "tokens", fmtTok(total("tokens")), `of which Claude wrote ${fmtTok(sum("output"))} (${(100 * sum("output") / Math.max(1, total("tokens"))).toFixed(1)}%)`)}
      ${tile("energy", "energy of the tokens, estimate", fmtWh(total("energy")), `${range("energy")} · ≈ ${(total("energy") / (2 * LAP.watts)).toFixed(0)} two-hour studies on your laptop`)}
      ${tile("co2", "CO₂ of the tokens, estimate", fmtKg(total("co2")), `${range("co2")} · ≈ ${(total("co2") / 0.17).toFixed(0)} km by an average petrol car`)}
      ${tile("water", "water of the tokens, estimate", fmtL(total("water")), `${range("water")} · ≈ ${(total("water") / 0.5).toFixed(0)} half-litre bottles`)}
    </div>
    <section class="card">
      <h2 id="tktitle"></h2>
      <p class="hint" id="tkhint"></p>
      <div class="controls">
        <span class="seg" id="tkseg" style="margin:0">${Object.entries(MEASURE).map(([m, v]) => `<button data-m="${m}" aria-pressed="${tkMode === m}">${v.name}</button>`).join("")}</span>
        <span class="seg" id="tkcum" style="margin:0"><button data-c="0" aria-pressed="${!tkCum}">per day</button><button data-c="1" aria-pressed="${tkCum}">running total</button></span>
      </div>
      <div class="chips" id="tkchips"></div>
      <div id="tkplot"></div>
    </section>
    <section class="card">
      <h2>How the numbers are made</h2>
      <p class="hint">Your laptop's energy is measured; everything about the tokens is an estimate with a wide range. No AI company publishes the energy, CO₂ or water of a token. Each step multiplies the one before: tokens → energy → CO₂ and water. The low and high ends multiply the low and the high factors.</p>
      <ul>
        <li><b>Studies on your laptop:</b> the time of every trial of your studies in the Optuna store (all lessons, the search and its reruns) × ${LAP.watts} W, what the whole laptop drew while a study ran (measured on 12 Dec from how fast the battery emptied). Notebook runs and the time between trials are left out.</li>
        <li><b>A Dutch household day:</b> an average Dutch home used 1,727 kWh of electricity in 2024, net of its own solar panels (<a href="https://www.cbs.nl/nl-nl/longread/aanvullende-statistische-diensten/2025/de-energierekening-januari-2025/technische-toelichting" target="_blank" rel="noopener">CBS, De energierekening januari 2025</a>): ${TK.household_kwh.toFixed(2)} kWh a day. Gas for heating is left out.</li>
        <li><b>Energy of an output token:</b> ${TK.wh_per_1k.low}–${TK.wh_per_1k.high} Wh per 1,000 tokens (middle ${TK.wh_per_1k.mid}), the range published estimates give for large models
          (<a href="https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use" target="_blank" rel="noopener">Epoch AI, 2025</a>; Microsoft Research measured a median of 0.31 Wh per query for frontier-scale models:
          <a href="https://www.microsoft.com/en-us/research/?p=1170806" target="_blank" rel="noopener">Energy use of AI inference</a>).</li>
        <li><b>The other token kinds</b> are weighted to an output token by their price, as a stand-in for their compute: new input ${TK.weight.input}, a cache write ${TK.weight.cache_write}, a cache read ${TK.weight.cache_read}. Reading a token is much cheaper than writing one: the model reads a whole prompt in one parallel pass, but writes one token at a time.</li>
        <li><b>CO₂:</b> ${TK.co2.mid} kg per kWh, the US grid in 2024 (<a href="https://ember-energy.org/latest-insights/us-electricity-2025-special-report/insight-4-rising-demand-pushes-up-emissions-slight/" target="_blank" rel="noopener">Ember</a>: 0.384), with ${TK.co2.low} (mostly renewables) to ${TK.co2.high} (mostly gas and coal). Where your requests ran is not known. A car: about 0.17 kg per km.</li>
        <li><b>Water:</b> ${TK.water.low}–${TK.water.high} litres per kWh (middle ${TK.water.mid}): cooling water evaporated at the data centre plus the water used to make its electricity. Microsoft's data centres run from 1.8 to 12 L/kWh depending on place and season
          (<a href="https://arxiv.org/abs/2304.03271" target="_blank" rel="noopener">Li, Yang, Islam & Ren, Making AI Less "Thirsty"</a>; <a href="https://oecd.ai/en/wonk/how-much-water-does-ai-consume" target="_blank" rel="noopener">OECD.AI</a>).</li>
        <li><b>Why cache reads dominate the token count:</b> every reply re-reads the whole conversation so far (the instructions, your files, everything said). A long session with many tool calls re-reads millions of tokens: cheap per token, but many.</li>
        <li>Only the conversations whose logs are still on this laptop are counted; Claude Code may clear old logs.</li>
      </ul>
    </section>`;
  const title = () => { const M = MEASURE[tkMode];
    $("#tktitle").textContent = `${M.name[0].toUpperCase() + M.name.slice(1)} ${tkCum ? "in total, day by day" : "per day"}`;
    $("#tkhint").textContent = (Object.keys(M.kinds).length > 1 ? "Click a kind to hide it. " : "") +
      (M.ranged ? "The bars are the middle estimate; the whisker runs from the low to the high estimate. " : "") +
      (tkMode === "tokens" ? "Without the cache reads, the other kinds become visible. " : "") +
      (tkMode === "energy" || tkMode === "laptop" ? "The dashed line is one two-hour study on your laptop. " : "") +
      (tkMode === "households" ? "The dashed line is one day of an average Dutch home. " : "") + "Hover a bar for its numbers."; };
  const chips = () => { const K = MEASURE[tkMode].kinds; $("#tkchips").innerHTML = Object.keys(K).length < 2 ? "" : Object.entries(K).map(([k, v]) =>
    `<button class="chip" data-k="${k}" aria-pressed="${!tkHidden.has(k)}"><span style="background:${v.color};width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px"></span>${esc(v.name)}</button>`).join(""); };
  const setMode = m => { tkMode = m;
    for (const x of document.querySelectorAll("#tkseg button")) x.setAttribute("aria-pressed", x.dataset.m === m);
    title(); chips(); drawTokens(); };
  $("#tkchips").onclick = e => { const b = e.target.closest(".chip"); if (!b) return; const k = b.dataset.k;
    tkHidden.has(k) ? tkHidden.delete(k) : tkHidden.add(k); chips(); drawTokens(); };
  $("#tkseg").onclick = e => { const b = e.target.closest("button"); if (b) setMode(b.dataset.m); };
  $("#tkcum").onclick = e => { const b = e.target.closest("button"); if (!b) return; tkCum = b.dataset.c === "1";
    for (const x of $("#tkcum").children) x.setAttribute("aria-pressed", x === b); title(); drawTokens(); };
  title(); chips(); drawTokens();
}
function drawTokens() {
  const el = $("#tkplot"); if (!el) return;
  const W = Math.max(640, el.clientWidth), H = 380, m = {l: 70, r: 20, t: 14, b: 46};
  const M = MEASURE[tkMode], K = M.kinds;
  const kinds = Object.keys(K).filter(k => !tkHidden.has(k));
  const days = tkMode === "laptop" ? DAYS.filter(d => d.hours) : tkMode === "households" ? DAYS : DAYS.filter(d => d.replies);
  // per day, or the running total up to each day
  const acc = {};
  const rows = days.map(d => {
    const r = {day: d.day, replies: d.replies, hours: d.hours,
      lo: kinds.reduce((a, k) => a + M.of(d, k, "low"), 0), hi: kinds.reduce((a, k) => a + M.of(d, k, "high"), 0)};
    for (const k of Object.keys(K)) r[k] = M.of(d, k);
    if (tkCum) for (const k of [...Object.keys(K), "lo", "hi", "replies", "hours"]) { acc[k] = (acc[k] || 0) + r[k]; r[k] = acc[k]; }
    return r;
  });
  if (!rows.length) { el.innerHTML = `<p class="empty-note">Nothing to plot.</p>`; return; }
  const tops = rows.map(r => Math.max(kinds.reduce((a, k) => a + r[k], 0), M.ranged && kinds.length ? r.hi : 0));
  const ref = tkCum ? null : tkMode === "energy" || tkMode === "laptop" ? {v: 2 * LAP.watts, t: `one two-hour study on your laptop, ${2 * LAP.watts} Wh`}
    : tkMode === "households" ? {v: 1, t: `one day of an average Dutch home, ${TK.household_kwh.toFixed(2)} kWh`} : null;
  const ymax = Math.max(...tops, ref ? ref.v * 1.1 : 0) * 1.05 || 1;
  const nice = v => { const e = 10 ** Math.floor(Math.log10(v)); return [1, 2, 2.5, 5, 10].map(f => f * e).find(x => x >= v); };
  const step = nice(ymax / 5);
  const X = i => m.l + (i + 0.15) * (W - m.l - m.r) / rows.length, bw = 0.7 * (W - m.l - m.r) / rows.length;
  const Y = v => m.t + (1 - v / ymax) * (H - m.t - m.b);
  let g = "";
  for (let v = 0; v <= ymax; v += step) g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v === 0 ? "0" : M.fmt(v)}</text>`;
  rows.forEach((r, i) => {
    let y = 0;
    for (const k of kinds) { const h = r[k]; if (h <= 0) continue;
      g += `<rect x="${X(i)}" y="${Y(y + h)}" width="${bw}" height="${Math.max(0.5, Y(y) - Y(y + h))}" fill="${K[k].color}"/>`; y += h; }
    if (M.ranged && kinds.length) { const cx = X(i) + bw / 2;
      g += `<line x1="${cx}" x2="${cx}" y1="${Y(r.lo)}" y2="${Y(r.hi)}" stroke="var(--text-primary)" stroke-width="1.2"/>
            <line x1="${cx - 4}" x2="${cx + 4}" y1="${Y(r.hi)}" y2="${Y(r.hi)}" stroke="var(--text-primary)"/><line x1="${cx - 4}" x2="${cx + 4}" y1="${Y(r.lo)}" y2="${Y(r.lo)}" stroke="var(--text-primary)"/>`; }
    g += `<rect class="hit" data-i="${i}" x="${X(i) - 2}" y="${m.t}" width="${bw + 4}" height="${H - m.t - m.b}" fill="transparent"/>`;
    if (rows.length <= 24 || i % Math.ceil(rows.length / 24) === 0)
      g += `<text x="${X(i) + bw / 2}" y="${H - m.b + 16}" text-anchor="middle">${r.day.slice(5)}</text>`;
  });
  if (ref) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(ref.v)}" y2="${Y(ref.v)}" stroke="var(--text-secondary)" stroke-dasharray="5 4"/>
    <text x="${W - m.r}" y="${Y(ref.v) - 5}" text-anchor="end">${ref.t}</text>`;
  g += `<text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">day (month-day)</text>
        <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">${M.axis}</text>`;
  el.innerHTML = `<svg width="${W}" height="${H}">${g}</svg>`;
  el.onmousemove = e => { const t = e.target.closest(".hit"); if (!t) return hideTip(); const r = rows[+t.dataset.i];
    showTip(e, `<b>${r.day}</b>${tkCum ? " (running total)" : ""}<br>${(r.replies || 0).toLocaleString("en-US")} replies · ${(r.hours || 0).toFixed(1)} h of study trials<br>` +
      Object.keys(K).map(k => `<span class="k">${esc(K[k].name)}:</span> ${M.fmt(r[k])}`).join("<br>") +
      (M.ranged ? `<br><span class="k">shown kinds, range:</span> ${M.fmt(r.lo)} to ${M.fmt(r.hi)}` : "")); };
  el.onmouseleave = hideTip;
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
    <div class="controls"><label>study <select id="pick">${DATA.studies.map((o, j) =>
      `<option value="${j + 1}"${j === i ? " selected" : ""}>${esc(o.label)} · ${esc(o.name.replace(/^paul-/, ""))}${o.runs.length ? "" : " (not run yet)"}</option>`).join("")}</select></label>
      <span>${i > 0 ? `<a href="#s${i}">← previous</a>` : ""}${i > 0 && i < DATA.studies.length - 1 ? " · " : ""}${i < DATA.studies.length - 1 ? `<a href="#s${i + 2}">next →</a>` : ""}</span></div>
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
    ${s.inspiration ? `<section class="card">
      <h2>Where the idea came from</h2>
      ${s.inspiration.source || s.inspiration.text ? `
        ${s.inspiration.source ? `<p class="hint" style="margin-bottom:8px"><span class="tag">${esc(s.inspiration.source)}</span></p>` : ""}
        <p style="margin:0 0 12px">${esc(s.inspiration.text)}</p>` : `<p class="hint">No source noted: the idea came out of my previous studies.</p>`}
      <dl>
        ${s.inspiration.changed ? `<dt>What changed</dt><dd>${esc(s.inspiration.changed)} <span class="k">(compared with the previous study)</span></dd>` : ""}
        ${s.inspiration.showed ? `<dt>What it showed</dt><dd>${esc(s.inspiration.showed)}</dd>` : ""}
      </dl>
    </section>` : ""}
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
    $("#drawing").innerHTML = !src ? `<p class="empty-note">No drawing yet: run <code>uv run scripts/draw_page_paul.py --lesson ${DATA.lesson}</code>.</p>`
      : view === "words" ? src
      : `<img alt="${esc(s.name)} as formulas" src="${src}">`;
  };
  show();
  $("#pick").onchange = e => { location.hash = "s" + e.target.value; };
  $(".seg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    view = b.dataset.v; for (const x of document.querySelectorAll(".seg button")) x.setAttribute("aria-pressed", x === b); show(); });
}

addEventListener("resize", () => { const h = location.hash || "#front";
  if (h === "#front") drawPareto(); else if (h === "#viz") drawCurves(); else if (h === "#tokens") drawTokens(); else if (h === "#class") drawClassPareto(); });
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
        "class": class_runs(args.lesson),
        "focus": focus(folder),
        "notes": notes(folder),
        "tokens": token_usage(),
    }
    if args.lesson in NO_F1:
        for run in [r for s in data["studies"] for r in s["runs"]] + data["refs"]:
            run["f1"] = None
    out = args.out or Path(f"artefacts/dashboard/lesson{args.lesson}.html")
    out.parent.mkdir(parents=True, exist_ok=True)

    page = (
        PAGE.replace("__LESSON__", str(args.lesson))
        .replace("__WHEN__", html.escape(datetime.now().strftime("%d %b %Y, %H:%M")))
        .replace("__KIT__", kit_assets())
        .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )
    out.write_text(page, encoding="utf-8")
    n_runs = sum(len(s["runs"]) for s in data["studies"])
    print(f"{out}: {len(data['studies'])} studies, {n_runs} runs")


if __name__ == "__main__":
    main()
