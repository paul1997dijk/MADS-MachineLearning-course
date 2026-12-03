"""Draw the design of every study of a lesson, and write the picture of my page.

Run it from the root of the course repository, for any lesson:

    uv run scripts/draw_page_paul.py --lesson 2 --rank recall:S

How a design is drawn, the same for every lesson:

- the space: for a study that has run, the search space its runs carry in the Optuna
  store (`search_space` on `lesson<N>-study-<name>-runs`); for the study in `study.py`
  that has not run yet, its `SPACE`;
- the model: built the way the study builds it, `make_model(config, data)` of the
  lesson's `study.py` with the data of its harness, from the space's fixed values. A
  searched on/off stage (`@option` in `designs.py`) is switched on, so it is drawn; any
  other searched axis takes the value of the study's best trial (its low end before the
  study has run);
- the stages: `DESIGN.trace` runs one example through that model and names every stage
  it runs, with the shape it gives. A stage whose `@option` axis is searched is orange
  and dashed. A run of stages that repeats (a block, `depth` times) is drawn once, in a
  frame that says how often; the side column lists the shape after every repeat. A
  stage that holds the loop (its code calls the repeated stages) is named at the top of
  the frame, with the shape it gives out below it;
- a side branch inside a repeat (a stage whose result the holder adds onto the main
  path, `block = block + skip`) is drawn in a lane beside the main path, forked from the
  repeat's input and joined in a plus where it is added;
- the parameter count: of the model built for every combination of the searched on/off
  stages.

What it writes into `notebooks/<lesson>/exercises/`:

- `model-<study>.svg` for every study;
- `page-picture.html`: per study the five runs with the highest `--rank` metric, then
  every drawing. If `page.toml` names no picture yet, it is set to this file.
"""

import argparse
import ast
import html
import importlib
import inspect
import itertools
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import optuna
import torch
from vectormesh.design import axis_of

ROOT = Path(__file__).resolve().parent.parent
STORE = "sqlite:///artefacts/optuna/studies.db"
TOP = 5

INK, MUTED, LINE, BLUE, PALE = "#1f2933", "#52606d", "#9aa5b1", "#3d5a80", "#eef3f8"
ORANGE, ORANGE_BG, ORANGE_INK = "#d9822b", "#fff4e5", "#8a4b0f"
MONO = "Consolas, ui-monospace, monospace"
WIDTH = 760
TRUE, FALSE = "true", "false"


# ---- the lesson -------------------------------------------------------------------------


def lesson_folder(lesson: int) -> Path:
    found = sorted((ROOT / "notebooks").glob(f"{lesson}_*/exercises"))
    if not found:
        raise SystemExit(f"no notebooks/{lesson}_*/exercises folder")
    return found[0]


def load(folder: Path) -> tuple[ModuleType, ModuleType, ModuleType]:
    """The lesson's `study`, `designs` and `harness`, imported as `study.py` imports
    them: with its own folder on the path."""
    sys.path.insert(0, str(folder))
    try:
        study = importlib.import_module("study")
    except ValueError as error:
        raise SystemExit(
            f"{folder.relative_to(ROOT)}/study.py is not filled in yet ({error}); "
            "write its STUDY and IDEA first"
        ) from error
    return study, importlib.import_module("designs"), importlib.import_module("harness")


# ---- a search space, read from its one line ---------------------------------------------


@dataclass(frozen=True)
class Axis:
    """One axis of a space: a fixed value, a choice, or a range."""

    fixed: str | None = None
    choices: tuple[str, ...] = ()
    low: str = ""
    high: str = ""
    log: bool = False

    @property
    def searched(self) -> bool:
        return self.fixed is None

    def text(self) -> str:
        if self.fixed is not None:
            return self.fixed
        if self.choices:
            return " or ".join(self.choices)
        return f"{self.low} – {self.high}" + (" (log)" if self.log else "")


def parse(line: str) -> dict[str, Axis]:
    """`Space.line()` back into axes: `a=1 | b in {x,y} | c ~ logU(1e-4, 1e-2)`."""
    axes: dict[str, Axis] = {}
    for part in line.split(" | "):
        if m := re.fullmatch(r"(\w+) in \{(.*)\}", part):
            axes[m[1]] = Axis(choices=tuple(m[2].split(",")))
        elif m := re.fullmatch(r"(\w+) ~ (\w+)\((.*), (.*)\)", part):
            axes[m[1]] = Axis(low=m[3], high=m[4], log=m[2].lower().startswith("log"))
        elif m := re.fullmatch(r"(\w+)=(.*)", part):
            axes[m[1]] = Axis(fixed=m[2])
    return axes


def typed(text: str) -> object:
    """A value of a space line as Python: true, 3, 0.19, pool."""
    if text in (TRUE, FALSE):
        return text == TRUE
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


@dataclass(frozen=True)
class Study:
    name: str
    idea: str
    axes: dict[str, Axis]
    trials: list[optuna.trial.FrozenTrial]
    best: dict[str, object]


def studies(lesson: int, study: ModuleType, leave_out: set[str]) -> list[Study]:
    """Every study of the lesson in the store, in the order they were made, then the
    study of `study.py` if it has not run yet."""
    prefix = f"lesson{lesson}-study-"
    found: list[Study] = []
    for summary in optuna.get_all_study_summaries(STORE):
        name = summary.study_name
        short = name.removeprefix(prefix)
        if not name.startswith(prefix) or name.endswith("-runs") or short in leave_out:
            continue
        try:
            runs = optuna.load_study(study_name=f"{name}-runs", storage=STORE)
        except KeyError:
            continue
        lines = [
            t.user_attrs["search_space"]
            for t in runs.trials
            if "search_space" in t.user_attrs
        ]
        if not lines:
            continue
        search = optuna.load_study(study_name=name, storage=STORE)
        done = [t for t in search.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best = dict(search.best_trial.params) if done else {}
        found.append(
            Study(
                short,
                str(search.user_attrs.get("idea", "")),
                parse(lines[0]),
                done,
                best,
            )
        )
    current = study.STUDY.lower()
    if (
        current not in {s.name for s in found}
        and current not in leave_out
        and current != "name-your-study"
    ):
        found.append(Study(current, str(study.IDEA), parse(study.SPACE.line()), [], {}))
    return found


# ---- the model a space draws ------------------------------------------------------------


def options_of(designs: ModuleType) -> dict[str, str]:
    """Stage name -> the `@option` axis that decides it."""
    module = designs.DESIGN.module
    return {
        name: axis for name, stage in vars(module).items() if (axis := axis_of(stage))
    }


def config_of(
    s: Study, options: set[str], switch: dict[str, bool] | None = None
) -> dict[str, object]:
    """The config the drawing builds: fixed values as they are, a searched option on (or
    as `switch` says), any other searched axis at the best trial's value or its low end."""
    config: dict[str, object] = {}
    for name, axis in s.axes.items():
        if not axis.searched:
            config[name] = typed(axis.fixed or "")
        elif name in options:
            config[name] = True if switch is None else switch[name]
        elif name in s.best:
            config[name] = s.best[name]
        else:
            config[name] = typed(axis.choices[0] if axis.choices else axis.low)
    return config


def build(
    study: ModuleType, harness: ModuleType, config: dict[str, object]
) -> tuple[torch.nn.Module, object]:
    lesson_harness = getattr(study, "STUDY_HARNESS", harness.HARNESS)
    data = lesson_harness.data(config)
    return study.make_model(config, data), data


def n_params(
    s: Study, study: ModuleType, harness: ModuleType, options: set[str]
) -> str:
    searched = [a for a in s.axes if a in options and s.axes[a].searched]
    counts = []
    for combo in itertools.product((False, True), repeat=len(searched)):
        model, _ = build(
            study,
            harness,
            config_of(s, options, dict(zip(searched, combo, strict=True))),
        )
        counts.append(sum(p.numel() for p in model.parameters()))
    low, high = min(counts), max(counts)
    return f"{low:,} parameters" if low == high else f"{low:,} – {high:,} parameters"


def repeat(names: list[str]) -> tuple[int, int, int]:
    """The longest run of stages that repeats back to back: (start, length, times)."""
    best = (0, 0, 1)
    for start in range(len(names)):
        for length in range(1, (len(names) - start) // 2 + 1):
            pattern = names[start : start + length]
            times = 1
            while (
                names[start + times * length : start + (times + 1) * length] == pattern
            ):
                times += 1
            if times > 1 and length * times > best[1] * best[2]:
                best = (start, length, times)
    return best


# ---- the drawing ------------------------------------------------------------------------


class Canvas:
    """A column of boxes and arrows, drawn top to bottom."""

    def __init__(self, marker: str) -> None:
        self.marker = marker
        self.parts: list[str] = []
        self.y = 90

    def text(
        self,
        x: int,
        y: int,
        s: str,
        size: int = 14,
        weight: int | None = None,
        fill: str = INK,
        anchor: str = "middle",
        mono: bool = False,
        extra: str = "",
    ) -> None:
        w = f" font-weight='{weight}'" if weight else ""
        f = f" font-family='{MONO}'" if mono else ""
        self.parts.append(
            f"<text x='{x}' y='{y}' font-size='{size}' fill='{fill}' "
            f"text-anchor='{anchor}'{w}{f}{extra}>{html.escape(s)}</text>"
        )

    def line(self, points: list[tuple[int, int]], head: bool = False) -> None:
        """A line through `points`, with an arrowhead at its end when `head`."""
        at = " ".join(f"{x},{y}" for x, y in points)
        end = f" marker-end='url(#{self.marker})'" if head else ""
        self.parts.append(
            f"<polyline points='{at}' fill='none' stroke='{MUTED}' "
            f"stroke-width='1.5'{end}/>"
        )

    def plus(self, x: int, y: int) -> None:
        """The add where two paths meet: a circle with a plus, centred on (x, y)."""
        self.parts.append(
            f"<circle cx='{x}' cy='{y}' r='10' fill='#ffffff' stroke='{BLUE}' "
            f"stroke-width='1.5'/>"
            f"<path d='M{x - 6},{y} H{x + 6} M{x},{y - 6} V{y + 6}' stroke='{BLUE}' "
            f"stroke-width='1.5'/>"
        )

    def arrow(self, length: int, label: str = "", x: int = 260) -> None:
        y0, y1 = self.y, self.y + length - 2
        self.parts.append(
            f"<line x1='{x}' y1='{y0}' x2='{x}' y2='{y1}' stroke='{MUTED}' "
            f"stroke-width='1.5' marker-end='url(#{self.marker})'/>"
        )
        if label:
            self.text(
                x + 12,
                (y0 + y1) // 2 + 5,
                label,
                12,
                fill=MUTED,
                anchor="start",
                mono=True,
            )
        self.y += length

    def box(
        self, title: str, sub: str = "", kind: str = "plain", x: int = 60, w: int = 400
    ) -> None:
        h = 56 if sub else 44
        fill, stroke, ink, dash, sw = "#ffffff", BLUE, INK, "", "1.5"
        if kind == "end":
            fill = PALE
        if kind == "searched":
            fill, stroke, ink, dash, sw = (
                ORANGE_BG,
                ORANGE,
                ORANGE_INK,
                " stroke-dasharray='7 4'",
                "2",
            )
        self.parts.append(
            f"<rect x='{x}' y='{self.y}' width='{w}' height='{h}' rx='8' "
            f"fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{dash}/>"
        )
        mid = x + w // 2
        if sub:
            self.text(mid, self.y + 24, title, weight=600, fill=ink)
            self.text(
                mid, self.y + 44, sub, 12, fill=MUTED if kind != "searched" else ink
            )
        else:
            self.text(mid, self.y + h // 2 + 5, title, fill=ink)
        self.y += h


def shape(t: tuple[int, ...]) -> str:
    return "(B, " + ", ".join(str(n) for n in t[1:]) + ")" if t else "()"


def doc_line(designs: ModuleType, stage: str) -> str:
    """The first line of a stage's docstring, if it has one."""
    doc = getattr(designs.DESIGN.module, stage, None).__doc__ or ""
    return doc.strip().splitlines()[0][:60] if doc.strip() else ""


def calls(designs: ModuleType, stage: str, inner: list[str]) -> bool:
    """Whether the code of `stage` calls one of the `inner` stages: then it holds them, and
    the trace names it after them, since a stage is recorded when it returns."""
    try:
        source = inspect.getsource(getattr(designs.DESIGN.module, stage))
    except (OSError, TypeError):
        return False
    return any(f"self.{name}(" in source for name in inner)


def side_branch(
    designs: ModuleType, holder: str | None, pattern: list[str]
) -> set[int]:
    """The places in `pattern` (the stages of one repeat) that run on a side branch: in
    the code of `holder`, a stage whose result goes into a name that is then added onto
    the main path (`block = block + skip`). Empty when the code shows no such add."""
    if holder is None:
        return set()
    try:
        tree = ast.parse(
            textwrap.dedent(inspect.getsource(getattr(designs.DESIGN.module, holder)))
        )
    except (OSError, TypeError, SyntaxError):
        return set()
    called: list[
        tuple[int, str, str]
    ] = []  # (line, stage, the name its result goes into)
    side: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target, value = node.targets[0], node.value
        if not isinstance(target, ast.Name):
            continue
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id == "self"
        ):
            called.append((node.lineno, value.func.attr, target.id))
        if (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Add)
            and isinstance(value.left, ast.Name)
            and isinstance(value.right, ast.Name)
        ):
            side |= {value.left.id, value.right.id} - {target.id}
    called.sort()  # ast.walk is breadth first; the calls in the order of the code
    found, at = set(), 0
    for j, stage in enumerate(pattern):
        while at < len(called) and called[at][1] != stage:
            at += 1
        if at == len(called):
            return set()
        if called[at][2] in side:
            found.add(j)
        at += 1
    return found if len(found) < len(pattern) else set()


def draw(s: Study, study: ModuleType, designs: ModuleType, harness: ModuleType) -> str:
    stage_axis = options_of(designs)
    options = set(stage_axis.values())
    config = config_of(s, options)
    model, data = build(study, harness, config)
    trace = designs.DESIGN.trace(model, data.example)  # ty: ignore[missing-attribute]
    names = [t.stage for t in trace]
    start, length, times = repeat(names[1:])
    start += 1
    # the stage right after the repeats that calls them holds the loop: its name goes on
    # the frame, not in a box below it
    after = start + length * times
    holder = (
        names[after]
        if length
        and after < len(names)
        and calls(designs, names[after], names[start : start + length])
        else None
    )
    # the stages of one repeat that run beside the main path, by their place in it
    side = side_branch(designs, holder, names[start : start + length])

    marker = "m-" + re.sub(r"[^a-z0-9-]", "", s.name)
    c = Canvas(marker)

    def kind_of(stage: str) -> str:
        axis = stage_axis.get(stage)
        return (
            "searched"
            if axis and s.axes.get(axis, Axis(fixed="")).searched
            else "plain"
        )

    def stage_box(i: int, x: int = 60, w: int = 400) -> None:
        stage = names[i]
        k = kind_of(stage)
        title = stage + (
            f"  (@option {stage_axis[stage]}: searched)" if k == "searched" else ""
        )
        c.box(title, doc_line(designs, stage), k, x, w)

    def branched(top: int) -> int:
        """One repeat with a side branch: the main path in the left column, the side
        branch in a lane on the right, forked from the repeat's input and added back
        in a plus. Returns the bottom of the frame."""
        mid, lane, lane_x, lane_w = 196, 415, 360, 110
        fork, first = top + 26, c.y
        main = [j for j in range(length) if j not in side]
        c.line([(260, top), (260, fork)])
        c.line([(mid, fork), (lane, fork)])
        c.line([(mid, fork), (mid, first - 2)], head=True)
        c.line([(lane, fork), (lane, first - 2)], head=True)
        # the side lane first, so the plus comes below its last box
        for n, j in enumerate(sorted(side)):
            stage = names[start + j]
            c.box(stage, "", kind_of(stage), lane_x, lane_w)
            if n < len(side) - 1:
                c.line([(lane, c.y), (lane, c.y + 22)], head=True)
                c.y += 24
        lane_bottom = c.y
        c.y = first
        for n, j in enumerate(main):
            stage_box(start + j, 48, 296)
            if n < len(main) - 1:
                c.arrow(24, shape(trace[start + j].shape), x=mid)
        c.arrow(
            max(24, lane_bottom + 14 - c.y), shape(trace[start + main[-1]].shape), x=mid
        )
        at = c.y + 10
        c.plus(mid, at)
        c.line([(lane, lane_bottom), (lane, at), (mid + 12, at)], head=True)
        c.y = at + 10
        out = c.y + 12
        c.line([(mid, c.y), (mid, out), (260, out), (260, out + 14)])
        return out + 14

    c.box("input", "one example of the data", "end")
    c.arrow(34, shape(trace[0].shape))
    i = 1
    top = bottom = 0
    while i < len(names):
        if length and i == start:
            top = c.y + 26
            c.y += 40 + (22 if holder else 0)  # room for the name of the holder
            if side:
                bottom = branched(top)
            else:
                for j in range(start, start + length):
                    stage_box(j, 80, 360)
                    if j < start + length - 1:
                        c.arrow(24, shape(trace[j].shape))
                bottom = c.y + 18
            c.parts.append(
                f"<rect x='36' y='{top}' width='448' height='{bottom - top}' rx='12' "
                f"fill='none' stroke='{LINE}' stroke-width='1.5' stroke-dasharray='6 5'/>"
            )
            c.text(470, top + 18, f"× {times}", 13, 700, MUTED, "end")
            c.y = bottom
            last = start + length * times - 1
            i = start + length * times
            if holder:
                k = kind_of(holder)
                c.text(
                    52,
                    top + 18,
                    holder
                    + (
                        f"  (@option {stage_axis[holder]}: searched)"
                        if k == "searched"
                        else ""
                    ),
                    13,
                    700,
                    ORANGE_INK if k == "searched" else BLUE,
                    "start",
                )
                c.arrow(
                    40,
                    f"{shape(trace[i].shape)} out of {holder}"
                    + f"  ({shape(trace[last].shape)} after {times}×)",
                )
                i += 1
            else:
                c.arrow(40, shape(trace[last].shape) + f" after {times}×")
            continue
        stage_box(i, w=400)
        if i < len(names) - 1:
            c.arrow(34, shape(trace[i].shape))
        i += 1
    c.arrow(32, shape(trace[-1].shape))
    height = c.y + 10

    # the side column: what is searched, what is fixed, the shape after every repeat
    y = 112
    searched = [n for n, a in s.axes.items() if a.searched]
    c.text(516, y, "Searched", 13, 700, ORANGE_INK, "start")
    for n in searched or ["nothing"]:
        y += 20
        c.text(
            516,
            y,
            f"{n}: {s.axes[n].text()}" if n in s.axes else n,
            12,
            None,
            ORANGE_INK,
            "start",
        )
    y += 34
    c.text(516, y, "Fixed", 13, 700, anchor="start")
    fixed = [
        f"{n} {a.fixed}" for n, a in s.axes.items() if not a.searched and n != "dataset"
    ]
    for j in range(0, len(fixed), 2):
        y += 18
        c.text(516, y, ", ".join(fixed[j : j + 2]), 11, anchor="start")
    if length:
        y = max(y + 34, top + 20)
        c.text(
            516,
            y,
            f"Shape after each × ({'the add' if side else names[start + length - 1]})",
            12,
            700,
            anchor="start",
        )
        for r in range(times):
            y += 18
            c.text(
                516,
                y,
                f"{r + 1}: {shape(trace[start + length * (r + 1) - 1].shape)}",
                12,
                anchor="start",
                mono=True,
            )
    height = max(height, y + 30)

    drawn_at = [
        f"{n}={config[n]:.3g}" if isinstance(config[n], float) else f"{n}={config[n]}"
        for n in searched
        if n not in options
    ]
    note = (
        (
            " Shapes drawn at "
            + ", ".join(drawn_at)
            + ("" if s.best else " (not run yet)")
            + "."
        )
        if drawn_at
        else ""
    )
    legend = f"Shapes are (batch, ...). {n_params(s, study, harness, options)}.{note} Orange, dashed: searched."
    defs = (
        f"<defs><marker id='{marker}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' "
        f"markerHeight='7' orient='auto-start-reverse'><path d='M0 0 L10 5 L0 10 z' "
        f"fill='{MUTED}'/></marker></defs>"
    )
    head = (
        f"<rect width='{WIDTH}' height='{height + 30}' rx='14' fill='#fbfaf7'/>"
        f"<text x='40' y='40' font-size='20' font-weight='700' fill='{INK}'>{html.escape(s.name)}</text>"
        f"<text x='40' y='64' font-size='13' fill='{MUTED}'>{html.escape(s.idea[:110])}</text>"
    )
    foot = f"<text x='40' y='{height + 14}' font-size='11' fill='{MUTED}'>{html.escape(legend[:150])}</text>"
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {height + 30}' "
        f"font-family='system-ui, -apple-system, Segoe UI, Roboto, sans-serif' role='img' "
        f"aria-label='the design of {html.escape(s.name)}'>{defs}{head}{''.join(c.parts)}{foot}</svg>"
    )


# ---- the page picture -------------------------------------------------------------------


def metric(t: optuna.trial.FrozenTrial, rank: str) -> float:
    """`objective`, a metric (`accuracy`), or a metric of one class (`recall:S`)."""
    if rank == "objective":
        return float(t.value or 0.0)
    m = t.user_attrs["metrics"]
    name, _, cls = rank.partition(":")
    return float(m[name][cls] if cls else m[name])


def setting(t: optuna.trial.FrozenTrial) -> str:
    out = []
    for name, v in t.params.items():
        if isinstance(v, bool):
            out.append(f"{name} {'on' if v else 'off'}")
        elif isinstance(v, float):
            out.append(f"{name} {v:.2e}" if name == "lr" else f"{name} {v:.2f}")
        else:
            out.append(f"{name} {v}")
    return ", ".join(out) or "(nothing searched)"


def page(found: list[Study], drawings: list[str], rank: str) -> str:
    rows = []
    for s in (s for s in found if s.trials):
        ranked = sorted(s.trials, key=lambda t: -metric(t, rank))[:TOP]
        for i, t in enumerate(ranked):
            first = (
                (
                    f"<td rowspan='{len(ranked)}'>{html.escape(s.name)}<br>"
                    f"<span style='opacity:.7'>{len(s.trials)} trials</span></td>"
                )
                if i == 0
                else ""
            )
            rows.append(
                f"<tr{' class=first' if i == 0 else ''}>{first}<td>{i + 1}</td><td>{t.number}</td>"
                f"<td>{html.escape(setting(t))}</td><td>{float(t.value or 0):.3f}</td>"
                f"<td><b>{metric(t, rank):.3f}</b></td></tr>"
            )
    table = (
        (
            f"<h3 style='margin:0 0 .4em'>The five runs with the highest {html.escape(rank)}, per study</h3>"
            "<div style='overflow-x:auto'><table style='border-collapse:collapse;font-size:14px;"
            "font-variant-numeric:tabular-nums;width:100%'>"
            "<thead><tr style='text-align:left;border-bottom:1px solid currentColor'>"
            "<th>study</th><th>rank</th><th>trial</th><th>setting</th><th>objective</th>"
            f"<th>{html.escape(rank)}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
            "<p style='font-size:13px;opacity:.8'>Each row is one search trial, trained once.</p>"
        )
        if rows
        else ""
    )
    grid = "".join(f"<figure style='margin:0'>{d}</figure>" for d in drawings)
    return (
        "<div class='paul-studies'>"
        "<style>.paul-studies table td,.paul-studies table th{padding:4px 8px}"
        ".paul-studies table td{vertical-align:top}"
        ".paul-studies tbody tr.first{border-top:2px solid rgba(127,127,127,.6)}"
        ".paul-studies svg{width:100%;height:auto;display:block;border-radius:14px}</style>"
        f"{table}<h3 style='margin:1.2em 0 .4em'>The design of every study</h3>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px'>"
        f"{grid}</div></div>"
    )


def name_picture(folder: Path) -> None:
    """Point `page.toml` at the picture, unless it already names another one."""
    toml = folder / "page.toml"
    if not toml.exists():
        print("no page.toml yet: `make page` writes it; run this script again after")
        return
    text = toml.read_text(encoding="utf-8")
    m = re.search(r'^picture = "(.*)"$', text, re.MULTILINE)
    if m and m[1] in ("", "page-picture.html"):
        toml.write_text(
            text.replace(m[0], 'picture = "page-picture.html"'), encoding="utf-8"
        )
    elif m:
        print(f'page.toml names another picture ("{m[1]}"); left as it is')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lesson", type=int, required=True)
    parser.add_argument(
        "--rank",
        default="objective",
        help="what the table ranks by: objective, accuracy, recall:S, ...",
    )
    parser.add_argument(
        "--leave-out", nargs="*", default=[], help="studies left off the page"
    )
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folder = lesson_folder(args.lesson)
    study, designs, harness = load(folder)
    found = studies(args.lesson, study, set(args.leave_out))
    drawings = []
    for s in found:
        picture = draw(s, study, designs, harness)
        (folder / f"model-{s.name}.svg").write_text(picture, encoding="utf-8")
        drawings.append(picture)
        print(
            f"model-{s.name}.svg",
            f"({len(s.trials)} trials)" if s.trials else "(not run yet)",
        )
    (folder / "page-picture.html").write_text(
        page(found, drawings, args.rank), encoding="utf-8"
    )
    name_picture(folder)
    print(folder.relative_to(ROOT) / "page-picture.html")


if __name__ == "__main__":
    main()
