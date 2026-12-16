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
- a mixture of experts (a module with a `router` and `experts`) is drawn in a frame: a
  wide router, the experts as a row of small boxes with the chosen one lit, and a zoom on
  one expert (its layers, or its formulas);
- a side branch inside a repeat (a stage whose result the holder adds onto the main
  path, `block = block + skip`) is drawn in a lane beside the main path, forked from the
  repeat's input and joined in a plus where it is added;
- the parameter count: of the model built for every combination of the searched on/off
  stages.

Every study is drawn twice, in the same layout: once in words (the name of every stage
and the first line of its docstring) and once as formulas. For the formulas, the trace
also records which torch layers run inside each stage (Conv2d, BatchNorm2d, GELU, Linear,
...), with their weights' shapes, and writes each layer as its formula; a stage of several
layers is written as one line per layer (`h1 = GELU(W1 x + b1)`), and a stage without
layers by what it does to the shape.

What it writes into `notebooks/<lesson>/exercises/`:

- `model-<study>.html` (in words: a diagram of the diagram kit of
  `pages/huiswerk/diagram-kit.html`, an `<nn-flow>`) and `model-<study>-math.svg` (as
  formulas) for every study;
- `page-picture.html`: per study the five runs with the highest `--rank` metric, then
  every diagram, with the kit's script and stylesheet inlined so it draws. If `page.toml` names no picture yet, it is set to this file.
"""

import argparse
import ast
import html
import importlib
import inspect
import itertools
import os
import re
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType

import optuna
import torch
from vectormesh.design import axis_of

ROOT = Path(__file__).resolve().parent.parent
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


TOP = 5

INK, MUTED, LINE, BLUE, PALE = "#1f2933", "#52606d", "#9aa5b1", "#3d5a80", "#eef3f8"
ORANGE, ORANGE_BG, ORANGE_INK = "#d9822b", "#fff4e5", "#8a4b0f"
MONO = "Consolas, ui-monospace, monospace"
MATH = "Cambria Math, STIX Two Math, Latin Modern Math, Times New Roman, serif"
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
    for summary, _ in all_summaries().values():
        name = summary.study_name
        short = name.removeprefix(prefix)
        if not name.startswith(prefix) or name.endswith("-runs") or short in leave_out:
            continue
        try:
            runs = optuna.load_study(
                study_name=f"{name}-runs", storage=storage_of(f"{name}-runs")
            )
        except KeyError:
            continue
        lines = [
            t.user_attrs["search_space"]
            for t in runs.trials
            if "search_space" in t.user_attrs
        ]
        if not lines:
            continue
        search = optuna.load_study(study_name=name, storage=storage_of(name))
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
        elif axis.choices and "dropout" in name:
            # a searched dropout is drawn at its highest, so it shows (at 0 it is skipped)
            config[name] = typed(max(axis.choices, key=lambda c: float(c)))
        elif name in s.best:
            config[name] = s.best[name]
        elif axis.choices and ("depth" in name or "blocks" in name):
            # before any run, a searched depth is drawn at its deepest, so the
            # repeated block shows in its frame
            config[name] = typed(max(axis.choices, key=lambda c: float(c)))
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

    def formulas(
        self, lines: list[str], kind: str = "plain", x: int = 60, w: int = 400
    ) -> None:
        """A box of formulas, one per line, in a math font."""
        h = 25 + 19 * len(lines)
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
        for k, line in enumerate(lines):
            self.text(
                x + w // 2,
                self.y + 28 + 19 * k,
                line,
                14,
                fill=ink,
                extra=f" font-family='{MATH}'",
            )
        self.y += h


def shape(t: tuple[int, ...]) -> str:
    return "(B, " + ", ".join(str(n) for n in t[1:]) + ")" if t else "()"


SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def space(dims: tuple[int, ...] | torch.Size) -> str:
    """ℝ with the dimensions as a superscript: ℝ⁸ˣ¹ˣ³ˣ³."""
    return "ℝ" + "ˣ".join(str(d).translate(SUP) for d in dims)


def sub(k: int) -> str:
    return str(k).translate(SUB)


def has_weights(mod: torch.nn.Module) -> bool:
    return isinstance(
        mod, torch.nn.Linear | torch.nn.Conv1d | torch.nn.Conv2d | torch.nn.Embedding
    )


def skipped(mod: torch.nn.Module) -> bool:
    """A layer that does nothing here: the identity, or dropout with p = 0."""
    return isinstance(mod, torch.nn.Identity) or (
        isinstance(mod, torch.nn.Dropout) and mod.p == 0
    )


def conv_star(mod: torch.nn.Module) -> str:
    stride = getattr(mod, "stride", (1,))[0]
    return "∗" + (sub(stride) if stride != 1 else "")


def wrap_name(mod: torch.nn.Module) -> str:
    """The short name of a layer without weights, when it wraps another: GELU(...)."""
    names = {
        "BatchNorm1d": "BN",
        "BatchNorm2d": "BN",
        "LayerNorm": "LN",
        "RMSNorm": "RMS",
        "Dropout": "drop",
        "MaxPool2d": "maxpool",
        "AvgPool2d": "avgpool",
    }
    n = type(mod).__name__
    return names.get(n, n)


def definition(mod: torch.nn.Module, x: str = "x") -> list[str]:
    """One layer on its own, as its formula."""
    n = type(mod).__name__
    if isinstance(mod, torch.nn.Conv1d | torch.nn.Conv2d):
        return [f"y = W {conv_star(mod)} {x} + b", f"W ∈ {space(mod.weight.shape)}"]
    if isinstance(mod, torch.nn.Linear):
        return [f"y = W{x} + b", f"W ∈ {space(mod.weight.shape)}"]
    if isinstance(mod, torch.nn.Embedding):
        return [f"y = E[{x}]", f"E ∈ {space(mod.weight.shape)}"]
    if isinstance(mod, torch.nn.BatchNorm1d | torch.nn.BatchNorm2d):
        return ["y = γ·x̂ + β", f"x̂ = ({x} − μ) / σ"]
    if isinstance(mod, torch.nn.LayerNorm):
        return ["y = γ·x̂ + β", f"x̂ = ({x} − μ) / σ"]
    if n == "RMSNorm":
        return [f"y = γ·{x} / rms({x})"]
    if isinstance(mod, torch.nn.GELU):
        return [f"y = {x}·Φ({x})"]
    if isinstance(mod, torch.nn.ReLU):
        return [f"y = max(0, {x})"]
    if isinstance(mod, torch.nn.SiLU):
        return [f"y = {x}·σ({x})"]
    if isinstance(mod, torch.nn.Sigmoid):
        return [f"y = σ({x})"]
    if isinstance(mod, torch.nn.Tanh):
        return [f"y = tanh({x})"]
    if isinstance(mod, torch.nn.Dropout):
        return [f"y = m ⊙ {x} / (1 − p)", f"m ~ Bernoulli(1 − p), p = {mod.p:.2g}"]
    pools = (
        torch.nn.MaxPool1d,
        torch.nn.AvgPool1d,
        torch.nn.MaxPool2d,
        torch.nn.AvgPool2d,
    )
    if isinstance(mod, pools):
        k = mod.kernel_size if isinstance(mod.kernel_size, int) else mod.kernel_size[0]
        how = "max" if "Max" in n else "mean"
        window = f"{k}×{k}" if n.endswith("2d") else f"{k} steps"
        return [f"y = {how} of {x} over {window}"]
    if isinstance(mod, torch.nn.GRU | torch.nn.LSTM | torch.nn.RNN):
        return [
            f"h_t = {n}({x}_t, h_(t−1)),  t = 1 … T",
            f"h_t ∈ {space((mod.hidden_size * (2 if mod.bidirectional else 1),))}",
        ]
    if n == "GaussianNoise":
        return [f"y = {x} + ε,  ε ~ N(0, σ²)  (training only)", f"σ = {mod.sigma:g}"]
    return [f"y = {n}({x})"]


def returned_formula(designs: ModuleType, stage: str) -> str:
    """The formula of a stage that returns a sum or a product of two of its arguments
    (`return features + block`), or "" when its return line is something else."""
    try:
        tree = ast.parse(
            textwrap.dedent(inspect.getsource(getattr(designs.DESIGN.module, stage)))
        )
    except (OSError, TypeError, SyntaxError):
        return ""
    ops: dict[str, str] = {"Add": "+", "Mult": "⊙", "Sub": "−"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.BinOp)
            and type(node.value.op).__name__ in ops
            and isinstance(node.value.left, ast.Name)
            and isinstance(node.value.right, ast.Name)
        ):
            left, right = node.value.left.id, node.value.right.id
            return f"y = {left} {ops[type(node.value.op).__name__]} {right}"
    return ""


def stage_formulas(
    ops: list[torch.nn.Module],
    before: tuple[int, ...] | None,
    after: tuple[int, ...],
    returned: str = "",
) -> list[str]:
    """A stage as formulas: one layer as its definition; several layers as one line per
    layer with weights, the layers without weights wrapped around it; no layers by what
    the stage does to the shape."""
    ops = [m for m in ops if not skipped(m)]
    if not ops and returned:
        return [returned]
    if not ops:
        if before is None:
            return [f"y ∈ {space(after[1:])}"]
        a, b = before[1:], after[1:]
        if a == b:
            return ["y = x"]
        n_a, n_b = torch.Size(a).numel(), torch.Size(b).numel()
        what = (
            "y = vec(x)"
            if n_a == n_b and len(b) == 1
            else ("y = reshape(x)" if n_a == n_b else "y = x[:, S]  (a selection)")
        )
        return [what, f"{space(a)} → {space(b)}"]
    if len(ops) == 1:
        return definition(ops[0])
    layers: list[list[torch.nn.Module]] = []
    for m in ops:
        if has_weights(m) or not layers:
            layers.append([m])
        else:
            layers[-1].append(m)
    lines, x = [], "x"
    for k, layer in enumerate(layers, 1):
        first, rest = layer[0], layer[1:]
        if has_weights(first):
            w = f"W{sub(k)}"
            if isinstance(first, torch.nn.Conv1d | torch.nn.Conv2d):
                expr = f"{w} {conv_star(first)} {x} + b{sub(k)}"
            elif isinstance(first, torch.nn.Embedding):
                expr = f"E{sub(k)}[{x}]"
            else:
                expr = f"{w}{x} + b{sub(k)}"
            weight = first.weight
            dims = tuple(weight.shape) if isinstance(weight, torch.Tensor) else ()
            shape_note = f",  {w} ∈ {space(dims)}"
        else:
            expr, shape_note = f"{wrap_name(first)}({x})", ""
        for m in rest:
            expr = f"{wrap_name(m)}({expr})"
        out = "y" if k == len(layers) else f"h{sub(k)}"
        lines.append(f"{out} = {expr}{shape_note}")
        x = out
    return lines


def layer_words(layers: list[torch.nn.Module]) -> str:
    """Layers in a row, in words: `Linear 768→32 · GELU · Linear 32→321`."""
    out = []
    for m in layers:
        if skipped(m):
            continue
        if isinstance(m, torch.nn.Linear):
            out.append(f"Linear {m.in_features}→{m.out_features}")
        elif isinstance(m, torch.nn.Conv1d | torch.nn.Conv2d):
            k, st = m.kernel_size[0], m.stride[0]
            out.append(f"Conv {m.in_channels}→{m.out_channels} {k}×{k}/{st}")
        elif isinstance(m, torch.nn.Dropout):
            out.append(f"Dropout {m.p:.2g}")
        else:
            out.append(wrap_name(m))
    return " · ".join(out)


def moe_formulas(moe: torch.nn.Module) -> list[str]:
    """A mixture of experts (a module with a `router` and `experts`): the router's
    softmax, the choice of the top k, and the formula of one expert."""
    router = moe.router
    experts = list(moe.experts)  # ty: ignore[invalid-argument-type]
    k = int(getattr(moe, "k", 1))
    n = len(experts)
    weight = getattr(router, "weight", None)
    dims = tuple(weight.shape) if isinstance(weight, torch.Tensor) else ()
    choice = "i = argmax r" if k == 1 else f"i ∈ top-{k} of r"
    lines = [
        f"r = softmax(W_r x),  W_r ∈ {space(dims)}",
        f"y = r_i · E_i(x),  {choice}  ({k} of {n} experts runs)",
    ]
    leaves = [m for m in experts[0].modules() if not list(m.children())]
    for line in stage_formulas(leaves, None, ()):
        lines.append("E_i:  " + line.replace("y = ", "E_i(x) = ", 1))
    return lines


def stage_ops(
    designs: ModuleType, model: torch.nn.Module, example: object
) -> list[tuple[tuple[int, ...] | None, list[torch.nn.Module]]]:
    """Per stage, in the order `DESIGN.trace` names them: the shape it took and the torch
    layers that ran inside it (a stage that holds others gets theirs too)."""
    log: list[torch.nn.Module] = []
    handles = [
        m.register_forward_hook(lambda mod, inp, out: log.append(mod))
        for m in model.modules()
        if not list(m.children())
    ]
    seen: list[tuple[tuple[int, ...] | None, list[torch.nn.Module]]] = []

    def watch(stage: Callable[..., object]) -> Callable[..., object]:
        def watched(*args: object, **kwargs: object) -> object:
            at = len(log)
            first = next((a for a in args if isinstance(a, torch.Tensor)), None)
            out = stage(*args, **kwargs)
            seen.append((tuple(first.shape) if first is not None else None, log[at:]))
            return out

        return watched

    names = designs.DESIGN.stages()
    for name in names:
        object.__setattr__(model, name, watch(getattr(model, name)))
    training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(example)
    finally:
        model.train(training)
        for name in names:
            object.__delattr__(model, name)
        for h in handles:
            h.remove()
    return seen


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


def draw(
    s: Study,
    study: ModuleType,
    designs: ModuleType,
    harness: ModuleType,
    math: bool = False,
) -> str:
    """The design of study `s`: in words, or with `math` as formulas."""
    stage_axis = options_of(designs)
    options = set(stage_axis.values())
    config = config_of(s, options)
    model, data = build(study, harness, config)
    trace = designs.DESIGN.trace(model, data.example)  # ty: ignore[missing-attribute]
    names = [t.stage for t in trace]
    ops = stage_ops(designs, model, data.example)  # ty: ignore[missing-attribute]
    if len(ops) != len(names) - 1:
        raise RuntimeError(
            f"{s.name}: the layers per stage do not line up with the trace"
        )

    moes = [
        m for m in model.modules() if hasattr(m, "router") and hasattr(m, "experts")
    ]

    def moe_at(i: int) -> torch.nn.Module | None:
        """The mixture of experts the stage at place `i` runs, if it runs one."""
        _, layers = ops[i - 1]
        for moe in moes:
            if any(layer is moe.router for layer in layers):
                return moe
        return None

    def lines_of(i: int) -> list[str]:
        """The formulas of the stage at place `i` of the trace."""
        before, layers = ops[i - 1]
        for moe in moes:
            if any(layer is moe.router for layer in layers):
                return moe_formulas(moe)
        return stage_formulas(
            layers, before, tuple(trace[i].shape), returned_formula(designs, names[i])
        )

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

    marker = "m-" + re.sub(r"[^a-z0-9-]", "", s.name) + ("-math" if math else "")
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
        if math:
            c.formulas(lines_of(i), k, x, w)
            return
        title = stage + (
            f"  (@option {stage_axis[stage]}: searched)" if k == "searched" else ""
        )
        c.box(title, doc_line(designs, stage), k, x, w)

    def expert_layers(leaves: list[torch.nn.Module], residual: bool = False) -> None:
        """One expert, layer by layer: its first hidden layer, the hidden layers after it
        in a frame that says how often they repeat (orange when `depth` is searched, with
        its range), and its own classifier if it has one."""
        linears = [m for m in leaves if isinstance(m, torch.nn.Linear)]
        if not linears:
            c.box("one expert E_i", layer_words(leaves), "plain", 80, 360)
            return
        first = linears[0]
        w = first.out_features
        # what wraps a hidden layer's Linear, in order: LN, GELU, ...
        wraps = []
        for m in leaves[leaves.index(first) + 1 :]:
            if isinstance(m, torch.nn.Linear):
                break
            wraps.append(wrap_name(m))

        def wrapped(inner: str) -> str:
            for name in wraps:
                inner = f"{name}({inner})"
            return inner

        last = linears[-1]
        own = len(linears) > 1 and last.out_features != w
        hidden = len(linears) - (1 if own else 0)  # = depth
        depth_axis = s.axes.get("depth")
        searched_depth = depth_axis is not None and depth_axis.searched
        gelu = "".join(f" · {name}" for name in wraps)
        plus_first = ",  + projected skip" if residual else ""
        plus_next = ",  + skip" if residual else ""
        # the first hidden layer
        if math:
            c.formulas(
                [
                    f"h₁ = {wrapped('W₁x + b₁')}" + (" + P x" if residual else ""),
                    f"W₁{', P' if residual else ''} ∈ {space((w, first.in_features))}",
                ],
                "plain",
                80,
                360,
            )
        else:
            c.box(
                "hidden layer 1",
                f"Linear {first.in_features}→{w}{gelu}{plus_first}",
                "plain",
                80,
                360,
            )
        # the hidden layers after it, drawn once in a frame
        if searched_depth or hidden > 1:
            c.arrow(18, "", x=260)
            ftop = c.y
            c.y += 24
            if math:
                c.formulas(
                    [
                        f"h_k = {wrapped('W_k h_(k−1) + b_k')}"
                        + (" + h_(k−1)" if residual else ""),
                        f"W_k ∈ {space((w, w))}",
                    ],
                    "searched" if searched_depth else "plain",
                    96,
                    328,
                )
            else:
                c.box(
                    "hidden layers 2 … depth",
                    f"Linear {w}→{w}{gelu}{plus_next}",
                    "searched" if searched_depth else "plain",
                    96,
                    328,
                )
            fbottom = c.y + 8
            ink = ORANGE if searched_depth else LINE
            c.parts.append(
                f"<rect x='86' y='{ftop}' width='348' height='{fbottom - ftop}' rx='10' "
                f"fill='none' stroke='{ink}' stroke-width='1.3' stroke-dasharray='5 4'/>"
            )
            label = (
                f"× (depth − 1),  depth: {depth_axis.text()}"
                if searched_depth and depth_axis is not None
                else f"× {hidden - 1}"
            )
            c.text(
                96,
                ftop + 16,
                label,
                11,
                700,
                ORANGE_INK if searched_depth else MUTED,
                "start",
            )
            c.y = fbottom
        # its own classifier
        if own:
            c.arrow(18, "", x=260)
            if math:
                c.formulas(
                    [
                        "E_i(x) = W_out h + b_out,  W_out ∈ "
                        + space((last.out_features, w))
                    ],
                    "plain",
                    80,
                    360,
                )
            else:
                c.box(
                    "own classifier",
                    f"Linear {w}→{last.out_features}",
                    "plain",
                    80,
                    360,
                )

    def moe_block(i: int, moe: torch.nn.Module) -> None:
        """A mixture of experts in a frame: a wide router, the experts as a row of small
        boxes (one lit: the router runs one expert per image), and a zoom on one
        expert, its layers or its formulas."""
        experts = list(moe.experts)  # ty: ignore[invalid-argument-type]
        n, k = len(experts), int(getattr(moe, "k", 1))
        router = moe.router
        r_in = int(getattr(router, "in_features", 0))
        stage = names[i]
        kind = kind_of(stage)
        top = c.y + 8
        c.y = top + 30
        if math:
            weight = getattr(router, "weight", None)
            dims = tuple(weight.shape) if isinstance(weight, torch.Tensor) else ()
            choice = "i = argmax r" if k == 1 else f"i ∈ top-{k} of r"
            c.formulas(
                [f"r = softmax(W_r x),  W_r ∈ {space(dims)}", choice], kind, 60, 400
            )
        else:
            c.box(
                "router",
                f"Linear {r_in}→{n}, softmax: picks {k} of {n} experts per image",
                kind,
                60,
                400,
            )
        # the fan from the router to every expert
        shown = min(n, 12)
        gap = 4
        w_e = (400 - gap * (shown - 1)) // shown
        xs = [60 + j * (w_e + gap) for j in range(shown)]
        mids = [x + w_e // 2 for x in xs]
        bar, row = c.y + 14, c.y + 32
        c.line([(260, c.y), (260, bar)])
        c.line([(mids[0], bar), (mids[-1], bar)])
        lit = min(2, shown - 1)  # the expert drawn as chosen: any one would do
        for j, (x, mid) in enumerate(zip(xs, mids, strict=True)):
            c.line([(mid, bar), (mid, row - 2)], head=True)
            on = j == lit
            c.parts.append(
                f"<rect x='{x}' y='{row}' width='{w_e}' height='34' rx='6' "
                f"fill='{PALE if on else '#ffffff'}' stroke='{BLUE if on else LINE}' "
                f"stroke-width='{2 if on else 1.2}'/>"
            )
            label = "…" if (n > shown and j == shown - 1) else f"E{sub(j + 1)}"
            c.text(mid, row + 22, label, 12, 700 if on else None, INK if on else MUTED)
        c.y = row + 34
        # the zoom on the chosen expert
        zoom = c.y + 34
        c.parts.append(
            f"<line x1='{mids[lit]}' y1='{c.y}' x2='{mids[lit]}' y2='{zoom}' "
            f"stroke='{BLUE}' stroke-width='1.2' stroke-dasharray='3 3'/>"
        )
        c.text(
            mids[lit] + 8,
            c.y + 21,
            f"{k} of {n} runs per image; each expert:",
            11,
            None,
            MUTED,
            "start",
        )
        c.y = zoom
        expert = experts[0]
        residual = any(getattr(m, "residual", False) for m in expert.modules())
        projections = {
            id(leaf)
            for m in expert.modules()
            if getattr(m, "residual", False)
            for leaf in m.skips.modules()
        }
        leaves = [
            m
            for m in expert.modules()
            if not list(m.children()) and not skipped(m) and id(m) not in projections
        ]
        expert_layers(leaves, residual)
        c.y += 8
        if math:
            c.text(
                260,
                c.y + 14,
                "y = r_i · E_i(x)",
                14,
                None,
                INK,
                extra=f" font-family='{MATH}'",
            )
        else:
            c.text(260, c.y + 14, "output: E_i(x) weighted by r_i", 12, None, MUTED)
        c.y += 22
        bottom = c.y + 6
        c.parts.append(
            f"<rect x='36' y='{top}' width='448' height='{bottom - top}' rx='12' "
            f"fill='none' stroke='{ORANGE if kind == 'searched' else LINE}' "
            f"stroke-width='1.5' stroke-dasharray='6 5'/>"
        )
        c.text(
            52,
            top + 20,
            stage
            + (
                f"  (@option {stage_axis[stage]}: searched)"
                if kind == "searched"
                else ""
            )
            + f": mixture of {n} experts",
            13,
            700,
            ORANGE_INK if kind == "searched" else BLUE,
            "start",
        )
        c.y = bottom + 2

    def branched(top: int) -> int:
        """One repeat with a side branch: the main path in the left column, the side
        branch in a lane on the right, forked from the repeat's input and added back
        in a plus. Returns the bottom of the frame."""
        if math:  # formulas need a wider lane
            mid, lane, lane_x, lane_w, main_x, main_w = 182, 404, 330, 148, 48, 268
        else:
            mid, lane, lane_x, lane_w, main_x, main_w = 196, 415, 360, 110, 48, 296
        fork, first = top + 26, c.y
        main = [j for j in range(length) if j not in side]
        c.line([(260, top), (260, fork)])
        c.line([(mid, fork), (lane, fork)])
        c.line([(mid, fork), (mid, first - 2)], head=True)
        c.line([(lane, fork), (lane, first - 2)], head=True)
        # the side lane first, so the plus comes below its last box
        for n, j in enumerate(sorted(side)):
            stage = names[start + j]
            if math:
                c.formulas(lines_of(start + j), kind_of(stage), lane_x, lane_w)
            else:
                c.box(stage, "", kind_of(stage), lane_x, lane_w)
            if n < len(side) - 1:
                c.line([(lane, c.y), (lane, c.y + 22)], head=True)
                c.y += 24
        lane_bottom = c.y
        c.y = first
        for n, j in enumerate(main):
            stage_box(start + j, main_x, main_w)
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

    if math:
        c.formulas([f"x ∈ {space(tuple(trace[0].shape)[1:])}"], "end")
    else:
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
        moe = moe_at(i)
        if moe is not None:
            moe_block(i, moe)
        else:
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
        + "".join(
            f"<text x='40' y='{64 + 16 * k}' font-size='13' fill='{MUTED}'>"
            f"{html.escape(line)}</text>"
            for k, line in enumerate(
                textwrap.wrap(("as formulas: " if math else "") + s.idea, 100)[:2]
            )
        )
    )
    lines = [legend[:150]]
    if math:
        lines = [
            (
                "∗ₛ: convolution with stride s.  Φ: the normal CDF.  ⊙: elementwise.  "
                "x̂: x normalised; μ, σ: its mean and spread,"
            ),
            "per channel over the batch (BN) or per vector (LN).  Weights W ∈ ℝ^(out × in × "
            "k × k); inside a frame, those of its first round.  "
            + legend.split(". ", 1)[0]
            + ".",
        ]
        height += 16
    foot = "".join(
        f"<text x='40' y='{height + 14 - 16 * (len(lines) - 1 - k)}' font-size='11' "
        f"fill='{MUTED}'>{html.escape(line)}</text>"
        for k, line in enumerate(lines)
    )
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {height + 30}' "
        f"font-family='system-ui, -apple-system, Segoe UI, Roboto, sans-serif' role='img' "
        f"aria-label='the design of {html.escape(s.name)}'>{defs}{head}{''.join(c.parts)}{foot}</svg>"
    )


# ---- the drawing in words, with the diagram kit -----------------------------------------

KIT = ROOT / "pages" / "assets"
BARS = (
    torch.nn.GELU,
    torch.nn.ReLU,
    torch.nn.SiLU,
    torch.nn.Sigmoid,
    torch.nn.Tanh,
    torch.nn.Dropout,
    torch.nn.BatchNorm1d,
    torch.nn.BatchNorm2d,
    torch.nn.LayerNorm,
)
RNNS = (torch.nn.GRU, torch.nn.LSTM, torch.nn.RNN)


def kit_assets() -> str:
    """The diagram kit of `pages/huiswerk/diagram-kit.html`, inlined: its stylesheet and
    its script, so a page that holds `<nn-flow>` draws it."""
    css = (KIT / "nn-kit.css").read_text(encoding="utf-8")
    js = (KIT / "nn-kit.js").read_text(encoding="utf-8")
    return f"<style>{css}</style><script>{js}</script>"


def dims(t: tuple[int, ...] | torch.Size) -> str:
    """A shape in the kit's notation, batch first: `B × 64 × 64`."""
    return " × ".join(["B", *(str(n) for n in tuple(t)[1:])])


def attr(text: object) -> str:
    return html.escape(str(text), quote=True)


def is_bar(m: torch.nn.Module) -> bool:
    """A layer the kit draws as a bar: it leaves the shape alone."""
    return isinstance(m, BARS) or type(m).__name__ in ("RMSNorm", "GaussianNoise")


def kind_of_layers(layers: list[torch.nn.Module]) -> str:
    """The kit's kind of a block: `state` over the positions, `mix` with learned
    weights, `plain` without."""
    if any(isinstance(m, RNNS) for m in layers):
        return "state"
    if any(p.numel() for m in layers for p in m.parameters()):
        return "mix"
    return "plain"


def join_op(designs: ModuleType, stage: str) -> str:
    """How a stage joins a side stream onto the main path: ‖ concatenates, + adds,
    × gates."""
    try:
        source = inspect.getsource(getattr(designs.DESIGN.module, stage))
    except (OSError, TypeError):
        return "‖"
    if "cat(" in source:
        return "‖"
    if re.search(r"\w \* \w", source):
        return "×"
    if re.search(r"\w \+ \w", source):
        return "+"
    return "‖"


SPACE_CSS = (
    "<style>.kit-space{margin:.4em 0 .8em;font-size:13px}"
    ".kit-space h5{margin:0 0 .3em;font-size:13px}"
    ".kit-space .ax{display:grid;grid-template-columns:minmax(7em,max-content) minmax(0,1fr);"
    "gap:6px 10px;align-items:center;padding:4px 6px;border-radius:8px;margin-bottom:4px}"
    ".kit-space .ax.opt{border:1.5px dashed #d9822b}"
    ".kit-space .nm{font-weight:600}.kit-space .nm small{display:block;font-weight:400;opacity:.75}"
    ".kit-space .vals{display:flex;flex-wrap:wrap;gap:6px}"
    ".kit-space .v{position:relative;overflow:hidden;min-width:4.2em;padding:3px 8px 5px;"
    "border:1px solid rgba(127,127,127,.45);border-radius:6px;font-variant-numeric:tabular-nums;line-height:1.25}"
    ".kit-space .v b{display:block}.kit-space .v span{font-size:11px;opacity:.75}"
    ".kit-space .v i{position:absolute;left:0;bottom:0;height:3px;background:#d9822b}"
    ".kit-space .v.best{border:2px solid #d9822b}"
    ".kit-space .v.none{opacity:.45}"
    ".kit-space .sum{opacity:.8;margin:.2em 0 0}</style>"
)


def space_panel(s: Study, stage_axis: dict[str, str]) -> str:
    """The search space of study `s`: per searched axis its values, each with the runs
    it got and their mean objective (the bar shows it against the axis's other values),
    the best trial's value framed; an axis that switches a stage on or off stands in a
    dashed frame like its stage."""
    searched = {n: a for n, a in s.axes.items() if a.searched}
    if not searched:
        return ""
    stage_of = {axis: stage for stage, axis in stage_axis.items()}
    # an axis named after an option (dense_depth after dense) only acts while it is on
    parent = {
        n: o for n in searched for o in stage_of if n != o and n.startswith(o + "_")
    }
    rows = []
    for name, axis in searched.items():
        values: dict[str, list[float]] = {}
        for t in s.trials:
            on = (
                name not in parent
                or str(t.params.get(parent[name], s.axes[parent[name]].fixed)).lower()
                == TRUE
            )
            if on and name in t.params and t.value is not None:
                values.setdefault(str(t.params[name]).lower(), []).append(
                    float(t.value)
                )
        if axis.choices:
            shown = [c.strip() for c in axis.choices]
        else:
            shown = sorted(values, key=lambda v: float(typed(v)))  # ty: ignore[invalid-argument-type]
        means = {v: sum(x) / len(x) for v, x in values.items()}
        lo, hi = (min(means.values()), max(means.values())) if means else (0.0, 0.0)
        best = str(s.best.get(name, "")).lower()
        pills = []
        for v in shown:
            key = v.lower()
            runs = values.get(key, [])
            if s.trials and not runs:
                pills.append(
                    f"<div class='v none'><b>{html.escape(v)}</b><span>not run</span></div>"
                )
                continue
            m = means.get(key)
            width = 100 if hi == lo or m is None else 15 + 85 * (m - lo) / (hi - lo)
            info = f"{len(runs)} runs · {m:.3f}" if m is not None else "not run yet"
            bar = f"<i style='width:{width:.0f}%'></i>" if m is not None else ""
            cls = "v best" if s.trials and key == best else "v"
            pills.append(
                f"<div class='{cls}'><b>{html.escape(v)}</b><span>{info}</span>{bar}</div>"
            )
        where = (
            f"<small>@option of stage {html.escape(stage_of[name])}</small>"
            if name in stage_of
            else f"<small>counted while {html.escape(parent[name])} is on</small>"
            if name in parent
            else (
                f"<small>{html.escape(axis.text())}</small>" if not axis.choices else ""
            )
        )
        cls = "ax opt" if name in stage_of else "ax"
        rows.append(
            f"<div class='{cls}'><div class='nm'>{html.escape(name)}{where}</div>"
            f"<div class='vals'>{''.join(pills)}</div></div>"
        )
    size = 1
    for a in searched.values():
        size *= len(a.choices) if a.choices else 0
    combos = {tuple(str(t.params.get(n)) for n in searched) for t in s.trials}
    if s.trials:
        tried = (
            f"{len(combos)} of {size} combinations ran"
            if size
            else f"{len(combos)} combinations ran"
        )
        summary = f"{tried}, in {len(s.trials)} runs. Per value: its runs and their mean objective; the bar compares the values of one axis; the framed value is the best trial's."
    else:
        summary = f"{size} combinations; not run yet." if size else "Not run yet."
    return (
        f"{SPACE_CSS}<div class='kit-space'><h5>The search space</h5>{''.join(rows)}"
        f"<p class='sum'>{html.escape(summary)}</p></div>"
    )


def kit(s: Study, study: ModuleType, designs: ModuleType, harness: ModuleType) -> str:
    """The design of study `s` as a diagram of the diagram kit (`<nn-flow>`), from the
    same trace as the drawing as formulas: a stage is a block (or a bar when it leaves
    the shape alone), a searched `@option` stands in an `nn-opt` frame, a repeat in an
    `nn-loop` (its skip an `nn-skip`, or an `nn-join +` when the skip has weights), a
    mixture of experts in `nn-experts`, and a second stream in an `nn-join` with its
    `nn-side`."""
    stage_axis = options_of(designs)
    options = set(stage_axis.values())
    config = config_of(s, options)
    model, data = build(study, harness, config)
    trace = designs.DESIGN.trace(model, data.example)  # ty: ignore[missing-attribute]
    names = [t.stage for t in trace]
    ops = stage_ops(designs, model, data.example)  # ty: ignore[missing-attribute]
    if len(ops) != len(names) - 1:
        raise RuntimeError(
            f"{s.name}: the layers per stage do not line up with the trace"
        )
    moes = [
        m for m in model.modules() if hasattr(m, "router") and hasattr(m, "experts")
    ]
    start, length, times = repeat(names[1:])
    start += 1
    after = start + length * times
    holder = (
        names[after]
        if length
        and after < len(names)
        and calls(designs, names[after], names[start : start + length])
        else None
    )
    side = side_branch(designs, holder, names[start : start + length])

    def searched_axis(stage: str) -> str | None:
        axis = stage_axis.get(stage)
        return axis if axis and s.axes.get(axis, Axis(fixed="")).searched else None

    def opt(stage: str, part: str) -> str:
        axis = searched_axis(stage)
        return f'<nn-opt name="{attr(axis)}">{part}</nn-opt>' if axis and part else part

    def dropout_axis(p: float) -> str | None:
        for n, a in s.axes.items():
            if "dropout" in n and a.searched and config.get(n) == p:
                return n
        return None

    def bar(m: torch.nn.Module) -> str:
        if isinstance(m, torch.nn.Dropout):
            if axis := dropout_axis(m.p):
                return (
                    f'<nn-opt name="{attr(axis + ": " + s.axes[axis].text())}">'
                    "<nn-bar>dropout</nn-bar></nn-opt>"
                )
            return f"<nn-bar>dropout {m.p:g}</nn-bar>"
        return f"<nn-bar>{attr(wrap_name(m))}</nn-bar>"

    def leaf(m: torch.nn.Module) -> str:
        if is_bar(m):
            return bar(m)
        if isinstance(m, torch.nn.Linear):
            return (
                f'<nn-block kind="mix" out="B × {m.out_features}" '
                f'sub="{m.in_features} → {m.out_features}">linear</nn-block>'
            )
        return f'<nn-block kind="{kind_of_layers([m])}">{attr(wrap_name(m))}</nn-block>'

    def experts(moe: torch.nn.Module, out: tuple[int, ...]) -> str:
        every = list(moe.experts)  # ty: ignore[invalid-argument-type]
        n, k = len(every), int(getattr(moe, "k", 1))
        projections = {
            id(p)
            for m in every[0].modules()
            if getattr(m, "residual", False)
            for p in m.skips.modules()
        }
        leaves = [
            m
            for m in every[0].modules()
            if not list(m.children()) and not skipped(m) and id(m) not in projections
        ]
        inner = "".join(leaf(m) for m in leaves)
        return (
            f'<nn-experts n="{n}" top="{k}" out="{dims(out)}">{inner}'
            f'<nn-side out="B × {n}" sub="softmax, top {k}">router</nn-side></nn-experts>'
        )

    def owned(stage: str) -> list[torch.nn.Module]:
        """The modules a stage's code uses (`self.attention`), for a stage whose layers
        run their weights without a forward of their own."""
        try:
            source = inspect.getsource(getattr(designs.DESIGN.module, stage))
        except (OSError, TypeError):
            return []
        found = []
        for name in dict.fromkeys(re.findall(r"self\.(\w+)", source)):
            m = getattr(model, name, None)
            if isinstance(m, torch.nn.Module):
                found.append(m)
        return found

    def part(i: int) -> str:
        stage = names[i]
        before, layers = ops[i - 1]
        out = tuple(trace[i].shape)
        for moe in moes:
            if any(layer is moe.router for layer in layers):
                return opt(stage, experts(moe, out))
        live = [m for m in layers if not skipped(m)]
        same = before is not None and tuple(before) == out
        if same and layers and all(is_bar(m) for m in layers):
            return opt(stage, "".join(bar(m) for m in live))  # a dropout of 0: left out
        sub = layer_words(layers) or doc_line(designs, stage)
        kind = kind_of_layers(live)
        if not live and (mods := owned(stage)):
            kind = kind_of_layers(mods)
            sub = sub or ", ".join(type(m).__name__ for m in mods)
        return opt(
            stage,
            f'<nn-block kind="{kind}" out="{dims(out)}" '
            f'sub="{attr(sub)}">{attr(stage)}</nn-block>',
        )

    def loop() -> tuple[str, tuple[int, ...]]:
        body = ""
        main = [j for j in range(length) if j not in side]
        if side:
            inside = "".join(part(start + j) for j in main)
            at = [start + j for j in sorted(side)]
            if not any(not skipped(m) for i in at for m in ops[i - 1][1]):
                body = f"<nn-skip>{inside}</nn-skip>"
            else:
                sub = " · ".join(layer_words(ops[i - 1][1]) for i in at)
                body = (
                    inside + f'<nn-join op="+" out="{dims(trace[at[-1]].shape)}">'
                    f'<nn-side out="{dims(trace[at[-1]].shape)}" sub="{attr(sub)}">'
                    f"{attr(' → '.join(names[i] for i in at))}</nn-side></nn-join>"
                )
        else:
            body = "".join(part(start + j) for j in range(length))
        rounds = [
            tuple(trace[start + length * (r + 1) - 1].shape) for r in range(times)
        ]
        changing = [
            d for d in range(1, len(rounds[0])) if len({r[d] for r in rounds}) > 1
        ]
        note = (
            ("L = " if changing == [1] else f"dim {changing[0]} = ")
            + ", ".join(str(r[changing[0]]) for r in rounds)
            if len(changing) == 1
            else "the same shape every round"
        )
        out = tuple(trace[after].shape) if holder else rounds[-1]
        if holder:
            note = f"{holder}: {note}"
        for n, a in s.axes.items():
            if a.searched and ("depth" in n or "blocks" in n):
                note += f"; {n}: {a.text()}"
        frame = (
            f'<nn-loop times="{times}" note="{attr(note)}" out="{dims(out)}">'
            f"{body}</nn-loop>"
        )
        return (opt(holder, frame) if holder else frame), out

    parts = [f'<nn-in shape="{dims(trace[0].shape)}">input</nn-in>']
    main_shape = tuple(trace[0].shape)
    pending: list[int] = []  # stages of a second stream, waiting for their join
    i = 1
    while i < len(names):
        if length and i == start:
            frame, main_shape = loop()
            parts.append(frame)
            i = after + (1 if holder else 0)
            continue
        before, _ = ops[i - 1]
        if i > 1 and before is not None and tuple(before) != main_shape:
            pending.append(i)  # it does not take the main path: a second stream
            i += 1
            continue
        if pending:
            sub = " · ".join(layer_words(ops[j - 1][1]) for j in pending)
            axis = searched_axis(names[i]) or next(
                (a for j in pending if (a := searched_axis(names[j]))), None
            )
            join = (
                f'<nn-join op="{join_op(designs, names[i])}" out="{dims(trace[i].shape)}">'
                f'<nn-side out="{dims(trace[pending[-1]].shape)}" sub="{attr(sub)}">'
                f"{attr(' → '.join(names[j] for j in pending))}</nn-side></nn-join>"
            )
            parts.append(
                f'<nn-opt name="{attr(axis)}">{join}</nn-opt>' if axis else join
            )
            pending = []
        else:
            parts.append(part(i))
        main_shape = tuple(trace[i].shape)
        i += 1
    classes = getattr(data, "classes", None)
    parts.append(
        f"<nn-in>{len(classes)} classes</nn-in>" if classes else "<nn-in>out</nn-in>"
    )

    searched = [f"{n}: {a.text()}" for n, a in s.axes.items() if a.searched]
    fixed = [
        f"{n} {a.fixed}" for n, a in s.axes.items() if not a.searched and n != "dataset"
    ]
    drawn_at = [
        f"{n}={config[n]:.3g}" if isinstance(config[n], float) else f"{n}={config[n]}"
        for n, a in s.axes.items()
        if a.searched and n not in options
    ]
    note = (
        f" Drawn at {', '.join(drawn_at)}{'' if s.best else ' (not run yet)'}."
        if drawn_at
        else ""
    )
    return (
        f"<div class='kit-drawing'><h4>{html.escape(s.name)}</h4>"
        f"<p class='kit-idea'>{html.escape(s.idea)}</p>"
        f"<nn-flow>{''.join(parts)}</nn-flow>"
        f"{space_panel(s, stage_axis)}"
        f"<p class='kit-note'><b>Searched</b> {html.escape('; '.join(searched) or 'nothing')}. "
        f"<b>Fixed</b> {html.escape(', '.join(fixed))}. "
        f"{n_params(s, study, harness, options)}.{html.escape(note)} "
        "Dashed frame: what the search may leave out.</p></div>"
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


def page(found: list[Study], drawings: list[tuple[str, str]], rank: str) -> str:
    """The table of the best runs, then per study its diagram (the kit) and, folded
    under it, the drawing as formulas."""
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
    grid = "".join(
        f"<figure style='margin:0 0 20px'>{words}<details><summary>as formulas</summary>"
        f"{math}</details></figure>"
        for words, math in drawings
    )
    return (
        "<div class='paul-studies'>"
        "<style>.paul-studies table td,.paul-studies table th{padding:4px 8px}"
        ".paul-studies table td{vertical-align:top}"
        ".paul-studies tbody tr.first{border-top:2px solid rgba(127,127,127,.6)}"
        ".paul-studies details svg{width:100%;height:auto;display:block;border-radius:14px}"
        ".paul-studies .kit-drawing h4{margin:0}"
        ".paul-studies .kit-idea,.paul-studies .kit-note{margin:.2em 0 .6em;font-size:13px;opacity:.8}"
        ".paul-studies summary{cursor:pointer;font-size:13px}</style>"
        f"{kit_assets()}"
        f"{table}<h3 style='margin:1.2em 0 .4em'>The design of every study</h3>"
        f"{grid}</div>"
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
        state = f"({len(s.trials)} trials)" if s.trials else "(not run yet)"
        words = kit(s, study, designs, harness)
        (folder / f"model-{s.name}.html").write_text(words, encoding="utf-8")
        (folder / f"model-{s.name}.svg").unlink(missing_ok=True)  # the old drawing
        math = draw(s, study, designs, harness, math=True)
        (folder / f"model-{s.name}-math.svg").write_text(math, encoding="utf-8")
        drawings.append((words, math))
        print(f"model-{s.name}.html, model-{s.name}-math.svg", state)
    (folder / "page-picture.html").write_text(
        page(found, drawings, args.rank), encoding="utf-8"
    )
    name_picture(folder)
    print(folder.relative_to(ROOT) / "page-picture.html")


if __name__ == "__main__":
    main()
