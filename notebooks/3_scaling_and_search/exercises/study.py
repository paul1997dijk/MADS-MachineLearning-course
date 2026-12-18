"""Your study of lesson 3, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of `05_exercise.ipynb` has
run on this machine (it measures what one trial costs here):

    make study LESSON=3

The runs go to the Optuna studies `lesson3-study-<STUDY>` (the search) and
`lesson3-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=3`
hands them in. Every run carries `designs.py` as its design script, its whole confusion
matrix, and what one image costs it: `flops_per_image` and `latency_us`, beside
`n_params`. The search maximises `OBJECTIVE`; accuracy against FLOPs, the Pareto front,
is drawn from the runs afterwards with `rows_of` and `plot_front` of `harness.py` (Part 2
of `05_exercise.ipynb`). The study itself is
`hpo.exercise.Exercise`, the same in every lesson; `harness.py` is what lesson 3 gives
it.
"""

import itertools
import random
import sys
from pathlib import Path

import datasets
import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import EPOCHS, HARNESS, PER_CLASS_ALL  # ty: ignore[import-not-found]
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from torch import nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-kernel-on-the-fold".
STUDY = "paul-changing-experts-width"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=3` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    'I\'m investigating whether I can get "good" results with less parameters',
    builds_on="embellished-turtle-80",
)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = (
    "I'm trying to create a high accuracy without breaking the bank. "
    "I hope to find results near 0.85"
)

# Which metric does the search maximise? "accuracy", or "macro_recall" when every class
# should count as much, however rare. Every run logs both, and every metric per class.
OBJECTIVE = "accuracy"

# Which axes does your search space search, and over which ranges? The space below is
# the starter space of Part 1 (E4): per_class, input, width, depth and dropout.
# `per_class` is a cap on the data: a run trains on at most that many images of every
# class, and a class with fewer stays whole. PER_CLASS_ALL (2397, the largest class) is
# every train row; fix the axis with "per_class": PER_CLASS_ALL, or to a smaller cap.
# Every run logs its cap and the train rows it left (`n_train`). Every option of
# designs.py (@option) needs an axis here: search it with Choice([False, True]), or
# fix it to one value. An option you search needs its control of equal compute among the
# trials (Part 2 of 05_exercise.ipynb): search `width` beside it over a range that holds
# the control's width, and fix `per_class` and every axis your question does not study,
# so that at equal FLOPs the control differs only in the option and the width that
# matches. With `moe` on, `width` is each expert's width. The kernel reads the grid:
# with it, put "form": "grid". Which axes do the trials you can afford cover well enough
# to read?
SPACE = Space(
    {
        "dataset": "mix7",
        "encoder": "dinov2-base",
        "per_class": PER_CLASS_ALL,
        "drop_domain": "none",
        "form": "flat",
        "input": "cls",
        "expert": Choice(["own-8", "own-12", "own-13", "own-15"]),
        "depth": 1,
        "norm": "none",
        "dropout": 0.0,
        "kernel": False,
        "conv_skip": False,
        "conv_norm": False,
        "skip": False,
        "gate": False,
        "moe": Choice([True, False]),
        "shared_classifier": False,  # set per trial by `expert`
        "layer_skip": False,
        "n_experts": Choice([2, 4, 10]),
        "lr": 1e-3,
        "epochs": EPOCHS,
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 60


class Grid(optuna.samplers.BaseSampler):
    """Every combination of `grid` in turn, in a shuffled order, then all of them again,
    so each gets as many trials as the minutes allow. Optuna's own GridSampler stops
    the study after one round. `grid` is either axes and their values (every
    combination of them) or a list of the exact combinations to run."""

    def __init__(self, grid: dict[str, list] | list[dict]) -> None:
        if isinstance(grid, dict):
            self.names = list(grid)
            self.combos = list(itertools.product(*grid.values()))
        else:
            self.names = list(grid[0])
            self.combos = [tuple(c[n] for n in self.names) for c in grid]
        random.Random(0).shuffle(self.combos)
        self.other = optuna.samplers.RandomSampler()

    def infer_relative_search_space(self, study, trial):  # noqa: ANN001, ANN201
        return {}

    def sample_relative(self, study, trial, search_space):  # noqa: ANN001, ANN201
        return {}

    def sample_independent(self, study, trial, param_name, param_distribution):  # noqa: ANN001, ANN201
        if param_name not in self.names:
            return self.other.sample_independent(
                study, trial, param_name, param_distribution
            )
        combo = self.combos[trial.number % len(self.combos)]
        return combo[self.names.index(param_name)]


# The grid of the search: four ways to spend about 32k FLOPs per image, from a big router
# to none. FLOPs = 1536 x experts + 2178 x width (dinov2-base, CLS); n_experts does not
# matter for the plain head (moe False).
GRID = [
    {"moe": True, "n_experts": 10, "expert": "own-8"},  # 32,784: study 10, the control
    {"moe": True, "n_experts": 4, "expert": "own-12"},  # 32,280
    {"moe": True, "n_experts": 2, "expert": "own-13"},  # 31,386
    {"moe": False, "n_experts": 10, "expert": "own-15"},  # 32,670: a plain head
]

logger.remove()
logger.add(sys.stderr, level="WARNING")
datasets.disable_progress_bars()
hub_quiet()
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    return DESIGN.build(
        config,
        dim=data.dims["dim"],
        height=data.dims["height"],
        breadth=data.dims["breadth"],
        n_classes=len(data.classes),
    )


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    # No pruner: a small head learns slowest in its first epochs, and it is the small
    # heads the Pareto front asks about. Every run stops by itself once its validation
    # accuracy settles (harness.py).
    exercise = Exercise(
        HARNESS,
        questions,
        SPACE,
        DESIGN,
        make_model,
        Path(designs.__file__).resolve(),
        sampler=Grid(GRID),
    )
    exercise.run()


if __name__ == "__main__":
    main()
