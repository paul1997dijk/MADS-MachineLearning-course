"""Your study of lesson 4, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of `06_exercise.ipynb` has
run on this machine (it measures what one trial costs here):

    make study LESSON=4

The runs go to the Optuna studies `lesson4-study-<STUDY>` (the search) and
`lesson4-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=4`
hands them in. Every run carries `designs.py` as its design script, its whole confusion
matrix (so the F1 of every issue area), `n_params`, and what one opinion costs the head:
`flops_per_image` (here per opinion), counted on an opinion of `chunks_read` chunks.
The study itself is `hpo.exercise.Exercise`, the same in every lesson; `harness.py` is
what lesson 4 gives it.
"""

import itertools
import random
import sys
from pathlib import Path
from typing import cast

import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import EPOCHS, HARNESS, Opinions  # ty: ignore[import-not-found]
from loguru import logger
from torch import nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Float, Int, Space  # noqa: F401  (Float: a range)

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-attention-on-few-opinions".
STUDY = "paul-10-neighbours-handicap-search"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=4` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    "the votes of the nearest neighbours as a second stream, and prioritize areas 4, 9, "
    "10 and 6",
    builds_on="rubbery-chameleon-04",
)

# What do you expect? One line, written before you run. A guess is enough, and so is
# "I do not know yet, I want to see it". It is stored with the study and never checked:
# it is there so the result can surprise you.
EXPECTS = "I do not know yet what the neighbours and the handicap do, I want to see it"

# Which metric does the search maximise? "macro_f1", the mean F1 over the 13 issue
# areas, so a small area counts as much as a large one; or "accuracy". Every run logs
# both, and the F1 of every area.
OBJECTIVE = "macro_f1"

# Which axes does your search space search, and over which ranges? The space below is
# the starter space of Part 1 (E4). `share` is the share of the training opinions a run
# trains on, from 0.05 to 1: search it with a range, for example
# Float(0.1, 1.0, log=True). `max_chunks` is the most chunks a run reads of an opinion, its first ones,
# from 1 to CHUNKS_ALL (234, every chunk). Every option of designs.py (@option) needs an
# axis here: search it with Choice([False, True]), or fix it to one value. Fix every
# axis your question does not study, so the trials differ in what you want to read.
# Which axes do the trials you can afford cover well enough to read?
SPACE = Space(
    {
        "dataset": "scotus",
        "share": 1.0,  # study 5: more data is better
        "max_chunks": 234,
        "width": 512,  # study 7's winner: dice at width 512, no blocks
        "ends": False,  # study 6: every chunk reads best
        "ends_k": 1,  # not used without ends
        "projection": "random",  # study 7: the dice squeezer scored best
        "heads": 4,
        "window": 0,
        "conv": False,
        "conv_kernel": 3,
        "conv_stride": 1,
        "conv_depth": 1,
        "moe": False,  # study 4: the mixture of experts added nothing
        "n_experts": 4,
        "expert_width": 32,
        "attention": False,
        "aggregate": "weighted",
        "regex": False,
        "dense": False,
        "dropout": 0.0,  # of `dense`, which is off
        "chunk_dropout": 0.3,  # study 5's winner
        "lr": 1e-3,  # study 7: best at width 512
        "epochs": EPOCHS,  # until patience stops a run, as the baseline
        "neighbours": Choice(
            [False, True]
        ),  # the votes of the nearest training opinions
        "k": Choice([3, 5, 10]),  # neighbours that vote; best 3-5 in the quick test
        "handicap": Choice([0.0, 0.5, 1.0]),  # pushes areas 4, 6, 9, 10 while training
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 60


class Grid(optuna.samplers.BaseSampler):
    """Every combination of `grid` in turn, in a shuffled order, then all of them again,
    so each gets as many trials as the minutes allow. Optuna's own GridSampler stops
    the study after one round."""

    def __init__(self, grid: dict[str, list] | list[dict]) -> None:
        if isinstance(grid, dict):  # every combination of the lists
            self.names = list(grid)
            self.combos = list(itertools.product(*grid.values()))
        else:  # the settings as listed
            self.names = list(grid[0])
            self.combos = [tuple(g[n] for n in self.names) for g in grid]
        random.Random(0).shuffle(self.combos)
        self.other = optuna.samplers.RandomSampler()

    def infer_relative_search_space(self, study, trial):
        return {}

    def sample_relative(self, study, trial, search_space):
        return {}

    def sample_independent(self, study, trial, param_name, param_distribution):
        if param_name not in self.names:
            return self.other.sample_independent(
                study, trial, param_name, param_distribution
            )
        combo = self.combos[trial.number % len(self.combos)]
        return combo[self.names.index(param_name)]


# The grid of the search: the neighbours off (k unused) or on with 3, 5 or 10 voters, x
# the handicap on areas 4, 6, 9 and 10, 12 settings.
GRID = [
    {"neighbours": on, "k": k, "handicap": h}
    for on, ks in ((False, [5]), (True, [3, 5, 10]))
    for k in ks
    for h in [0.0, 0.5, 1.0]
]

logger.remove()
logger.add(sys.stderr, level="WARNING")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    model = DESIGN.build(
        config,
        dim=data.dims["dim"],
        n_patterns=data.dims["n_patterns"],
        n_classes=len(data.classes),
    )
    if model.config.neighbours:  # the index: the training opinions of this run
        docs = cast(Opinions, data.train.dataset).docs
        model.remember(designs.opinion_cards(docs.streams["embed"]), docs.labels)
    return model


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    # No pruner: every run stops by itself once its validation macro F1 settles
    # (harness.py).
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
