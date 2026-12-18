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
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
import torch
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import (  # ty: ignore[import-not-found]
    EPOCHS,
    Lesson4,
    Opinions,
    Patience,
    Settled,
)
from loguru import logger
from torch import nn
from torch.optim.lr_scheduler import ExponentialLR

from hpo.exercise import Data, Exercise, Questions
from hpo.measure import Fit, OnEpoch, ScoreMetric, Training
from hpo.record import Idea
from hpo.search import Choice, Config, Float, Int, Space  # noqa: F401  (Float: a range)

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-attention-on-few-opinions".
STUDY = "paul-15-building-depth"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=4` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    "adding depth to prior findings for a bend in the cutoff border",
    builds_on="whimsical-cat-48",
)

# What do you expect? One line, written before you run. A guess is enough, and so is
# "I do not know yet, I want to see it". It is stored with the study and never checked:
# it is there so the result can surprise you.
EXPECTS = "better than the neighbours, because it can draw the border with a bend"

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
        "width": Choice([64, 128]),  # the narrow models, where the neighbours helped
        "ends": False,  # study 6: every chunk reads best
        "ends_k": 1,  # not used without ends
        "middle": False,  # study 13: the middle pages cost about 5 points
        "middle_k": 6,  # the page test: the middle pages tell the area best
        # study 13: best (the width numbers that differ most between the areas) wins at
        # the narrow widths, hash (all 1024 numbers added into width buckets) at 512
        "projection": "best",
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
        "dense": Choice([False, True]),  # hidden layers: the borders can bend
        "dense_depth": Choice([1, 3, 5]),  # hidden layers of dense
        "dense_skip": True,  # x + layer(LayerNorm(x)): depth trains easily (lesson 3)
        "dropout": 0.0,  # in the hidden layers
        "chunk_dropout": 0.3,  # study 5's winner
        "lr": 1e-2,  # the start; study 7: fastest at the narrow widths
        "decay": 0.95,  # study 12: neutral for narrow models, a brake where they overshoot
        "epochs": EPOCHS,  # until patience stops a run, as the baseline
        "neighbours": False,  # study 14: the room they filled, dense should fill now
        "k": 5,  # study 10: k = 5 scored best
        "vote_space": "squeezed",  # compare on the width numbers: 2 x 4,000 x width
        "handicap": 0.0,  # study 11: it hurt with the first squeezer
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


# The grid of the search: best at width 64 and 128, each without hidden layers (the
# control) and with 1, 3 or 5 of them: 8 settings.
GRID = [
    {"width": width, "dense": depth > 0, "dense_depth": max(depth, 1)}
    for width in [64, 128]
    for depth in [0, 1, 3, 5]
]


@dataclass
class Scheduled(Lesson4):
    """Lesson 4's harness with a learning rate that shrinks every epoch: `decay`, the
    factor of an exponential schedule (1.0 keeps it constant, as the baseline trains).
    The scheduler only changes how the model learns: it adds no FLOPs to a prediction."""

    trainer: frozenset[str] = Lesson4.trainer | {"decay"}

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` until its validation macro F1 settles, and keep its best
        epoch; the learning rate times `decay` after every epoch."""
        patience = Patience(model, self.patience)

        def watch(epoch: int, fit: Fit) -> None:
            if on_epoch is not None:
                on_epoch(epoch, fit)
            if patience.see(epoch, fit):
                raise Settled

        decay = float(config.get("decay", 1.0))
        training = Training(
            lr=float(config.get("lr", 1e-3)),
            epochs=int(config.get("epochs", EPOCHS)),
            logdir=self.store.logdir(),
            optimizer=torch.optim.AdamW,
            optimizer_kwargs={
                "weight_decay": 0.01,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "amsgrad": False,
            },
            param_groups=None,  # every parameter in one group, at `lr`
            scheduler=(lambda opt: ExponentialLR(opt, gamma=decay))
            if decay < 1
            else None,
            scheduler_interval="epoch",
            metrics=[
                ScoreMetric("accuracy", data.classes),
                ScoreMetric("macro_recall", data.classes),
                ScoreMetric("macro_f1", data.classes),
            ],
            earlystop_kwargs=None,  # a run stops through my Patience
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
            device="cpu",
        )
        try:
            training.fit(model, data.train, data.test, data.classes, watch)
        except Settled:
            pass
        return patience.kept()


HARNESS = Scheduled()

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
    if model.config.projection == "best":  # chosen on the training opinions only
        docs = cast(Opinions, data.train.dataset).docs
        model.projection.choose(
            designs.opinion_cards(docs.streams["embed"]), torch.as_tensor(docs.labels)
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
