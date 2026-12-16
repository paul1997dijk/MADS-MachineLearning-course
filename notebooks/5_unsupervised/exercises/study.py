"""Your study of lesson 5, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of the lesson's exercise
notebook has run on this machine (it measures what one trial costs here):

    make study LESSON=5

The runs go to the Optuna studies `lesson5-study-<STUDY>` (the search) and
`lesson5-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=5`
hands them in. Every run carries `designs.py` as its design script, its whole confusion
matrix, its accuracy after every epoch, and what one image costs it: `flops_per_image`
and `latency_us`, beside `n_params`. The baseline is the linear probe: one linear layer
on the mean of the patch tokens of the frozen encoder, trained on every train row. The
study itself is `hpo.exercise.Exercise`, the same in every lesson; `harness.py` is what
lesson 5 gives it.
"""

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import datasets
import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import DEVICE, Lesson5, tail  # ty: ignore[import-not-found]
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from notebooktester import param
from torch import Tensor, nn

from hpo.exercise import Data, Exercise, Questions
from hpo.measure import Confusion, Fit, OnEpoch
from hpo.record import Idea
from hpo.search import Choice, Config, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-two-blocks-from-scratch".
STUDY = "paul-2-one-block-lr-search"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=5` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    "the learning rate of 1 unfrozen block (1e-5, 3e-5, 1e-4): can a larger step let 1 "
    "block catch up with 3",
    builds_on="nutty-gaur-86",  # study 1: 1 block 0.709, 3 blocks 0.762 at lr 1e-5
)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = (
    "block lr behaves like a bell curve: accuracy goes up as the block lr gets larger, "
    "because a larger step lets the block adapt faster, until some point where it "
    "starts hurting accuracy, because a too high learning rate steers the learning too "
    "fast; I want to find the optimum lr to start building a scheduler"
)

# Which metric does the search maximise? "accuracy", or "macro_recall" when every count
# should count as much. Every run logs both, and every metric per class.
OBJECTIVE = "accuracy"

# Which axes does your search space search, and over which ranges? The axes:
#
# - dataset: "clevr-count", the only one;
# - encoder: "dinov2-small" or "dinov2-base";
# - unfrozen: how many of the last blocks of the encoder train, 0 to 3; 0 trains the
#   head only;
# - start: the blocks that train start "pretrained" (DINOv2's weights) or "random";
# - n_labels: how many train rows a run takes, 250 to 4,000 (every train row); a
#   smaller number is a subset of a larger one;
# - lr: the learning rate of the head; lr_blocks: that of the blocks that train;
# - schedule: how the learning rates move within a run, after every step (3.8,
#   "Learning rate schedulers"): "constant", "warmup-cosine" (a linear rise, then
#   cosine decay to zero) or "warmup-linear" (the same rise, then a straight line down
#   to zero);
# - weight_decay: of AdamW;
# - pool: "cls", "mean" (of the patch tokens) or "both" (designs.py);
# - attend: the patch tokens pooled with learned weights instead of the mean;
# - depth, width, dropout: the hidden layers of the head; depth 0 is one linear layer;
# - epochs: the epochs of a run, each the same number of steps whatever n_labels is.
#
# The space below is the starter space: it searches unfrozen, lr_blocks and schedule,
# at 1,000 labels, and fixes the rest. Every option of designs.py (@option) needs an
# axis here: search it with Choice([False, True]), or fix it to one value.
#
# Things to investigate, each one axis to open or one value to move:
#
# - more labels: n_labels up to 4,000 (every train row), or down to 250;
# - the schedule: a constant rate against warmup and decay, and whether the shape of
#   the decay matters, at 1,000 labels and at more;
# - the learning rate of the blocks against the number of blocks that train;
# - blocks that start "random" against "pretrained", at few and at many labels;
# - the pool: "cls", "mean" or "both", and attend over the patches;
# - a head with hidden layers (depth, width, dropout) against more blocks unfrozen;
# - "dinov2-base" against "dinov2-small" at the same budget.
MAX_EPOCHS = param(30, test=2)  # the ceiling of a run, was a fixed 10
PATIENCE = 5  # epochs without a better validation accuracy before a run stops

SPACE = Space(
    {
        "dataset": "clevr-count",
        "encoder": "dinov2-small",
        "unfrozen": 1,  # study 1: 3 blocks cost 3x the FLOPs for about 5 points
        "start": "pretrained",
        "n_labels": 1000,
        "lr": 1e-3,
        "lr_blocks": Choice([1e-5, 3e-5, 1e-4]),  # the question; 1e-5 repeats study 1
        "schedule": "constant",  # a decay planned over MAX_EPOCHS breaks when patience stops early
        "weight_decay": 0.01,
        "pool": "mean",
        "attend": False,
        "depth": 0,
        "width": 64,
        "dropout": 0.0,
        "epochs": MAX_EPOCHS,  # a ceiling: patience ends a run once it stops improving
    }
)

# How many minutes do you give this study, on this machine? The budget counts every
# trial as a full MAX_EPOCHS: Colab measured 310 s for that, so 88 minutes hold 15
# trials (3 settings x 5 runs) after the baseline and the winner. A 1-block trial took
# 1-2 minutes in study 1, so it should take about 30-40 minutes.
MINUTES = 88


class Grid(optuna.samplers.BaseSampler):
    """Every value of `grid` in turn, in a shuffled order, then all of them again, so
    each setting gets as many trials as the minutes allow (as in lesson 4)."""

    def __init__(self, grid: dict[str, list]) -> None:
        self.names = list(grid)
        self.combos = list(zip(*grid.values(), strict=True))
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


GRID = {"lr_blocks": [1e-5, 3e-5, 1e-4]}


@dataclass
class Patience:
    """Stops a run once its validation accuracy has not improved for `patience` epochs,
    and keeps the parameters and the scores of its best epoch."""

    model: nn.Module
    patience: int
    best: float = -1.0
    epoch: int = 0  # the kept epoch, counted from 1
    waited: int = 0
    state: dict[str, Tensor] = field(default_factory=dict)
    confusion: Confusion | None = None
    fit: Fit = field(default_factory=Fit)

    def see(self, epoch: int, fit: Fit) -> bool:
        """Record the fit after `epoch` (counted from 0); True when the run should stop."""
        accuracy = fit.scores().accuracy
        self.fit = fit
        if accuracy > self.best:
            self.best, self.epoch, self.waited = accuracy, epoch + 1, 0
            self.state = {
                k: v.detach().clone() for k, v in self.model.state_dict().items()
            }
            self.confusion = fit.confusion
        else:
            self.waited += 1
        return self.waited >= self.patience

    def kept(self) -> Fit:
        """The fit with the parameters and the confusion of the kept epoch."""
        if self.state:
            self.model.load_state_dict(self.state)
        return self.fit.model_copy(update={"confusion": self.confusion})


class Settled(Exception):
    """Raised after an epoch to end a run whose validation accuracy stopped improving."""


@dataclass
class Patient(Lesson5):
    """Lesson 5's harness, but a run trains until its validation accuracy has not
    improved for PATIENCE epochs (at most MAX_EPOCHS), and keeps its best epoch."""

    epochs: int = MAX_EPOCHS  # what the budget counts a trial as

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        patience = Patience(model, PATIENCE)

        def watch(epoch: int, fit: Fit) -> None:
            if on_epoch is not None:
                on_epoch(epoch, fit)
            if patience.see(epoch, fit):
                raise Settled

        try:
            super().fit(model, data, config, watch)
        except Settled:
            pass
        return patience.kept()


HARNESS = Patient()

logger.remove()
logger.add(sys.stderr, level="WARNING")
datasets.disable_progress_bars()
hub_quiet()
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    # the blocks after the cache of this config, frozen or trained as it says; the model
    # goes to the device it trains on
    part = tail(config)
    model = DESIGN.build(
        config,
        blocks=part.blocks,
        norm=part.norm,
        n_frozen=part.n_frozen,
        n_classes=len(data.classes),
    )
    return model.to(DEVICE)


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    # No pruner: every run stops by itself once its validation accuracy settles
    # (Patience); the grid gives each number of blocks the same number of trials.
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
