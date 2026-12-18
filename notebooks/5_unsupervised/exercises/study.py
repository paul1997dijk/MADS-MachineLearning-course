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
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import datasets
import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
import torch
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import (  # ty: ignore[import-not-found]
    CHOICES,
    DEVICE,
    Lesson5,
    groups,
    schedule,
    tail,
)
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from notebooktester import param
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from hpo.exercise import Data, Exercise, Questions
from hpo.measure import Confusion, Fit, OnEpoch, ScoreMetric, Training
from hpo.record import Idea
from hpo.search import Choice, Config, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-two-blocks-from-scratch".
STUDY = "paul-13-base-coarser-or-deeper"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=5` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    "from base 4x4 with 1 block: coarser tokens (8x8) or more blocks trained (3)",
    builds_on="dazzling-dragonfly-00",  # study 12: base 2x2 0.919, 4x4 0.910
)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = (
    "3 unfrozen blocks raise accuracy, because more blocks can learn more than one; "
    "8x8 costs accuracy, because averaging a quarter of the image reduces the "
    "information too much"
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
MAX_EPOCHS = param(
    60, test=2
)  # the ceiling of a run; 30 until study 8, 100 in study 10
PATIENCE = 5  # epochs without a better validation accuracy before a run stops; the
# space may set it per run ("patience")
STOP_EARLY = True  # False: every run trains all MAX_EPOCHS and keeps its best epoch

# The two schedules of my own, beside the harness's three. Both start at the full lr
# (no warmup), like "constant", and move the lr of the head and the block by one factor.
STEP_AT = 12  # "step": the lr x 0.1 from this epoch on (study 3: best epoch 11-22);
# the space may set it per run ("step_at")
PLATEAU_WAIT = 2  # "plateau": the lr x 0.1 after this many epochs without a better
# validation accuracy; again after the next 2, and so on (below PATIENCE, so the lr
# drops before a run is stopped)
DROP = 0.1
FLOOR = 0.01  # "plateau" drops at most twice: to 0.1 and 0.01 of the lr
SCHEDULES = ["constant", "warmup-cosine", "warmup-linear", "step", "plateau"]

SPACE = Space(
    {
        "dataset": "clevr-count",
        "encoder": "dinov2-base",  # the question: 4x wider blocks, richer tokens
        "unfrozen": Choice([1, 3]),  # 3 with 4x4 (0.72 G): the class gained 4-6 points
        "start": "pretrained",
        "n_labels": 4000,  # study 3: 0.894 against 0.850 at 2,000
        "lr": 1e-3,
        # the question: up to where it falls (study 2 never found it); x0.1 at epoch 12
        "lr_blocks": 1e-4,  # study 9: 0.877 at patience 10, the best; higher overshoots
        "schedule": "step",  # study 4: step 0.903 (sd 0.009), rerun 0.912
        "weight_decay": 0.01,
        "pool": "mean",  # study 8: cls and both did not beat mean
        "attend": False,  # study 7: attend lost 2.3 points
        "depth": 1,  # study 7: 0.875 against 0.868 at depth 0
        "width": 64,
        "dropout": 0.0,  # study 11: closed the gap, but no gain in accuracy
        "merge": Choice([4, 8]),  # 8 with 1 block (0.07 G): 5 tokens, a quarter each
        "keep": 0,  # study 6: picking by norm did worse than averaging
        "patience": 10,  # study 10: patience 20 added nothing (0.879 against 0.878)
        "step_at": 12,  # study 10: 12, 25 and 40 within 0.003 of each other
        "epochs": MAX_EPOCHS,  # a ceiling: patience ends a run once it stops improving
    }
)

# How many minutes do you give this study, on this machine? It runs on the laptop (CPU);
# the budget counts 619 s a trial (the notebook's Colab trial at 60 epochs). Here a base
# run of 8x8 with 1 block takes about 4 minutes, of 4x4 with 3 blocks about 18 (3x
# study 12's 6): about 660 s on average. 13 trials allowed, a timeout of 13 x 619 s =
# 2.2 hours: about 12 runs (6 per setting, the grid keeps them even), plus the baseline
# and the winner's rerun.
MINUTES = 165
MEASURED_ON = None  # None: the notebook's own trials, measured on Colab's GPU


class Grid(optuna.samplers.BaseSampler):
    """Every combination of the values of `grid` in turn, in a shuffled order, then all of them again, so
    each setting gets as many trials as the minutes allow (as in lesson 4). The next
    trial goes to the setting with the fewest finished trials."""

    def __init__(self, grid: dict[str, list] | list[dict]) -> None:
        if isinstance(grid, dict):  # every value of each axis crossed
            self.names = list(grid)
            self.combos = list(product(*grid.values()))
        else:  # only the settings listed
            self.names = list(grid[0])
            self.combos = [tuple(c[name] for name in self.names) for c in grid]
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
        return self.fewest(study)[self.names.index(param_name)]

    def fewest(self, study: optuna.Study) -> tuple:
        """The setting with the fewest finished trials, the first in the shuffled order
        on a tie: a trial that broke off (a Colab session that stopped) leaves no gap."""
        done = study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
        )
        count = {combo: 0 for combo in self.combos}
        for t in done:
            combo = tuple(t.params.get(name) for name in self.names)
            if combo in count:
                count[combo] += 1
        return min(self.combos, key=lambda combo: count[combo])


# two settings, each one step from study 12's base 4x4 with 1 block (0.910), not a
# cross: 8x8 with 3 blocks and 4x4 with 1 block are left out
GRID = [{"merge": 8, "unfrozen": 1}, {"merge": 4, "unfrozen": 3}]


@dataclass
class Patience:
    """Stops a run once its validation accuracy has not improved for `patience` epochs,
    and keeps the parameters and the scores of its best epoch."""

    model: nn.Module
    patience: int
    best: float = -1.0
    epoch: int = 0  # the kept epoch, counted from 1
    waited: int = 0
    seen: int = 0  # the epochs that ran
    state: dict[str, Tensor] = field(default_factory=dict)
    confusion: Confusion | None = None
    fit: Fit = field(default_factory=Fit)

    def see(self, epoch: int, fit: Fit) -> bool:
        """Record the fit after `epoch` (counted from 0); True when the run should stop."""
        accuracy = fit.scores().accuracy
        self.fit = fit
        self.seen = epoch + 1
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
class Plateau:
    """The factor of "plateau": DROP times smaller after every PLATEAU_WAIT epochs in
    which the validation accuracy did not improve."""

    factor: float = 1.0
    best: float = -1.0
    waited: int = 0

    def see(self, fit: Fit) -> None:
        accuracy = fit.scores().accuracy
        if accuracy > self.best:
            self.best, self.waited = accuracy, 0
            return
        self.waited += 1
        if self.waited >= PLATEAU_WAIT:
            self.factor = max(FLOOR, self.factor * DROP)
            self.waited = 0


def scheduler(
    kind: str,
    total: int,
    steps_per_epoch: int,
    plateau: Plateau,
    step_at: int = STEP_AT,
) -> Callable[[torch.optim.Optimizer], LRScheduler]:
    """The scheduler of `kind`: the harness's three, or "step" (at epoch `step_at`) and
    "plateau"."""

    def make(optimizer: torch.optim.Optimizer) -> LRScheduler:
        if kind == "step":
            at = step_at * steps_per_epoch
            return LambdaLR(optimizer, lambda step: DROP if step >= at else 1.0)
        if kind == "plateau":
            return LambdaLR(optimizer, lambda step: plateau.factor)
        return schedule(optimizer, kind, total)

    return make


@dataclass
class Patient(Lesson5):
    """Lesson 5's harness, but a run trains until its validation accuracy has not
    improved for PATIENCE epochs (at most MAX_EPOCHS), and keeps its best epoch; and it
    has two schedules more, "step" and "plateau"."""

    epochs: int = MAX_EPOCHS  # what the budget counts a trial as
    trainer: frozenset[str] = Lesson5.trainer | {"patience", "step_at"}  # settings of
    # the harness
    choices: dict[str, list[str]] = field(
        default_factory=lambda: {**CHOICES, "schedule": SCHEDULES}
    )

    def train(
        self, model: nn.Module, data: Data, config: Config, on_epoch: OnEpoch
    ) -> Fit:
        """Lesson5.fit, with `scheduler` in place of the harness's schedule; "plateau"
        reads the validation accuracy after every epoch."""
        epochs = int(config.get("epochs", MAX_EPOCHS))
        steps = len(data.train)
        kind = str(config.get("schedule", "constant"))
        plateau = Plateau()

        def watch(epoch: int, fit: Fit) -> None:
            plateau.see(fit)
            on_epoch(epoch, fit)

        training = Training(
            lr=float(config.get("lr", 1e-3)),
            epochs=epochs,
            logdir=self.store.logdir(),
            optimizer=torch.optim.AdamW,
            device=DEVICE,
            optimizer_kwargs={
                "weight_decay": float(config.get("weight_decay", 0.01)),
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "amsgrad": False,
            },
            param_groups=lambda m: groups(m, config),
            scheduler=scheduler(
                kind,
                epochs * steps,
                steps,
                plateau,
                int(config.get("step_at", STEP_AT)),
            ),
            scheduler_interval="step",
            metrics=[
                ScoreMetric("accuracy", data.classes),
                ScoreMetric("macro_recall", data.classes),
                ScoreMetric("macro_f1", data.classes),
            ],
            earlystop_kwargs=None,  # my own Patience stops a run (fit), not the trainer's
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
        )
        return training.fit(model, data.train, data.test, data.classes, watch)

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        patience = Patience(model, int(config.get("patience", PATIENCE)))

        def watch(epoch: int, fit: Fit) -> None:
            if on_epoch is not None:
                on_epoch(epoch, fit)
            if patience.see(epoch, fit) and STOP_EARLY:
                raise Settled

        try:
            self.train(model, data, config, watch)
        except Settled:
            pass
        setting = ", ".join(f"{name}={config.get(name)}" for name in Grid(GRID).names)
        print(
            f"\nrun done : {setting}  accuracy {patience.best:.3f}  (best epoch "
            f"{patience.epoch} of {patience.seen})",
            flush=True,
        )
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
        like=MEASURED_ON,
    )
    exercise.run()


if __name__ == "__main__":
    main()
