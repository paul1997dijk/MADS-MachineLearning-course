"""Your study of lesson 2, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of `04_exercise.ipynb` has
run on this machine (it measures what one trial costs here):

    uv run notebooks/2_kernels_state_and_gates/exercises/study.py

The runs go to the Optuna studies `lesson2-study-<STUDY>` (the search) and
`lesson2-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=2`
hands them in. Every run carries `designs.py` as its design script and logs its whole
confusion matrix: the search maximises `OBJECTIVE`, and every other metric can be read
from the runs later. The study itself is `hpo.exercise.Exercise`, the same in every
lesson; `harness.py` is what lesson 2 gives it.
"""

import sys
from dataclasses import replace
from pathlib import Path

import datasets
import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import HARNESS  # ty: ignore[import-not-found]
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from notebooktester import param
from torch import Tensor, nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-state-after-kernels".
STUDY = "paul-2beats-excite"

# What does your study investigate, in a few words of your own? Which idea does it build
# on? Your first one builds on the exercise as handed out; after that, name an idea of
# the class as the class page shows it: builds_on="blissful-bee-18".
IDEA = Idea.of(
    "Whether a squeeze excite helps increase macro recall / recall S",
    # my fourth study of lesson 2: two heartbeats, depth 4, 16 epochs
    builds_on="chortling-zebra-66",
)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = "I expect a squeeze excite to diminish the macro recall and recall S"

# Which metric does the search maximise? N is nine beats in ten, so "accuracy" rewards a
# model that says N; "macro_recall" counts a missed S as much as a missed N. Every run
# logs both, and every metric per class.
OBJECTIVE = "macro_recall"

# Every trial trains 8 epochs, as in the handed-out harness; 1 when notebooktester runs
# it. Study 4 tried 16: a narrower spread, but not the result I wanted.
EPOCHS = param(8, test=1)

# Which axes does your search space search, and over which ranges? Every option of
# designs.py (@option) needs an axis here: search it with Choice([False, True]), or fix it
# to one value. Which axes do the trials you can afford cover well enough to read?
SPACE = Space(
    {
        "dataset": "mitbih",
        # the beat before, then the beat: every input is (374, 1)
        "previous": True,
        "kernel_size": 3,
        "width": 16,
        # one block more than the earlier studies: 374 -> 187 -> 93 -> 46 -> 23 steps
        "depth": 4,
        "downsample": "pool",
        "norm": "none",
        "sigma": 0.0,
        # before the classifier, against overfitting; fixed at trial 3 of study 4
        "dropout": 0.19,
        # fixed where the first study found the highest S recall
        "parallel": False,
        "fold": False,
        "skip": True,
        # squeeze-excite on the channels of every block
        "excite": Choice([False, True]),
        "state": True,
        "gate": False,
        # every class weighs as much in the loss: rather a false alarm than a missed S
        "class_weight": 1.0,
        # fixed at trial 3 of study 4, the highest S recall there (0.319)
        "lr": 4.35e-4,
        "epochs": EPOCHS,
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 120

# Every run of this study, the linear baseline too, gets the beat before in front.
STUDY_HARNESS = replace(HARNESS, previous=True)

logger.remove()
logger.add(sys.stderr, level="WARNING")
datasets.disable_progress_bars()
hub_quiet()
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    # the length of the input: 374 steps with the beat before, 187 without
    example = data.example
    if not isinstance(example, Tensor):
        raise TypeError("lesson 2's example input is one tensor of beats")
    steps = int(example.shape[1])
    return DESIGN.build(config, n_classes=len(data.classes), steps=steps)


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    exercise = Exercise(
        STUDY_HARNESS,
        questions,
        SPACE,
        DESIGN,
        make_model,
        Path(designs.__file__).resolve(),
        # no pruner: every trial runs all its epochs, so a slow-starting state is not
        # stopped before it catches up
        pruner=None,
    )
    exercise.run()


if __name__ == "__main__":
    main()
