# Design log: two beats as input, for the recall of S

Lesson 2. A record of the `/vectormesh:design` conversation, in the student's own answers.

## The idea

- Investigate: "how we can increase the recall for the S type heartbeats": does
  combining two heartbeats for the input increase S recall?
- Expect: the recall gets higher, "as the problem with S type heartbeats is not something
  that can easily be distinguished from individual heartbeats."
- Builds on: the exercise as handed out.

## Stage 1: problem

- Predicted: the class of a beat (N, S, V); S beats go to cardiologists for further
  investigation.
- A false alarm (N called S) is acceptable: "I'd rather have false alarms than missed
  S type heartbeats."
- Metric: the study is judged by S recall. The search maximises `macro_recall`, because
  `OBJECTIVE` only takes `accuracy` or `macro_recall`; the student chose `macro_recall`.
- Acceptance bound: S recall 0.20 (priority) and macro recall 0.70.
- Floor and baselines from Part 1, on the six patients of validation:

  | | N | S | V | macro recall |
  |---|---|---|---|---|
  | linear baseline | 0.999 | 0.000 | 0.015 | 0.338 |
  | 1-nearest-neighbour, no training | 0.949 | 0.021 | 0.607 | 0.526 |
  | handed-out design | 0.954 | 0.018 | 0.685 | 0.552 |

## Stage 2: tensors

- One row: one beat of 187 samples (360 Hz, about half a second), one channel, padded
  with zeros after the beat. Each row carries `record` (the patient) and `r_peak`; the
  rows of a patient are in time order.
- The input: the beat before it (its neighbour in the same patient), then this beat, in
  time: `(B, 374, 1)`. "In time, because this is most clear in my head."
- Every beat is its own sample, with its own label; the beat before is only context.
- The first beat of a patient takes the patient's last beat as the beat before.
- Into the loss: `(B, 3)`, one score for N, S and V.
- One stream: the raw beats, no encoder.
- First idea was a random beat of the same patient; changed to the neighbouring beat
  once it was clear a random beat carries no timing.

## Stage 3: pretrained model

- None: the kernels are trained from scratch, as in the handed-out `Beats`.
- Why: "the one beat kernels show almost no success in recalling S type beats. Thus new
  kernels might be a smart start, especially since I'm changing the input."

## Stage 4: context

- Only the two beats, nothing beside them: "I want an easy start from which I can build
  more complex steps. If I add more details I lose the insight as to which factor caused
  what to happen."
- Noted: two padded rows side by side show the real time between the beats only
  indirectly (where the zero padding starts, whether the next spike is inside the
  previous row).
- For a later study: add the RR interval (`r_peak` of this beat minus that of the beat
  before).

## Stage 5: architecture

- Comparison: always two beats, `(B, 374, 1)`, against the one-beat runs of Part 1.
  "I don't care about the fairness of the comparison." A difference with Part 1 also
  carries the other search, space and budget.
- Baselines: the linear model on 374 steps (the study's own baseline) and the linear
  model on 187 steps from Part 1 (macro recall 0.338, S recall 0.000). These two differ
  only in the second beat.
- Architecture: the handed-out `Beats` chain (noise, a first 1D kernel, `depth` blocks
  each with a downsample, the classifier to N, S and V), built for 374 steps instead of
  187. `fold` (a grid of 11 × 17 = 187) does not fit 374 steps.
- `state` (a GRU over the shortened sequence) is in the search, because the input is
  several beats in order.

## Stage 6: search space

- Searched: `state` (on or off), `lr` 3e-4 to 3e-3 (log), `parallel` (on or off),
  `skip` (on or off).
- Fixed: `kernel_size` 3, `width` 16, `depth` 3, `downsample` pool, `class_weight` 1,
  `fold` off (does not fit 374 steps), `dropout` 0.0, `gate` off, `excite` off, `norm`
  none, `sigma` 0.0.
- `class_weight` 1: every class weighs as much in the loss, so S is called more often,
  with more false alarms; in line with "rather false alarms than missed S".
- First ten axes were searched; cut to four once it was clear that about 15 trials
  cannot read ten.
- Metric: `macro_recall`, maximised; S recall read per trial.
- Budget: 45 minutes. At about 130 s a trial (Part 1: median 65 s on one beat; twice
  the steps, more with `state`), about 14 to 17 search trials after the linear baseline
  and the winner's rerun (3 runs).

## Stage 7: search practices

- Floor: 1-nearest-neighbour from Part 1, macro recall 0.526 and S recall 0.021, on the
  same six patients.
- Trained baseline: the linear model on 374 steps, 3 runs. The winner is rerun 3 times.
- Spread in Part 1 over 3 runs: the handed-out design ±0.007 macro recall and ±0.002
  S recall; the linear model ±0.001.
- Stopping: 8 epochs, **no pruner** (so a slow-starting `state` trial is not stopped
  early).
- The comparison, chosen before the search: the two linear baselines (374 against 187
  steps), and the study's winner against the winner of Part 1's design, on S recall and
  macro recall.

## Stage 8: results

- Reading: `make optuna-dashboard`, S recall per trial against `state`, `parallel` and
  `skip`; `study.py` prints the winner against the linear baseline on 374 steps.
- The second beat does not help "when the linear model has 0 recall" (S recall of the
  linear model on 374 steps).
- Below the bound: "the model is not as strong as I'd like, so other changes might be
  needed."
- Sharing: `make share LESSON=2`, through `docs/submit-runs.md`.
