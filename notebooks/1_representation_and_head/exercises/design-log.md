# Design log: depth on Fashion-MNIST

Lesson 1. A record of the `/vectormesh:design` conversation, in the student's own answers.

## Hypothesis

- Investigate: does a deeper head (0 to 3 hidden layers) do better on Fashion-MNIST with
  `dinov2-small`?
- Expect: more layers increasingly beat depth 0 (0 < 1 < 2 < 3), because as complexity
  scales up the outcome increases as well.
- Builds on: no idea of the class.

## Stage 1: problem

- Predicted: the clothing class (10 classes) of a grayscale clothing photo, for webshops.
- Deep learning needed: yes, because hand-written rules would be too complex.
- Metric: accuracy.
- Acceptance bound: 90% (first 75%, raised after seeing the floor: "I want it to be better").
- No-training floor: not known beforehand; measured cosine centroid on
  `pttrn-io/fashion-mnist-dinov2-small` = **80.4%** test accuracy (4000 train / 1000 test,
  vectors of width 384). The floor does not reach the 90% bound.

## Stage 2: tensors

Confirmed by the student, from the facts of the cache:

- Raw item: one 28 × 28 grayscale image.
- Encoder: `dinov2-small`, already applied; the vectors are in the cache.
- One item after the encoder: a vector of shape `(384,)`, DINOv2's features.
- Label: one class number, 0 to 9.
- Into the loss: `(B, 10)` logits.
- Representations per image: one (`dinov2-small` only).
- The head maps 384 → 10, with 0 to 3 hidden layers between.

## Stage 3: pretrained model

- Encoder: `dinov2-small` (DINOv2, learned from about 142 million curated, mostly colour
  photos). Its vectors are already in the cache, so hardware is no issue.
- How Fashion-MNIST differs: "it's grayscale and clothing items."
- Why `dinov2-small` and not `mobilenet_v2_1.0_224`: "in class DINOv2 seemed better in
  tasks like this."
- Its floor without training (80.4%) is below the 90% bound, so a trained head has to
  close the gap.

## Stage 4: context

- No extra information: the `dinov2-small` vectors only, no hand-designed features, no
  second encoder.
- An idea for a later study: none.

## Stage 5: architecture

- Baseline: the linear head, 384 → 10 with no hidden layer (depth 0). `study.py`
  measures it separately, because `Head` in `designs.py` needs at least one hidden layer.
- One stream (`dinov2-small`), so one chain: the handed-out `Head` with 1 to 3 hidden
  layers (`Dense`), then the classifier to 10 classes.
- Hidden width `hidden_dim`: keep the handed-out range, 32 to 1024.
- All hidden layers have the same width.

## Stage 6: search space

- Searched: `n_hidden_layers` 1 to 3 (depth 0 is the baseline), `hidden_dim` 32 to 1024
  (log), `lr` 1e-4 to 1e-2 (log, so a learning rate that suits one depth does not decide
  the comparison).
- Fixed: `activation` gelu, `dropout` 0.0, `norm` none, `sigma` 0.0, `skip` False,
  `gate` False; dataset `fashion-mnist`, encoder `dinov2-small`.
- Metric: accuracy, maximised.
- Budget: 15 minutes. At about 20 s a trial (Part 1: median 15 s, mean 18 s at 15 epochs),
  about 39 search trials after the baseline and the winner's rerun (3 seeds each): about
  13 per depth.
- Open: dropout stays at 0.0 although a 3-layer head can overfit 4000 images; no reason
  given yet.

## Stage 7: search practices

- Floor without training: 80.4% accuracy, on the same test split as the trained heads.
- Trained baseline: the linear head on `dinov2-small`, 3 runs, by `study.py`.
- Winner: rerun 3 times; its gain is reported in sigmas of the baseline's spread.
- Logging: every trial in the Optuna store.
- Stopping: 15 epochs, plus the pruner (a trial in the bottom 25% after 4 epochs is
  stopped). The student keeps the pruner.
- Confirmed when, in the student's words: "when multiple layers beat 1 layer". No margin
  named yet.

## Stage 8: results

- The comparison, chosen before the search: the accuracy of all 2- and 3-layer trials
  against the 1-layer trials, read in `make optuna-dashboard`.
- A difference is real when it is larger than the baseline's spread.
- If the best head stays below 90%, that is written down; the bound does not move.
- Sharing: `make share LESSON=1`, through `docs/submit-runs.md`.
