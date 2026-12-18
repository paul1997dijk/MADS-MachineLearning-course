"""The design of your study: a head over the two DINOv2 vectors of an image, as a
supergraph, one typed stage per operation.

An image of the mix is two vectors, `(batch, 2, dim)`: its CLS token and the mean of its
patch tokens (`dim` is 384 for `dinov2-small`, 768 for `dinov2-base`). With the trainer
axis `form="grid"` the loader gives every vector folded into a grid instead,
`(batch, 2, 16, 24)` for small; the kernel reads that grid, and the plain head flattens
either form. The design picks the vectors it reads, turns them into features
(flattened, or read by a kernel on the grid), and gives a score per class from a dense
head, or from a mixture of such heads behind a router.

Every block the search may leave out is a choice in `forward` (`if self.config.moe:`),
and `@option("moe")` on its stage names the axis of the search space that decides it.
The config a trial draws picks the subgraph that is built. `option` and `Design` are in
`vectormesh.design`, the same for every lesson.

The choices of this design, each a bet about the data:

- `input`: the CLS vector, the patch mean, or both side by side;
- `kernel`: the grid of the chosen vectors (`form="grid"`) read by `conv_blocks` blocks
  of Conv2D -> GELU -> Conv2D, every conv with stride 2 and no pool: each conv halves
  both sides of the grid (16 x 24 -> 1 x 1 after five), so the head reads few numbers;
  folded 16 x 24, numbers 24 apart in the vector are neighbours, and the kernel bets
  that neighbours belong together, as lesson 2 bet on a folded beat;
- `conv_skip`: a skip around every conv block, `block(grid) + Conv1x1_stride4(grid)`, so
  what a block's convs lose can pass around them;
- `conv_norm`: a BatchNorm after every conv and on the skip, before the add, as in
  ResNet: it puts every channel on the same scale, so the block trains steadier;
- `width`, `depth`: the hidden layers of the head;
- `skip`: a projected skip around the hidden layers, `hidden + Projection(features)`
  (lesson 1's variant: the input and the hidden layer differ in width);
- `gate`: a gate on the output of the hidden layers (lesson 2);
- `norm`, `dropout`: a norm and dropout in every hidden layer; dropout sets a share of
  the hidden numbers to zero at random while training;
- `moe`: `n_experts` heads behind a router that runs one of them per image (3.2);
- `shared_classifier`: with `moe`, each expert is only the hidden layers and one
  classifier behind the router serves them all, as in Switch Transformer and Mixtral;
- `layer_skip`: a skip around every hidden layer, as in ResNet (`h + layer(h)`), in the
  head and in every expert;
- `expert`: the kind of expert in one choice (`"own-8"`, `"shared-64"`), which sets
  `width` and `shared_classifier` together, so a search can couple them.

In a shape, `*form` stands for any number of axes: `"batch 2 *form"` is `(batch, 2, 384)`
from the flat loader and `(batch, 2, 16, 24)` from the grid.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/3_scaling_and_search/exercises

Run it from the root of the course repository to build every combination of the options
and see the shape after every stage:

    uv run notebooks/3_scaling_and_search/exercises/designs.py

To design your own:

1. Add a stage: a method of `Mix` (or of `Head`, for a block inside the head) whose
   signature says the shape it takes and the shape it gives, under
   `@jaxtyped(typechecker=beartype)`. Build its layers in `__init__`, only when the
   config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import (
    Activation,
    Conv2D,
    Dense,
    Gate,
    NormKind,
    Projection,
    Serial,
    SparseMoE,
)
from vectormesh.design import Design, option

# the rows of the two vectors each input reads: 0 is the CLS token, 1 the patch mean
ROWS = {"cls": [0], "mean": [1], "both": [0, 1]}


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    input: Literal["cls", "mean", "both"] = "cls"
    width: int = 64  # of every hidden layer
    depth: int = 1  # hidden layers
    norm: NormKind = "none"
    dropout: float = 0.0
    channels: int = 8  # filters of the kernel
    kernel_size: int = 3
    pool: Literal["max", "mean"] = "max"  # unused since the kernel strides instead
    conv_blocks: int = 3  # blocks of Conv2D -> GELU -> Conv2D, every conv stride 2
    n_experts: int = 8
    kernel: bool = False
    conv_skip: bool = False  # a skip around every conv block
    conv_norm: bool = False  # a BatchNorm after every conv and on the skip
    skip: bool = False
    gate: bool = False
    moe: bool = False
    shared_classifier: bool = False  # with moe: experts share one classifier
    # with moe: the kind of expert in one choice, "own-8" or "shared-64": it sets
    # width and shared_classifier together ("" leaves both as they are)
    expert: str = ""
    # a skip around every hidden layer, as in ResNet: h + layer(h), projected where the
    # widths differ (the first layer)
    layer_skip: bool = False


class Residual(nn.Module):
    """Hidden layers with a skip around every one, as in ResNet: `h + layer(h)`. Where a
    layer changes the width (the first, from the features to `width`), the skip is a
    projection of `h` to the new width."""

    residual = True  # read by the drawing

    def __init__(self, widths: list[int], norm: NormKind, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Dense(a, b, norm=norm, dropout=dropout) for a, b in pairwise(widths)]
        )
        self.skips = nn.ModuleList(
            [Projection(a, b) if a != b else nn.Identity() for a, b in pairwise(widths)]
        )

    def forward(self, h: Tensor) -> Tensor:
        for layer, skip in zip(self.layers, self.skips, strict=True):
            h = layer(h) + skip(h)
        return h


def hidden_layers(config: Config, d_in: int) -> nn.Module:
    """The `depth` hidden layers of `width` from `d_in`: in a row, or with a skip around
    every one when `layer_skip` is on."""
    widths = [d_in] + [config.width] * config.depth
    if config.layer_skip:
        return Residual(widths, config.norm, config.dropout)
    return Serial(
        [
            Dense(a, b, norm=config.norm, dropout=config.dropout)
            for a, b in pairwise(widths)
        ]
    )


class Head(nn.Module):
    """Features in, a score per class out: lesson 1's head. `depth` hidden layers of
    `width`, a skip around them and a gate on them, then the classifier."""

    skip_projection: Projection
    gating: Gate

    def __init__(self, config: Config, d_in: int, n_classes: int) -> None:
        super().__init__()
        if config.depth < 1:
            raise ValueError(
                "Head: depth must be at least 1; without a hidden layer the head is the "
                "linear baseline, which study.py measures by itself"
            )
        self.config = config
        self.d_in = d_in
        self.width = config.width
        self.n_classes = n_classes
        # a Dense is Linear, Norm, GELU, Dropout; norm "none" and dropout 0 leave their
        # part in as the identity
        self.block = hidden_layers(config, d_in)
        # an optional stage's layers exist only in the subgraph that uses them, so
        # n_params counts what the trial trained
        if config.skip:
            self.skip_projection = Projection(d_in, config.width)
        if config.gate:
            self.gating = Gate(config.width)
        self.classifier = Projection(config.width, n_classes)

    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.block(features)

    @option("skip")
    @jaxtyped(typechecker=beartype)
    def skip(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.skip_projection(features)

    @option("gate")
    @jaxtyped(typechecker=beartype)
    def gate(
        self, hidden: Float[Tensor, "batch {self.width}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.gating(hidden)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, hidden: Float[Tensor, "batch {self.width}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.classifier(hidden)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        hidden = self.hidden(features)
        if self.config.skip:
            hidden = hidden + self.skip(features)
        if self.config.gate:
            hidden = self.gate(hidden)
        return self.classify(hidden)


class Mix(nn.Module):
    """An image's two vectors in, a score per class out. Each stage is a method whose
    signature states the shape it takes and the shape it gives, in the widths this model
    was built with, and `@jaxtyped` checks that statement on every call."""

    first_convs: nn.ModuleList
    second_convs: nn.ModuleList
    gelu: Activation
    skip_convs: nn.ModuleList
    batchnorms: nn.ModuleDict
    dense: Head
    experts: SparseMoE
    shared: Projection

    def __init__(
        self, config: Config, dim: int, height: int, breadth: int, n_classes: int
    ) -> None:
        super().__init__()
        if height * breadth != dim:
            raise ValueError(f"Mix: a grid of {height} x {breadth} does not hold {dim}")
        if config.expert:
            # "own-8": width 8, every expert its own classifier; "shared-64": width 64,
            # one classifier shared by every expert
            kind, _, width = config.expert.partition("-")
            if kind not in ("own", "shared") or not width.isdigit():
                raise ValueError(
                    f"Mix: expert {config.expert!r} is not 'own-<width>' or "
                    "'shared-<width>'"
                )
            config = replace(
                config, width=int(width), shared_classifier=kind == "shared"
            )
        self.config = config
        self.dim, self.height, self.breadth = dim, height, breadth
        self.n_classes = n_classes
        self.rows = ROWS[config.input]
        self.n_in = len(self.rows)
        if config.kernel:
            # each chosen vector is one channel of the grid; every conv has stride 2,
            # so each one halves both sides of the grid, and no pool follows
            k, c = config.kernel_size, config.channels
            self.channels = c
            # one block is Conv2D -> GELU -> Conv2D, each conv stride 2; the first conv of
            # the first block reads the chosen vectors as channels, every other conv the
            # `channels` of the conv before it
            self.first_convs = nn.ModuleList(
                [
                    Conv2D(self.n_in if i == 0 else c, c, k, stride=2, padding=k // 2)
                    for i in range(config.conv_blocks)
                ]
            )
            self.gelu = Activation("gelu")
            self.second_convs = nn.ModuleList(
                [
                    Conv2D(c, c, k, stride=2, padding=k // 2)
                    for _ in range(config.conv_blocks)
                ]
            )
            if config.conv_skip:
                # the skip around a block: a 1 x 1 conv with stride 4 takes the block's
                # input to the shape of its output (two stride-2 convs shrink 4 x a side)
                self.skip_convs = nn.ModuleList(
                    [
                        Conv2D(self.n_in if i == 0 else c, c, 1, stride=4)
                        for i in range(config.conv_blocks)
                    ]
                )
            if config.conv_norm:
                # as in ResNet: a BatchNorm2d after each conv, and on the skip before the
                # add; each normalises every channel over the batch and the grid
                where = ["conv1", "conv2"] + (["skip"] if config.conv_skip else [])
                self.batchnorms = nn.ModuleDict(
                    {
                        f"{at}{i}": nn.BatchNorm2d(c)
                        for i in range(config.conv_blocks)
                        for at in where
                    }
                )
            h, w = height, breadth
            for _ in range(2 * config.conv_blocks):
                h = (h + 2 * (k // 2) - k) // 2 + 1
                w = (w + 2 * (k // 2) - k) // 2 + 1
            self.d_in = c * h * w
        else:
            self.d_in = self.n_in * dim
        self.width = config.width
        if config.moe and config.shared_classifier:
            # as in Switch Transformer and Mixtral: each expert is only the hidden layers,
            # and one classifier behind the router serves all of them
            hiddens = [
                hidden_layers(config, self.d_in) for _ in range(config.n_experts)
            ]
            self.experts = SparseMoE(hiddens, self.d_in, config.width, k=1)
            self.shared = Projection(config.width, n_classes)
        elif config.moe:
            # n_experts heads; the router reads the features and runs one head per image
            heads = [
                Head(config, self.d_in, n_classes) for _ in range(config.n_experts)
            ]
            self.experts = SparseMoE(heads, self.d_in, n_classes, k=1, normalize=False)
        else:
            self.dense = Head(config, self.d_in, n_classes)

    @jaxtyped(typechecker=beartype)
    def choose(
        self, image: Float[Tensor, "batch 2 *form"]
    ) -> Float[Tensor, "batch {self.n_in} *form"]:
        return image[:, self.rows]  # a vector or a grid per chosen row

    @jaxtyped(typechecker=beartype)
    def flatten(
        self, chosen: Float[Tensor, "batch {self.n_in} *form"]
    ) -> Float[Tensor, "batch {self.d_in}"]:
        return chosen.flatten(1)

    @option("kernel")
    @jaxtyped(typechecker=beartype)
    def kernel(
        self, grid: Float[Tensor, "batch c {self.height} {self.breadth}"]
    ) -> Float[Tensor, "batch {self.d_in}"]:
        for i in range(self.config.conv_blocks):
            block = self.conv1_stride2(grid, i)
            if self.config.conv_norm:
                block = self.batchnorm(block, f"conv1{i}")
            block = self.activate(block)
            block = self.conv2_stride2(block, i)
            if self.config.conv_norm:
                block = self.batchnorm(block, f"conv2{i}")
            if self.config.conv_skip:
                skip = self.conv_skip(grid, i)
                if self.config.conv_norm:
                    skip = self.batchnorm(skip, f"skip{i}")
                block = block + skip
            grid = block
        return grid.flatten(1)  # (batch, channels, h', w'), flattened

    @jaxtyped(typechecker=beartype)
    def conv1_stride2(
        self, grid: Float[Tensor, "batch c h w"], i: int
    ) -> Float[Tensor, "batch {self.channels} h2 w2"]:
        """Conv2D, stride 2: halves both sides of the grid"""
        return self.first_convs[i](grid)

    @jaxtyped(typechecker=beartype)
    def activate(
        self, grid: Float[Tensor, "batch {self.channels} h w"]
    ) -> Float[Tensor, "batch {self.channels} h w"]:
        """GELU"""
        return self.gelu(grid)

    @jaxtyped(typechecker=beartype)
    def conv2_stride2(
        self, grid: Float[Tensor, "batch {self.channels} h w"], i: int
    ) -> Float[Tensor, "batch {self.channels} h2 w2"]:
        """Conv2D, stride 2: halves both sides of the grid"""
        return self.second_convs[i](grid)

    @option("conv_skip")
    @jaxtyped(typechecker=beartype)
    def conv_skip(
        self, grid: Float[Tensor, "batch c h w"], i: int
    ) -> Float[Tensor, "batch {self.channels} h2 w2"]:
        """Skip: 1 x 1 conv, stride 4, added to the block's output"""
        return self.skip_convs[i](grid)

    @option("conv_norm")
    @jaxtyped(typechecker=beartype)
    def batchnorm(
        self, grid: Float[Tensor, "batch {self.channels} h w"], at: str
    ) -> Float[Tensor, "batch {self.channels} h w"]:
        """BatchNorm2d: each channel to mean 0, spread 1"""
        return self.batchnorms[at](grid)

    @jaxtyped(typechecker=beartype)
    def head(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.dense(features)

    @option("moe")
    @jaxtyped(typechecker=beartype)
    def moe(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.experts(features)

    @option("shared_classifier")
    @jaxtyped(typechecker=beartype)
    def moe_hidden(
        self, features: Float[Tensor, "batch {self.d_in}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        """MoE of hidden layers: the router runs one expert per image"""
        return self.experts(features)

    @jaxtyped(typechecker=beartype)
    def shared_classify(
        self, hidden: Float[Tensor, "batch {self.width}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        """The classifier, shared by every expert"""
        return self.shared(hidden)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, image: Float[Tensor, "batch 2 *form"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        chosen = self.choose(image)
        if self.config.kernel:
            if chosen.ndim != 4:
                raise ValueError(
                    "Mix: the kernel reads the grid the loader gives with form='grid'; "
                    f"this batch is {tuple(image.shape)}, put form='grid' in SPACE"
                )
            features = self.kernel(chosen)
        else:
            features = self.flatten(chosen)
        if self.config.moe and self.config.shared_classifier:
            return self.shared_classify(self.moe_hidden(features))
        if self.config.moe:
            return self.moe(features)
        return self.head(features)


def control_width(flops: int, d_in: int, n_classes: int) -> int:
    """The width of the plain head (one hidden layer, every option off) that does `flops`
    FLOPs per image: the control of equal compute of a design that does `flops`. Such a
    head does `2 * (d_in * w + w * n_classes)` FLOPs per image."""
    return max(1, round(flops / (2 * (d_in + n_classes))))


# The model and the config that switches its options, as the study reads them; the head
# inside it, with its own options.
DESIGN = Design(Mix, Config)
HEAD = Design(Head, Config)


if __name__ == "__main__":
    # dinov2-small as the loader gives it with form="grid": two vectors of 384 numbers,
    # each folded 16 x 24; 321 classes. Every combination reads the grid (the plain head
    # flattens it); with form="flat", (2, 2, 384), the kernel is refused. Two images are
    # enough to trace every shape.
    DESIGN.show(
        torch.randn(2, 2, 16, 24), dim=384, height=16, breadth=24, n_classes=321
    )
    HEAD.show(torch.randn(2, 384), d_in=384, n_classes=321)
