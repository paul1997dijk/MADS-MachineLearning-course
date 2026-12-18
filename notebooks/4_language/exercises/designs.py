"""The design of your study: a model over the chunks of a Supreme Court opinion, as a
supergraph, one typed stage per operation.

An opinion comes as two streams of the same chunks, each a `Padded` batch (lesson 4.3):
`embed`, one bge vector of 1024 numbers per chunk, and `regex`, the 58 legal patterns of
4.5 per chunk, standardised. The mask of a `Padded` batch is True where a chunk is real
and False where it is padding; every stage that looks across chunks takes it.

The design projects every chunk, optionally lets the chunks attend to each other,
aggregates them to one vector, optionally adds the regex stream beside it, optionally
passes it through a hidden layer, and scores the 13 issue areas.

Every block the search may leave out is a choice in `forward` (`if self.config.regex:`),
and `@option("regex")` on its stage names the axis of the search space that decides it.
The config a trial draws picks the subgraph that is built. `option` and `Design` are in
`vectormesh.design`, the same for every lesson.

The choices of this design:

- `width`: the numbers per chunk after the projection (4.3: 64);
- `ends`: before the projection, only the first `ends_k` and the last `ends_k` real chunks
  of every opinion, where the introduction and the conclusion stand; an opinion of fewer
  than 2 x `ends_k` chunks keeps every chunk, once. Without it every chunk is read;
- `middle`: before the projection, only the `middle_k` real chunks around the middle of
  every opinion (the pages that told the area best in the page test of 14 Dec); an
  opinion of at most `middle_k` chunks keeps every chunk. Fewer chunks, fewer FLOPs after
  the projection;
- `projection`: `"learned"`, a Linear layer 1024 -> `width` that trains (1024 x `width`
  parameters), `"random"`, a matrix drawn once from N(0, 1/`width`) with a fixed seed and
  never trained: no parameters, the same FLOPs. A random projection keeps the distances
  between chunks about the same (Johnson-Lindenstrauss), so it asks how much learning the
  projection adds; or `"first"`, the first `width` of the 1024 numbers, the rest dropped:
  no parameters, no FLOPs. bge was not trained to put its most telling numbers first;
  `"best"`, the `width` numbers that differ most between the areas (an F-test of every
  number on the training opinions' cards, chosen once in `make_model`): no parameters,
  the same FLOPs as `"first"`; or `"hash"`, feature hashing: every one of the 1024
  numbers is added, with a fixed random sign, into one of `width` buckets, so every
  output mixes about 1024 / `width` inputs, like a very sparse random projection. No
  parameters; it costs about 1024 additions per chunk whatever the width, which the FLOP
  counter (matrix products only) does not count, as it does not count `"first"`'s slice;
- `conv`: `conv_depth` blocks of Conv1D -> GELU -> Conv1D along the chunks, between the
  projection and the attention, each with a skip around it: `x + block(x)`. A block's
  first conv keeps the number of chunks, its second has stride `conv_stride`: 1 keeps
  it, 2 halves it, and then the skip is a 1 x 1 conv with stride 2 and the mask shrinks
  with the chunks. Every conv reads `conv_kernel` neighbouring chunks; padding chunks
  are set to zero before every conv, so they add nothing to a window;
- `attention`: attention over the chunks of an opinion before the aggregation, with
  `heads` heads (4.3's attention head; vectormesh's `Attention` drops 10% of the
  attention weights while it trains). It adds no position vectors, so it does not see
  the order of the chunks (4.2.3). With `window` above 0 a chunk attends only to the
  chunks at most `window` places away (a band mask beside the padding mask), the only
  sense of nearness it then has; 0 lets every chunk see every chunk. Within a chunk bge already attended; across
  chunks this stage adds parameters the training opinions must train. The mean right
  after it makes the pair a weighted mean of the chunks whose weights depend on the
  other chunks of the opinion; a stage between them (the feed-forward layer of a
  `TransformerBlock`, 4.2) would let the mixed chunks change before they are averaged;
- `aggregate`: the mean of the real chunks (`"mean"`, 4.3), or a mean weighted by a
  learned score per chunk (`"weighted"`): attention with one learned query of `width`
  numbers, the same for every opinion, and the chunks as keys and values;
- `regex`: the legal patterns as a second stream, their masked mean concatenated beside
  the opinion's vector (4.5);
- `chunk_dropout`: right after the projection, while training, a share of the numbers of
  every chunk set to zero (and the rest scaled up), against overfitting; 0 leaves it out;
- `neighbours`: the votes of the `k` nearest training opinions (cosine distance between
  opinion cards, the mean of their bge chunks, as 4.4 retrieves chunks), 13 shares that
  add up to 1, concatenated beside the opinion's vector. A closer neighbour counts more.
  The index holds the training opinions of the run (`remember`, called by `make_model`);
  while training an opinion never finds itself in it. With `vote_space` "squeezed" the
  cards are compared on the `width` numbers of the projection instead of all 1024, which
  costs 2 x n_train x `width` FLOPs instead of 2 x n_train x 1024;
- `handicap`: while training, this much is subtracted from the scores of the areas in
  `FOCUS_AREAS` (4, 6, 9, 10) before the loss, so the model learns to give them higher
  scores; predictions are made without it, so those areas win more doubtful opinions
  (logit adjustment, Menon et al., 2021, on chosen areas); 0 leaves it out;
- `dense`: a hidden layer of `width` numbers with GELU and `dropout` before the
  classifier; without it the model is linear after the projection, up to the attention.
  `dense_depth` stacks that many hidden layers (Linear -> GELU each), so the borders between
  the areas can bend more. With `dense_skip` every hidden layer whose input has `width`
  numbers is wrapped as `x + layer(LayerNorm(x))`, so a deep stack trains as easily as a
  shallow one (lesson 3);
- `moe`: after that hidden layer, or in its place, a mixture of `n_experts` experts behind a
  router that runs one of them per opinion (top-1, as in lesson 3). An expert is a
  hidden layer of `expert_width` numbers with GELU; every expert feeds one shared
  classifier. No load-balancing loss is added, so the router may favour a few experts.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/4_language/exercises

Run it from the root of the course repository to build every combination of the options
and see the shape after every stage:

    uv run notebooks/4_language/exercises/designs.py

To design your own:

1. Add a stage: a method of `Opinion` whose signature says the shape it takes and the
   shape it gives, under `@jaxtyped(typechecker=beartype)`. Build its layers in
   `__init__`, only when the config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

from dataclasses import dataclass
from typing import Literal, cast

import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import (
    Attention,
    AttentionAggregator,
    Conv1D,
    Dense,
    MaskedMeanAggregator,
    Projection,
    SparseMoE,
)
from vectormesh.design import Design, option
from vectormesh.types import Padded


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    width: int = 64  # numbers per chunk after the projection
    ends_k: int = 2  # chunks from each end of an opinion that `ends` keeps
    projection: Literal["learned", "random", "first", "best", "hash"] = "learned"
    heads: int = 4  # heads of the attention over chunks; `width` must divide by it
    window: int = 0  # attention: a chunk sees the chunks at most this far away; 0: all
    aggregate: Literal["mean", "weighted"] = "mean"
    dropout: float = 0.0  # in the hidden layer of `dense`
    chunk_dropout: float = 0.0  # on every chunk vector, right after the projection
    conv_kernel: int = 3  # neighbouring chunks one conv reads; odd
    conv_stride: int = 1  # of the second conv of a block: 1 or 2
    conv_depth: int = 1  # blocks of Conv1D -> GELU -> Conv1D, each with a skip
    n_experts: int = 4  # experts behind the router of `moe`
    expert_width: int = 32  # numbers out of each expert of `moe`
    conv: bool = False
    moe: bool = False
    attention: bool = False
    regex: bool = False
    dense: bool = False
    dense_depth: int = 1  # hidden layers of `dense`, each Linear -> GELU
    dense_skip: bool = False  # x + layer(LayerNorm(x)) around every hidden layer
    ends: bool = False
    middle: bool = False
    middle_k: int = 6  # chunks around the middle of an opinion that `middle` keeps
    neighbours: bool = False
    k: int = 5  # training opinions that vote with `neighbours`
    # where `neighbours` compares: "full", all 1024 numbers of the cards (2 x n_train x
    # 1024 FLOPs); "squeezed", the `width` numbers the projection makes of them
    vote_space: Literal["full", "squeezed"] = "full"
    handicap: float = 0.0  # subtracted, while training, from the scores of FOCUS_AREAS


# The issue areas the handicap pushes, as lex_glue numbers them: the weakest ones with
# enough data to learn from (area 13 has one training opinion).
FOCUS_AREAS = (4, 6, 9, 10)


class RandomProjection(nn.Module):
    """A fixed random projection, `dim` -> `width`: a matrix drawn once from N(0, 1/width)
    with seed `seed`, kept as a buffer, so it never trains and counts no parameters."""

    weight: Tensor

    def __init__(self, dim: int, width: int, seed: int = 0) -> None:
        super().__init__()
        draw = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "weight", torch.randn(dim, width, generator=draw) / width**0.5
        )

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight


class Truncation(nn.Module):
    """The first `width` numbers of every vector, the rest dropped: no parameters."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        return x[..., : self.width]


class Selection(nn.Module):
    """The `width` numbers of every vector that differ most between the areas, chosen
    once by `choose` from the training opinions; until then the first `width`."""

    keep: Tensor

    def __init__(self, dim: int, width: int) -> None:
        super().__init__()
        self.register_buffer("keep", torch.arange(width))

    def choose(self, cards: Tensor, labels: Tensor) -> None:
        """Keep the numbers with the highest F (between-area over within-area variance)
        on the training cards, in their order in the vector."""
        f = f_scores(cards.float(), labels.long())
        self.keep = f.topk(len(self.keep)).indices.sort().values.to(self.keep.device)

    def forward(self, x: Tensor) -> Tensor:
        return x.index_select(-1, self.keep)


class Hashing(nn.Module):
    """Feature hashing, `dim` -> `width`: number i of a vector goes, times a fixed random
    sign, into bucket `bucket[i]`; a bucket is the sum of what landed in it. Drawn once
    with seed `seed`, kept as buffers, so it never trains and counts no parameters."""

    bucket: Tensor
    sign: Tensor

    def __init__(self, dim: int, width: int, seed: int = 0) -> None:
        super().__init__()
        draw = torch.Generator().manual_seed(seed)
        self.width = width
        self.register_buffer("bucket", torch.randint(width, (dim,), generator=draw))
        self.register_buffer(
            "sign", torch.randint(2, (dim,), generator=draw).float() * 2 - 1
        )

    def forward(self, x: Tensor) -> Tensor:
        out = x.new_zeros(*x.shape[:-1], self.width)
        return out.index_add(-1, self.bucket, x * self.sign)


def f_scores(cards: Tensor, labels: Tensor) -> Tensor:
    """The one-way ANOVA F of every column of `cards` over the groups of `labels`."""
    groups = labels.unique()
    mean = cards.mean(0)
    between = cards.new_zeros(cards.shape[1])
    within = cards.new_zeros(cards.shape[1])
    for g in groups:
        rows = cards[labels == g]
        between += len(rows) * (rows.mean(0) - mean) ** 2
        within += ((rows - rows.mean(0)) ** 2).sum(0)
    k, n = len(groups), len(cards)
    return (between / max(k - 1, 1)) / (within / max(n - k, 1)).clamp(min=1e-12)


class Opinion(nn.Module):
    """An opinion's two streams in, a score per issue area out. Each stage is a method
    whose signature states the shape it takes and the shape it gives, in the widths this
    model was built with, and `@jaxtyped` checks that statement on every call."""

    mixing: Attention
    hidden_layer: Dense
    deeper: nn.ModuleList
    hidden_norms: nn.ModuleList
    experts: SparseMoE
    first_convs: nn.ModuleList
    second_convs: nn.ModuleList
    skip_convs: nn.ModuleList
    index_cards: Tensor  # buffers of `neighbours` and `handicap`
    index_labels: Tensor
    focus: Tensor

    def __init__(
        self, config: Config, dim: int, n_patterns: int, n_classes: int
    ) -> None:
        super().__init__()
        if config.width < 1:
            raise ValueError(
                "Opinion: width must be at least 1; the masked mean with one linear "
                "layer and no projection is the baseline, which study.py measures by "
                "itself"
            )
        if config.k < 1:
            raise ValueError(f"Opinion: k {config.k} must be at least 1")
        if config.window < 0:
            raise ValueError(f"Opinion: window {config.window} must be 0 (all) or more")
        if config.attention and config.width % config.heads:
            raise ValueError(
                f"Opinion: width {config.width} does not split over {config.heads} "
                "heads; pick a width that divides by heads"
            )
        self.config = config
        self.dim, self.n_patterns, self.n_classes = dim, n_patterns, n_classes
        self.width = config.width
        if config.ends and config.ends_k < 1:
            raise ValueError(
                f"Opinion: ends_k {config.ends_k} must be at least 1 chunk from each end"
            )
        if config.projection not in ("learned", "random", "first", "best", "hash"):
            raise ValueError(
                "Opinion: projection is learned, random, first, best or hash, not "
                f"{config.projection!r}"
            )
        if config.middle and config.middle_k < 1:
            raise ValueError(
                f"Opinion: middle_k {config.middle_k} must keep at least 1 chunk"
            )
        if config.projection in ("first", "best") and config.width > dim:
            raise ValueError(
                f"Opinion: width {config.width} is more than the {dim} numbers"
            )
        self.projection = {
            "learned": lambda: Projection(dim, config.width),
            "random": lambda: RandomProjection(dim, config.width),
            "first": lambda: Truncation(config.width),
            "best": lambda: Selection(dim, config.width),
            "hash": lambda: Hashing(dim, config.width),
        }[config.projection]()
        self.chunk_drop = nn.Dropout(config.chunk_dropout)
        if config.conv:
            if config.conv_kernel % 2 == 0 or config.conv_stride not in (1, 2):
                raise ValueError(
                    f"Opinion: conv_kernel {config.conv_kernel} must be odd (a middle "
                    f"chunk) and conv_stride {config.conv_stride} 1 or 2"
                )
            k, w, s = config.conv_kernel, config.width, config.conv_stride
            # a block: Conv1D (stride 1) -> GELU -> Conv1D (stride `conv_stride`)
            self.first_convs = nn.ModuleList(
                Conv1D(w, w, k, padding=k // 2) for _ in range(config.conv_depth)
            )
            self.second_convs = nn.ModuleList(
                Conv1D(w, w, k, stride=s, padding=k // 2)
                for _ in range(config.conv_depth)
            )
            if s > 1:
                # the skip takes the block's input to the shape of its output
                self.skip_convs = nn.ModuleList(
                    Conv1D(w, w, 1, stride=s) for _ in range(config.conv_depth)
                )
            self.gelu = nn.GELU()
        # an optional stage's layers exist only in the subgraph that uses them, so
        # n_params counts what the trial trained
        if config.attention:
            self.mixing = Attention(config.width, num_heads=config.heads, dropout=0.1)
        self.pooling = (
            AttentionAggregator(config.width)
            if config.aggregate == "weighted"
            else MaskedMeanAggregator()
        )
        self.mean = MaskedMeanAggregator()
        self.d_mixed = config.width + (n_patterns if config.regex else 0)
        self.d_fused = self.d_mixed + (n_classes if config.neighbours else 0)
        # the index of `neighbours`: filled by `remember`, kept out of the state dict
        self.register_buffer("index_cards", torch.zeros(0, dim), persistent=False)
        self.register_buffer(
            "index_labels", torch.zeros(0, dtype=torch.long), persistent=False
        )
        focus = torch.zeros(n_classes)
        focus[[area - 1 for area in FOCUS_AREAS if area <= n_classes]] = config.handicap
        self.register_buffer("focus", focus, persistent=False)
        if config.dense:
            if config.dense_depth < 1:
                raise ValueError(
                    f"Opinion: dense_depth {config.dense_depth} must be at least 1"
                )
            self.hidden_layer = Dense(
                self.d_fused,
                config.width,
                dropout=config.dropout,
                norm="none",
                activation="gelu",
            )
            self.deeper = nn.ModuleList(
                Dense(config.width, config.width, dropout=config.dropout)
                for _ in range(config.dense_depth - 1)
            )
            if config.dense_skip:
                first_skips = self.d_fused == config.width
                self.hidden_norms = nn.ModuleList(
                    nn.LayerNorm(config.width)
                    for _ in range(config.dense_depth - 1 + first_skips)
                )
        # the experts read what comes before them: the hidden layer's output with
        # `dense`, otherwise the fused features
        self.d_moe = config.width if config.dense else self.d_fused
        if config.moe:
            self.experts = SparseMoE(
                [
                    Dense(self.d_moe, config.expert_width)
                    for _ in range(config.n_experts)
                ],
                self.d_moe,
                config.expert_width,
                k=1,
            )
        self.d_head = (
            config.expert_width
            if config.moe
            else config.width
            if config.dense
            else self.d_fused
        )
        self.classifier = Projection(self.d_head, n_classes)

    @option("ends")
    @jaxtyped(typechecker=beartype)
    def ends(
        self,
        chunks: Float[Tensor, "batch chunks {self.dim}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> tuple[Float[Tensor, "batch fewer {self.dim}"], Bool[Tensor, "batch fewer"]]:
        """The first and the last `ends_k` real chunks: introduction and conclusion"""
        k = self.config.ends_k
        n = mask.sum(1, keepdim=True)  # real chunks per opinion, (batch, 1)
        j = torch.arange(2 * k, device=chunks.device).unsqueeze(0)  # (1, 2k)
        first = j < k
        at = torch.where(first, j, n - 2 * k + j)  # the place of each kept chunk
        # a first chunk is kept if the opinion has it; a last one if it is no first one
        keep = torch.where(first, j < n, at >= k) & (at >= 0)
        at = at.clamp(0, chunks.shape[1] - 1)
        picked = chunks.gather(1, at.unsqueeze(-1).expand(-1, -1, chunks.shape[2]))
        return picked * keep.unsqueeze(-1), keep

    @option("middle")
    @jaxtyped(typechecker=beartype)
    def middle(
        self,
        chunks: Float[Tensor, "batch chunks {self.dim}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> tuple[Float[Tensor, "batch fewer {self.dim}"], Bool[Tensor, "batch fewer"]]:
        """The `middle_k` real chunks around the middle of every opinion"""
        k = min(self.config.middle_k, chunks.shape[1])
        n = mask.sum(1, keepdim=True)  # real chunks per opinion, (batch, 1)
        start = ((n - k) // 2).clamp(min=0)
        at = start + torch.arange(k, device=chunks.device).unsqueeze(0)  # (batch, k)
        keep = at < n
        at = at.clamp(0, chunks.shape[1] - 1)
        picked = chunks.gather(1, at.unsqueeze(-1).expand(-1, -1, chunks.shape[2]))
        return picked * keep.unsqueeze(-1), keep

    @jaxtyped(typechecker=beartype)
    def project(
        self, chunks: Float[Tensor, "batch chunks {self.dim}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        return self.projection(chunks)

    @jaxtyped(typechecker=beartype)
    def drop(
        self, chunks: Float[Tensor, "batch chunks {self.width}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        """Dropout: zeroes a `chunk_dropout` share of every chunk's numbers in training"""
        return self.chunk_drop(chunks)

    @option("conv")
    @jaxtyped(typechecker=beartype)
    def convolve(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> tuple[Float[Tensor, "batch fewer {self.width}"], Bool[Tensor, "batch fewer"]]:
        """`conv_depth` blocks, each Conv1D -> GELU -> Conv1D plus a skip"""
        for i in range(self.config.conv_depth):
            chunks = chunks * mask.unsqueeze(-1)  # padding reads as zero
            block = self.conv1(chunks, i)
            block = self.activate(block)
            block = self.conv2(block * mask.unsqueeze(-1), i)
            skip = self.conv_skip(chunks, i)
            block = block + skip
            chunks = block
            mask = cast(Conv1D, self.second_convs[i]).output_mask(mask)
        return chunks, mask

    @jaxtyped(typechecker=beartype)
    def conv1(
        self, chunks: Float[Tensor, "batch chunks {self.width}"], i: int
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        """Conv1D, stride 1: keeps the number of chunks"""
        return self.first_convs[i](chunks)

    @jaxtyped(typechecker=beartype)
    def activate(
        self, chunks: Float[Tensor, "batch chunks {self.width}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        """GELU"""
        return self.gelu(chunks)

    @jaxtyped(typechecker=beartype)
    def conv2(
        self, chunks: Float[Tensor, "batch chunks {self.width}"], i: int
    ) -> Float[Tensor, "batch fewer {self.width}"]:
        """Conv1D, stride `conv_stride`: 2 halves the number of chunks"""
        return self.second_convs[i](chunks)

    @jaxtyped(typechecker=beartype)
    def conv_skip(
        self, chunks: Float[Tensor, "batch chunks {self.width}"], i: int
    ) -> Float[Tensor, "batch fewer {self.width}"]:
        """Skip: the block's input itself, or a 1 x 1 conv with stride 2"""
        return self.skip_convs[i](chunks) if self.config.conv_stride > 1 else chunks

    @option("attention")
    @jaxtyped(typechecker=beartype)
    def attend(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        if not self.config.window:
            return self.mixing(
                Padded(chunks, mask)
            ).values  # padding is never attended to
        attn = self.mixing.attn
        return attn(
            chunks, chunks, chunks, attn_mask=self.window_mask(mask), need_weights=False
        )[0]

    def window_mask(self, mask: Bool[Tensor, "batch chunks"]) -> Tensor:
        """True where a chunk may not look: further than `window` chunks away, or at
        padding. Every chunk may look at itself, so a padding chunk far from any real
        one still has something to attend to (its output is never read)."""
        n = mask.shape[1]
        at = torch.arange(n, device=mask.device)
        far = (at[:, None] - at[None, :]).abs() > self.config.window
        blocked = far[None] | ~mask[:, None, :]  # batch x query chunk x key chunk
        blocked = blocked & ~torch.eye(n, dtype=torch.bool, device=mask.device)
        return blocked.repeat_interleave(self.config.heads, dim=0)

    @jaxtyped(typechecker=beartype)
    def aggregate(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.pooling(Padded(chunks, mask))

    @option("regex")
    @jaxtyped(typechecker=beartype)
    def patterns(
        self,
        regex: Float[Tensor, "batch chunks {self.n_patterns}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.n_patterns}"]:
        return self.mean(Padded(regex, mask))  # the standardised share per pattern

    @jaxtyped(typechecker=beartype)
    def fuse(
        self,
        opinion: Float[Tensor, "batch {self.width}"],
        shares: Float[Tensor, "batch {self.n_patterns}"],
    ) -> Float[Tensor, "batch {self.d_mixed}"]:
        return torch.cat([opinion, shares], dim=-1)

    def remember(self, cards: Float[Tensor, "n {self.dim}"], labels: Tensor) -> None:
        """The index of `neighbours`: one card per training opinion and its area, squeezed
        by the projection when `vote_space` is "squeezed" (so call it after `choose`)."""
        cards = cards.float()
        if self.config.vote_space == "squeezed":
            cards = self.projection(cards.to(self.index_cards.device))
        self.index_cards = nn.functional.normalize(cards, dim=-1)
        self.index_labels = labels.long()

    @option("neighbours")
    @jaxtyped(typechecker=beartype)
    def vote(
        self,
        chunks: Float[Tensor, "batch chunks {self.dim}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        """The areas of the k nearest training opinions, closer ones weighing more"""
        if not len(self.index_cards):
            raise ValueError("Opinion: neighbours needs an index; call remember first")
        card = masked_mean(chunks, mask)
        if self.config.vote_space == "squeezed":  # the squeezers are linear: mean first
            card = self.projection(card)
        card = nn.functional.normalize(card, dim=-1)
        near = card @ self.index_cards.T  # cosine similarity to every training card
        if self.training:  # an opinion of the index never finds itself
            near = near.masked_fill(near > 0.9999, -2.0)
        top = near.topk(min(self.config.k, near.shape[1]), dim=-1)
        weight = torch.exp((top.values - 1) / 0.05)
        votes = torch.zeros(len(card), self.n_classes, device=card.device)
        votes.scatter_add_(1, self.index_labels[top.indices], weight)
        return votes / votes.sum(-1, keepdim=True)

    @jaxtyped(typechecker=beartype)
    def join(
        self,
        features: Float[Tensor, "batch {self.d_mixed}"],
        votes: Float[Tensor, "batch {self.n_classes}"],
    ) -> Float[Tensor, "batch {self.d_fused}"]:
        return torch.cat([features, votes], dim=-1)

    @option("dense")
    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.d_fused}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        """`dense_depth` hidden layers, each with a skip and a LayerNorm if `dense_skip`"""
        layers = [self.hidden_layer, *self.deeper]
        if not self.config.dense_skip:
            for layer in layers:
                features = layer(features)
            return features
        norms = iter(self.hidden_norms)
        for layer in layers:
            if features.shape[-1] == self.width:
                features = features + layer(next(norms)(features))
            else:  # the first layer changes the size: no skip around it
                features = layer(features)
        return features

    @option("moe")
    @jaxtyped(typechecker=beartype)
    def mixture(
        self, features: Float[Tensor, "batch {self.d_moe}"]
    ) -> Float[Tensor, "batch {self.d_head}"]:
        """MoE: the router runs one expert (Linear, GELU) per opinion"""
        return self.experts(features)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, features: Float[Tensor, "batch {self.d_head}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.classifier(features)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, streams: tuple[Padded, Padded]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        embed, regex = streams
        chunks, mask = embed.values, embed.mask
        if self.config.neighbours:
            votes = self.vote(chunks, mask)
        if self.config.ends:
            chunks, mask = self.ends(chunks, mask)
        if self.config.middle:
            chunks, mask = self.middle(chunks, mask)
        chunks = self.project(chunks)
        chunks = self.drop(chunks)
        if self.config.conv:
            chunks, mask = self.convolve(chunks, mask)
        if self.config.attention:
            chunks = self.attend(chunks, mask)
        features = self.aggregate(chunks, mask)
        if self.config.regex:
            features = self.fuse(features, self.patterns(regex.values, regex.mask))
        if self.config.neighbours:
            features = self.join(features, votes)
        if self.config.dense:
            features = self.hidden(features)
        if self.config.moe:
            features = self.mixture(features)
        scores = self.classify(features)
        if self.training and self.config.handicap:
            scores = scores - self.focus  # the handicap: only while training
        return scores


def masked_mean(
    chunks: Float[Tensor, "batch chunks dim"], mask: Bool[Tensor, "batch chunks"]
) -> Float[Tensor, "batch dim"]:
    """The mean of the real chunks of every opinion: its card."""
    weights = mask.unsqueeze(-1).float()
    return (chunks * weights).sum(1) / weights.sum(1).clamp(min=1)


def opinion_cards(chunks: list[Tensor]) -> Tensor:
    """One card per opinion, the mean of its chunks: the index of `neighbours`."""
    return torch.stack([c.float().mean(0) for c in chunks])


# The model and the config that switches its options, as the study reads them.
DESIGN = Design(Opinion, Config)


if __name__ == "__main__":
    # Two opinions of 5 chunks, the second with 2 chunks of padding, as the loader gives
    # them: enough to trace every shape.
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    streams = (
        Padded(torch.randn(2, 5, 1024), mask),
        Padded(torch.randn(2, 5, 58), mask),
    )
    DESIGN.show(streams, dim=1024, n_patterns=58, n_classes=13)

    # the deepest corner of the grid: 5 blocks with stride 2 and kernel 7, on 64 chunks
    deep = Config(conv=True, conv_depth=5, conv_stride=2, conv_kernel=7, attention=True)
    mask64 = torch.tensor([[True] * 64, [True] * 20 + [False] * 44])
    long = (
        Padded(torch.randn(2, 64, 1024), mask64),
        Padded(torch.randn(2, 64, 58), mask64),
    )
    model = DESIGN.build(deep, dim=1024, n_patterns=58, n_classes=13)
    print("conv_depth=5 conv_stride=2 conv_kernel=7 attention, 64 chunks")
    for step in DESIGN.trace(model, long):
        print(f"  {step.stage:<12} {step.shape}")
