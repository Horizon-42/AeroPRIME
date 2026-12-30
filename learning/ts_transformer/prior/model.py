"""The prior's network: one aircraft's rows, a causal time attention (C-Attn) with RoPE on seconds, candidate runway
tokens, and five heads drawn in the order of the columns (primitives rwy, hdg, alt, fpa, spd).

**A row's input** (`batch.RowTensors`; the thesis's input embedding) is the sum of: the projected own state, the time
since each column's word, G and the heading in force (sine, cosine); one embedding for each other column's word in force
(index 0 "none yet"); the runway in force as its candidate's token of the row, projected ("none yet": a learned vector);
and what the row reads of the airport's candidates (an attention over their tokens, `CandidatePool`). There is no
airport embedding, no row-position embedding and no time-from-row-0 input.

**Candidate tokens.** At every row each candidate becomes a vector through one network shared by every
candidate. No candidate carries its slot, and the pool is an attention whose weights sum to one over the real
candidates: the order of the candidates changes only the order of the runway scores, and their number is the
airport's own — not a sum that grows with it.

**Layers.** Pre-normed and residual (the thesis's layer equation): the time attention → a module added by a caller
(`Layer.added`, e.g. Traffic Attention; none in the prior itself) → the feed-forward. Along time a row reads the present
rows up to itself, and always itself, so no row has every key masked. The rotation of a row's query and key uses its
time in seconds (`rope_angles`): the attention reads only time differences, so a shift of every time changes no output.
The angles are computed in float64 and the times are the aircraft's own (from its row 0), so the float32 inputs lose no
row.

**RoPE base** (set at implementation): `ROPE_BASE` 10,000. With a head of 32 the frequencies run from
1 rad/s (a period of 6.3 s: a 2 s row is a third of it) to 10,000^(−15/16) rad/s (a period of approximately 35,000 s,
ten times the longest sentence with a go-around).

**Heads** (the thesis's output heads, column by column). Five columns in `COLUMNS` order. Column k's head reads the
hidden state plus the embeddings of the classes the earlier columns chose at this row (the truth in teacher forcing, the
sampled ones when the prior speaks). The runway head scores each candidate, ``q(g) · token_j / √d``, after "unchanged"
and "go-around" (`batch.RUNWAY_FIXED_CLASSES`); a padded slot is −inf. At the first predicted step "unchanged" is −inf
in every column and "go-around" in the runway column (the grammar's first step; the speaker's feasibility masks come on
top).

**Row by row** (`Prior.extend`): every layer reads a row and the rows before it only, so a speaker that adds one row a
step keeps each layer's rotated keys and values (`Past`, allocated once for every row it will hold, written in place)
and encodes only the new rows — the same arithmetic as encoding every row again (`encode` is `extend` from nothing),
to rounding of the attention's summation order.

**Copies share their front** (the cache: `prior/cache.py`). A speaker can take several copies of one line (the
continuations of a branch point). The copies are the same up to the row where they part, so their cache rows are the
same too. The cache holds those rows once, as a front (`Front`). Each line holds only its own rows after the front.
`Past.together` chooses the length of the front so that the cache holds the fewest rows. A line reads its front in one
of two ways (`Past.attend`): `COPIED` copies the front back to the line, one layer at a time; the tensors are the same
as for a line that holds all its rows, bit for bit. `MERGED` reads the front once for all its lines and merges it with
each line's own rows; there is no copy, but the last bits of the attention sums can differ.

Design: prior.md §2, §3, §4, §7 (D5, D16, D23, D24, D39, D41, D107).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable

import torch
from torch import nn

from vocabulary.words import COLUMNS, RUNWAY, Words
from ts_transformer.prior.batch import (
    IN_FORCE_WORDS, OWN_FEATURES, RUNWAY_FIXED_CLASSES, RUNWAY_GO_AROUND_CLASS, RUNWAY_UNCHANGED_CLASS, RowTensors,
    variant_features,
)
from ts_transformer.prior.cache import CACHE_STEP_ROWS, Past

#: The columns after the runway, whose words are classes of the vocabulary spec (`Words.class_counts`).
WORD_COLUMNS = COLUMNS[1:]
ROPE_BASE = 10_000.0


@dataclass(frozen=True)
class PriorConfig:
    """The shape of the network.

    ``word_values``: the number of classes in each of `WORD_COLUMNS`, "unchanged" not counted. It comes from the
    vocabulary spec (`from_words`). It is never a constant of the prior.

    ``variant``: the name of the candidate feature set (chosen by cross-validation). `full` has the candidate features
    only. `constants` adds the runway constant features.
    """

    word_values: tuple[int, ...]
    variant: str
    d_model: int = 192
    layers: int = 4
    heads: int = 6
    feedforward: int = 768
    dropout: float = 0.1
    rope_base: float = ROPE_BASE

    def __post_init__(self) -> None:
        variant_features(self.variant)
        if len(self.word_values) != len(WORD_COLUMNS) or min(self.word_values) < 1:
            raise ValueError(f"word_values {self.word_values}: one positive count for each of {WORD_COLUMNS}")
        if self.d_model % self.heads or (self.d_model // self.heads) % 2:
            raise ValueError(f"d_model {self.d_model} is not {self.heads} heads of an even width (RoPE rotates pairs)")

    @classmethod
    def from_words(cls, words: Words, variant: str, **shape: Any) -> PriorConfig:
        counts = words.class_counts()
        return cls(tuple(counts[name] for name in WORD_COLUMNS), variant, **shape)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "word_values": list(self.word_values)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PriorConfig:
        expected = {item.name for item in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"not a prior config: missing {sorted(expected - set(data))}, "
                             f"unexpected {sorted(set(data) - expected)}")
        return cls(**{**data, "word_values": tuple(data["word_values"])})


def rope_angles(time_s: torch.Tensor, head: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The RoPE rotation angles for the times ``time_s`` ``[..., T]`` (seconds): ``(cos, sin)``, each
    ``[..., T, head / 2]``.

    Pair i of a head turns at the frequency ``base ** (-i / (head / 2))`` rad/s. The angles are computed in float64
    and returned in the dtype of ``time_s``.

    Thesis eq:c-attn (Eq. 4.8): the angles of the rotation R_t at t = t_i, the time of step i in seconds;
    θ_i = 10000^(−2i/d_k) as in the RoPE section of chapter 3."""
    half = head // 2
    frequency = base ** (-torch.arange(half, dtype=torch.float64, device=time_s.device) / half)
    angle = time_s.double()[..., None] * frequency # [..., None]， add 1 dim to match frequency
    return angle.cos().to(time_s.dtype), angle.sin().to(time_s.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` ``[..., T, head]`` by the angles ``cos`` and ``sin`` of `rope_angles`.

    Element i of the first half of the head and element i of the second half make one pair. Each pair turns by its
    own angle.

    Thesis eq:c-attn (Eq. 4.8): x R_t^T, with R_t of the RoPE section of chapter 3 (rotate-half):
        R_t = [[C_t, −S_t], [S_t, C_t]],   C_t = diag(cos tθ_i),   S_t = diag(sin tθ_i)
    so the first half becomes first·cos − second·sin and the second half first·sin + second·cos."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)


class Layer(nn.Module):
    """One transformer layer. It is pre-normed and residual, and has three steps:

    1. The time attention over the rows of the line, with RoPE on the time in seconds (thesis: C-Attn).
    2. The added module, if a caller set one (`added`). The prior itself sets none.
    3. The feed-forward network.
    """

    def __init__(self, d: int, heads: int, feedforward: int, dropout: float, rope_base: float) -> None:
        super().__init__()
        self.heads, self.rope_base, self.attention_dropout = heads, rope_base, dropout
        self.time_norm = nn.LayerNorm(d)
        self.time_qkv = nn.Linear(d, 3 * d)
        self.time_out = nn.Linear(d, d)
        self.feedforward_norm = nn.LayerNorm(d)
        self.feedforward = nn.Sequential(nn.Linear(d, feedforward), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(feedforward, d))
        self.dropout = nn.Dropout(dropout)
        #: A module that a caller adds, or None. ``added(x, extra)`` gives ``[B, R, d]``, which is added to ``x`` after
        #: the time attention. ``extra`` is what the caller passed to `Prior.encode` or `Prior.extend`.
        self.added: nn.Module | None = None

    def extend(self, x: torch.Tensor, time_s: torch.Tensor, present: torch.Tensor, past: Past, extra: Any
               ) -> tuple[torch.Tensor, Past]:
        """Run the layer on R new rows of each of B lines.

        The new rows come after the rows already in ``past``. Their keys and values are written into ``past`` in place.

        x:       [B, R, d] the new rows (d is the width of the model).
        time_s:  [B, R] the time of each new row, in seconds.
        present: [B, R] bool. True: a real row of the line. False: padding (a shorter line is filled up to R) or an
                 aircraft that is absent at this time. A row that is not present is stored, but no later row reads it.
        past:    the cache of this layer.
        extra:   passed to the added module, if there is one.

        Returns the output rows [B, R, d] and the past that holds the new rows.

        Thesis eq:layer (Eq. 4.5) for one layer l, each sublayer pre-normed:
            h̃_i = h_i + C-Attn(h_≤i)        eq:c-attn (Eq. 4.8)
            ĥ_i = h̃_i + T-Attn(h̃_i, N_i)   eq:t-attn (Eq. 4.9), the added module (none in the prior itself)
            h_i' = ĥ_i + FFN(LN(ĥ_i))"""
        batch, rows, d = x.shape
        head = d // self.heads
        start, end = past.rows - past.start, past.rows - past.start + rows       # the new rows' indexes in a line's own rows (after the front)
        room = past.keys.shape[2]
        if end > room:                               # a line longer than its room: grown by steps
            past = past.grown(room + CACHE_STEP_ROWS * math.ceil((end - room) / CACHE_STEP_ROWS))
        # eq:c-attn (Eq. 4.8): y_j = LN(h_j)
        y = self.time_norm(x)
        # y W_Q^h, y W_K^h, y W_V^h for every head h
        q, k, v = self.time_qkv(y).reshape(batch, rows, 3, self.heads, head).permute(2, 0, 3, 1, 4)
        # q_i^h = y_i W_Q^h R_(t_i)^T and k_j^h = y_j W_K^h R_(t_j)^T; v is not rotated
        cos, sin = rope_angles(time_s, head, self.rope_base)
        cos, sin = cos[:, None], sin[:, None]
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        # save k v cache
        past.keys[:, :, start:end], past.values[:, :, start:end] = k, v
        past.present[:, start:end] = present
        past = past._replace(rows=past.rows + rows)
        # Σ_(j ∈ J_i) α_ij^h v_j^h for each head: softmax over J_i = {i} ∪ {j < i, present} (`Past.attend`)
        y = past.attend(q, self.attention_dropout if self.training else 0.0)
        # h̃_i = h_i + Concat_h(...) W_O
        x = x + self.dropout(self.time_out(y.transpose(1, 2).reshape(batch, rows, d)))
        # ĥ_i = h̃_i + T-Attn(h̃_i, N_i), eq:t-attn (Eq. 4.9)
        if self.added is not None:
            x = x + self.added(x, extra)
        # h_i' = ĥ_i + FFN(LN(ĥ_i))
        return x + self.dropout(self.feedforward(self.feedforward_norm(x))), past


class CandidatePool(nn.Module):
    """What a row reads of the airport's candidate tokens: one attention, its query the row, over the real candidates.
    Thesis: AttnPool (design symbols.md)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.query, self.key, self.value, self.out = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``x`` [B, R, d], ``tokens`` [B, R, K, d], ``valid`` [B, K] → [B, R, d].

        Thesis eq:embed (Eq. 4.7), the term AttnPool(x_i, {z_i^k}): one head, query x_i, keys and values the candidate
        tokens z_i^k, softmax over the K real candidates only."""
        # score_k = (x_i W_Q) · (z_i^k W_K) / √d
        scores = torch.einsum("brd,brkd->brk", self.query(x), self.key(tokens)) / math.sqrt(x.shape[-1])
        weights = torch.softmax(scores.masked_fill(~valid[:, None, :], float("-inf")), dim=-1)
        # (Σ_k weight_k · z_i^k W_V) W_O
        return self.out(torch.einsum("brk,brkd->brd", weights, self.value(tokens)))


class Prior(nn.Module):
    """The prior. It reads the rows of one aircraft and, at each row, says one word in each of the five columns of
    `COLUMNS` (runway, heading, altitude, angle, speed). A word is a class: 0 is "unchanged". In the runway column
    1 is "go-around" and 2 + k is candidate k. In the other columns 1 + k is word k.

    The steps are:

    1. `_inputs` makes one vector of each row: the own state, the words in force, the runway in force, and what the
       row reads of the airport's candidate runways.
    2. The layers run a causal time attention over the rows of the aircraft.
    3. `logits` has one head for each column, in the order of `COLUMNS`. A head reads the hidden state of the row and
       the classes that the earlier columns chose at this row.

    **In training** the whole sentence is run at once, with the true words as input to the heads (teacher forcing).
    `train.py` calls ``model(rows)``, which is `forward`:

        forward → encode → extend (with `no_past`) → _inputs, then the layers
                → logits → for each column: column_logits, then after_choice with the true class

    **When speaking** (`Speaker`) the rows come one at a time and a cache holds the rows before. The speaker calls:

        no_past                          once, an empty cache
        extend(observed rows, cache)     the rows before the first predicted step; only the cache is kept
        for each predicted row:
            extend(row, cache)           h, tokens and the new cache
            for each column:
                column_logits            the speaker masks them and draws a class
                after_choice             the drawn class goes into g for the next column
    """

    def __init__(self, config: PriorConfig) -> None:
        """Build the input projections, the candidate network, the layers and one head for each column."""
        super().__init__()
        self.config = config
        d = config.d_model
        # Thesis names (design symbols.md): state is W_cont, in_force E_q, candidate the MLP of the runway tokens z,
        # pool AttnPool, runway_in_force W_r, no_runway r_0, heads Head_q; runway_fixed / runway_query give the runway
        # logits η_fix / η_cand.
        self.state = nn.Linear(len(OWN_FEATURES) + len(COLUMNS) + 1 + 2, d)
        self.in_force = nn.ModuleDict({name: nn.Embedding(1 + config.word_values[WORD_COLUMNS.index(name)], d)
                                       for name in IN_FORCE_WORDS})
        self.candidate = nn.Sequential(nn.Linear(len(variant_features(config.variant)), d), nn.GELU(),
                                       nn.Linear(d, d))
        self.pool = CandidatePool(d)
        self.runway_in_force = nn.Linear(d, d)
        self.no_runway = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Layer(d, config.heads, config.feedforward, config.dropout, config.rope_base)
                                    for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({name: nn.Linear(d, 1 + count)
                                    for name, count in zip(WORD_COLUMNS, config.word_values)})
        self.runway_fixed = nn.Linear(d, RUNWAY_FIXED_CLASSES)
        self.runway_query = nn.Linear(d, d, bias=False)
        # what a column chose at this row, for the heads after it
        self.chosen = nn.ModuleDict({name: nn.Embedding(1 + count, d)
                                     for name, count in zip(WORD_COLUMNS, config.word_values)})
        self.runway_chosen = nn.Linear(d, d)
        self.runway_fixed_chosen = nn.Embedding(RUNWAY_FIXED_CLASSES, d)

    # ---- the rows
    def encode(self, rows: RowTensors, extra: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run all rows at once. This is `extend` with an empty past. Called by `forward`.

        Returns h [B, R, d], the hidden state of each row, and tokens [B, R, K, d], the vector of each of the K
        candidate runways at each row."""
        h, tokens, _ = self.extend(rows, self.no_past(rows.present.shape[0], rows.present.shape[1]), extra)
        return h, tokens

    def no_past(self, batch: int, capacity: int) -> list[Past]:
        """The empty cache: one `Past` for each layer, with room for ``capacity`` rows. Called by `encode` and by the
        speaker, once."""
        head = self.config.d_model // self.config.heads
        return [Past.nothing(batch, self.config.heads, head, capacity, self.no_runway) for _ in self.layers]

    def extend(self, rows: RowTensors, past: list[Past], extra: Any = None
               ) -> tuple[torch.Tensor, torch.Tensor, list[Past]]:
        """Run the layers on new rows and add them to the cache. Called by `encode` (all rows) and by the speaker (one
        row at a time).

        The new rows come after the rows in ``past`` (`no_past` before the first).

        Returns h [B, R, d], tokens [B, R, K, d] (as `encode`) and the new list of `Past`, one for each layer."""
        x, tokens = self._inputs(rows)
        after = []
        for layer, before in zip(self.layers, past):
            x, kept = layer.extend(x, rows.time_s, rows.present, before, extra)
            after.append(kept)
        return self.norm(x), tokens, after

    def _inputs(self, rows: RowTensors) -> tuple[torch.Tensor, torch.Tensor]:
        """Make the input vector of each row, and the candidate tokens. Called by `extend`.

        The vector of a row is the sum of:
        - the own state: the own features, the time since the word of each column, the go-around flag, and the
          heading in force as sine and cosine;
        - an embedding for each word in force (altitude, angle, speed; 0 is "none yet");
        - the token of the runway in force, projected (the learned vector `no_runway` when there is none yet);
        - what the row reads of the candidate tokens (`CandidatePool`).

        Thesis eq:embed (Eq. 4.7), Section "Input Embedding":
            h_i⁽⁰⁾ = x_i + AttnPool(x_i, {z_i^k})
            x_i    = W_cont [κ_i; a_i; g_i; sin ψ̄_i; cos ψ̄_i] + Σ_q E_q[ū_i^q] + r_i,   q ∈ {alt, fpa, spd}
            r_i    = W_r z_i^(ū_i^rwy) if a runway is in force, else r_0
            z_i^k  = MLP(c_i^k)"""
        # z_i^k = MLP(c_i^k); padded candidate slots are zeroed
        tokens = self.candidate(rows.candidates) * rows.valid[:, None, :, None]
        # W_cont [κ_i; a_i; g_i; sin ψ̄_i; cos ψ̄_i]  (own = κ_i, since = a_i, go_around = g_i)
        x = self.state(torch.cat((rows.own, rows.since, rows.go_around[..., None].to(rows.own.dtype),
                                  rows.heading_in_force), dim=-1))
        # + Σ_q E_q[ū_i^q]; index 0 of each table is "none yet", so level w is row w + 1
        for k, name in enumerate(IN_FORCE_WORDS):
            x = x + self.in_force[name](rows.words_in_force[..., k] + 1)
        # + r_i: W_r z_i^(ū_i^rwy) (runway_in_force) or the learned r_0 (no_runway)
        said = rows.runway_in_force >= 0
        x = x + torch.where(said[..., None], self.runway_in_force(self._token(tokens, rows.runway_in_force)),
                            self.no_runway)
        # h_i⁽⁰⁾ = x_i + AttnPool(x_i, {z_i^k})
        return x + self.pool(x, tokens, rows.valid), tokens

    @staticmethod
    def _token(tokens: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Pick the token of one candidate at each row. Called by `_inputs` and `after_choice`.

        Returns [B, R, d]: the token of the candidate ``candidate`` [B, R] at each row, from ``tokens`` [B, R, K, d].
        A negative index reads slot 0; the caller replaces that value."""
        index = candidate.clamp(min=0)[..., None, None].expand(*candidate.shape, 1, tokens.shape[-1])
        return tokens.gather(2, index)[..., 0, :]

    # ---- the heads
    def column_logits(self, column: int, g: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor,
                      first: torch.Tensor) -> torch.Tensor:
        """The scores of the classes of one column, at every row. Called by `logits` and, one row at a time, by the
        speaker.

        Returns the logits [B, R, classes] of column ``column`` (an index into `COLUMNS`). The scores are not yet
        probabilities; the loss or the speaker applies the softmax, and the speaker masks first.

        g [B, R, d]: what this head reads. It starts as the hidden state of the row and gets the embedding of the class
        chosen in each earlier column added to it (`after_choice`), so the head of a column knows what the columns
        before it said at the same row.
        tokens [B, R, K, d]: the vector of each of the K candidate runways at each row.
        valid [B, K] bool: which of the K slots hold a real candidate (a batch pads to the largest airport).
        first [B, R] bool: the first predicted step of the sentence. There "unchanged" is blocked in every column
        (the score is −inf), and "go-around" in the runway column.

        The classes of the runway column are: 0 "unchanged", 1 "go-around", 2 + k candidate k. The first two come from
        a linear head of g. The score of a candidate is q(g) · token_k / √d, with one query map q and the same token
        network for every candidate. So the head has no weight of its own for a runway, and it scores any number of
        candidates (a padded slot gets −inf).
        The other columns have one linear head each: class 0 is "unchanged", class 1 + k is word k of the column."""
        if column == RUNWAY:
            scores = torch.einsum("brd,brkd->brk", self.runway_query(g), tokens) / math.sqrt(g.shape[-1])
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            logit = torch.cat((self.runway_fixed(g), scores), dim=-1)
            blocked = (RUNWAY_UNCHANGED_CLASS, RUNWAY_GO_AROUND_CLASS)
        else:
            logit = self.heads[COLUMNS[column]](g)
            blocked = (0,)
        # the classes that the first predicted step may not say, as a mask over the class axis: they are the first
        # classes of the column (RUNWAY_UNCHANGED_CLASS, RUNWAY_GO_AROUND_CLASS = 0, 1), so a slice sets them
        # (an index from a list copies it to the device and waits for it)
        at_first = torch.zeros(logit.shape[-1], dtype=torch.bool, device=g.device)
        at_first[:len(blocked)] = True
        return logit.masked_fill(first[..., None] & at_first, float("-inf"))

    def after_choice(self, column: int, g: torch.Tensor, chosen: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Put the class chosen in one column into the state for the columns after it. Called by `logits` (true
        class) and by the speaker (drawn class).

        Returns ``g`` plus the embedding of the class ``chosen`` [B, R] in column ``column``. The sum is made at the
        same row only: the choice reaches the later columns of this row and no other row.

        Each column has its own embedding of its classes (`self.chosen`), learned. The runway column differs: a
        candidate class (2 + k) has no table entry of its own, because the classes are the candidates of this airport.
        Its embedding is the token of candidate k, projected by `runway_chosen`. So the choice is described by the
        runway itself and the same weights serve every runway. "Unchanged" and "go-around" (classes 0 and 1) come from
        the small table `runway_fixed_chosen`."""
        if column == RUNWAY:
            candidate = chosen - RUNWAY_FIXED_CLASSES      # k for a candidate class, negative for classes 0 and 1
            # clamp: a candidate class must still be a valid index; torch.where discards that value
            fixed = self.runway_fixed_chosen(chosen.clamp(max=RUNWAY_FIXED_CLASSES - 1))
            # for classes 0 and 1 `_token` reads slot 0; torch.where discards that value too
            said = self.runway_chosen(self._token(tokens, candidate))
            return g + torch.where((candidate >= 0)[..., None], said, fixed)
        return g + self.chosen[COLUMNS[column]](chosen)

    def logits(self, h: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor, chosen: torch.Tensor,
               first: torch.Tensor) -> list[torch.Tensor]:
        """Run the five heads in order. Called by `forward`.

        Returns the logits of the five columns, each [B, R, classes].

        A head reads the hidden state ``h`` plus the classes in ``chosen`` [B, R, 5] of the columns before it."""
        out, g = [], h
        for column in range(len(COLUMNS)):
            out.append(self.column_logits(column, g, tokens, valid, first))
            g = self.after_choice(column, g, chosen[..., column], tokens)
        return out

    def forward(self, rows: RowTensors, extra: Any = None) -> list[torch.Tensor]:
        """Training: encode the rows and give the logits of the five columns. Each head reads the true classes
        (``rows.targets``) of the columns before it (teacher forcing)."""
        h, tokens = self.encode(rows, extra)
        return self.logits(h, tokens, rows.valid, rows.targets, rows.first)

    # ---- modules added by a caller
    def add_at_each_layer(self, make: Callable[[int], nn.Module]) -> None:
        """Give each layer i the module ``make(i)`` (`Layer.added`). A layer that has one already is refused."""
        for i, layer in enumerate(self.layers):
            if layer.added is not None:
                raise ValueError(f"layer {i} has an added module already")
            layer.added = make(i)


def require_eval(model: nn.Module, who: str) -> None:
    """Refuse ``model`` when any of its modules is in training mode: the speaker speaks with dropout off, and the
    log-probability under its records is that of the policy that spoke only with dropout off (an added module in
    training mode inside an eval model is refused too). ``who``: the caller, named in the refusal."""
    training = [name or "the model" for name, module in model.named_modules() if module.training]
    if training:
        raise ValueError(f"{who}: the prior's modules {training[:3]}{' …' if len(training) > 3 else ''} are in training "
                         f"mode (dropout on); {who} reads the model in eval mode (D107)")
