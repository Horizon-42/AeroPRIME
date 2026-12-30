"""The loss of the post-training: one update and one training pass.

    loss = the clipped-ratio surrogate (ε = `CLIP`) on the words drawn, with the advantage of each row
         + `KL_WEIGHT` × the KL term, the pull to the base model (the KL on the sampled words, under the feasibility
           masks they were drawn under)
         + `DATA_WEIGHT` × the teacher-forced data term (single-aircraft samples of the labelled instruction sequences
           in the base model's selection ``landed``)

The first two terms are the thesis's GRPO loss (its ratio, its two terms and their sum). A caller may give the data
term another weight (``data_weight``; the multi-aircraft post-training's `MultiSettings.data_weight`); `DATA_WEIGHT` is
the default. At weight 0 the term is read without a gradient: its value stays in the pass's record. Stage D has no data
term (the user, 2026-11-17: its updates carry no data, `update_step`'s ``data`` None). A caller may give
the KL term another weight too (``kl_weight``; `MultiSettings.kl_weight`, D297); `KL_WEIGHT` is the default.

**The words drawn** are scored under the speaker's records of the permitted words
(`prior.train.masked_log_probability`): the masked distribution that the speaker drew from, with the traffic module's
input. A word that a record blocks has no probability.

**The ratio** of a word is its probability under the model over its probability under the model that drew it: a frozen
copy of the model at the start of the pass (`PassStart`), every sample of a pass drawn by it (one pass over the samples
of a round). At the parameters that drew it the ratio is 1, within float tolerance. Per word (each column of each row
is one word, the value of one primitive): ``−min(r·A, clip(r, 1 − ε, 1 + ε)·A)``, A the advantage of its row.

**The pull to the base** (the KL term) is the base's log-probability b and the model's p of each word drawn, under the
same records: per word ``exp(b − p) − (b − p) − 1`` (≥ 0, an estimate of the KL from the samples). The base has no
traffic module.

**Which words count.** A sample's rows carry an advantage and a mark of the rows it applies to (``counted``: the rows
from the group's first predicted step on). The surrogate and the pull read the counted rows only; a batch's sum over
its counted words is divided by its counted rows, so every counted row weighs the same (a short run weighs no more for
each of its words than a long one).

**Dropout**: off in the ratio and the pull — the words are scored in eval mode, the distribution they were drawn from —
and on in the data term (training mode).

**One update in pieces** (`update_step`): an update's samples are given as memory pieces (a group each); each piece's
surrogate and pull are summed over its counted words and divided by the counted rows of the WHOLE update, and its
backward taken at once, so the gradient is the whole update's (to float rounding: the sums are added in another order)
while the memory is a piece's, whatever the longest group of the round. The data term is one piece (its dropout would
draw other masks if cut). Of window samples, a piece is one window (`Samples.pieces`: a group of whole windows does not
fit the GPU), or a few windows (the multi-aircraft post-training's ``windows_per_piece``).

**Gradient-norm clipping** (`passes`' ``clip_norm``): each update's gradient, over the optimizer's parameters, is
scaled to that norm where its norm is above it, before the optimizer's step (`torch.nn.utils.clip_grads_with_norm_`,
as `torch.nn.utils.clip_grad_norm_`). Every update's norm before the clip is kept (`LossParts.grad_norm`), clipped or
not; with ``clip_norm`` None no gradient is touched.

**The dual clip** (Ye et al. 2020; `update_step`'s ``dual_clip`` c > 1): of a word of a negative advantage, the loss is
at most −c·A: ``min(−min(r·A, clip(r, 1 − ε, 1 + ε)·A), −c·A)`` where A < 0. A word whose ratio is above c then adds a
constant and no gradient (without it, its loss r·|A| and its gradient grow with r, unbounded); every other word keeps
its loss. With ``dual_clip`` None no word is touched. The thesis's GRPO loss does not show this clip.

**An update's extreme words** (`Extremes`, `update_step`; where a large gradient comes from): over its counted words,
the largest ratio, the largest weight of a word in the surrogate's gradient (r·|A| where the word's gradient flows; 0
where a clip holds it), the largest |A| of a counted row, and the words the dual clip holds. Read under no gradient;
the loss and its gradient do not change.

**Words drawn at a temperature** (D288; the multi-aircraft post-training's `MultiSettings.speak_temperature`): the
speaker may draw a round's words at a temperature T other than 1 (its records hold T). The ratio, the pull and the
model's log-probability are then read at 1, the model's own distribution, as at T = 1; each word's surrogate is weighed
by its truncated importance weight ``w = min(π_start,1 / π_start,T, IMPORTANCE_CAP)`` (no gradient), the probability of
the word under the pass start's distribution at 1 over the one it was drawn from (Yao et al. 2025, truncated importance
sampling; the clip of the ratio unchanged): ``−w·min(r·A, clip(r, 1 − ε, 1 + ε)·A)``. Words drawn at 1 have no weight
(w = 1), and their loss is the loss without it. An update's extremes count the words whose weight the cap holds.

**Passes per round** (`passes`): E passes over a round's samples, each drawn in its own order by the caller, the ratio
of every pass against the same `PassStart` (the model that drew the samples, at the round's start), the clip of the
ratio unchanged.

**Window samples** (for Joint Control Attention, `post.branches.samples`): a sample is a window, several rows of the
batch of which only one counts rows; every window counts some. The model and the model that drew read every row (each
row reads the others of its window); the base reads only the rows of the instruction sequences with counted rows (it
has no module that reads another row), the others get the model's own log-probability (no pull). Samples alone count
rows in every sequence: the base reads them all.

Design: post_training.md §2, §6, §8 (D36, D76, D107, D115, D168, D169); prior.md §7 (D96, D107); multi_control.md
(D153, D212, D219, D253, D268).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from typing import Callable, Iterable, Sequence

import torch

from ts_transformer.post.traffic_attention import Traffic
from ts_transformer.prior.batch import RowTensors
from ts_transformer.prior.model import Prior
from ts_transformer.prior.speaker import Permitted
from ts_transformer.prior.train import RecordMasks, batch_nll, log_probability_under

#: The clip ε of the ratio, the default weight of the KL term and the default weight of the data term.
#: Thesis: CLIP is ε, KL_WEIGHT is β (phase 2, D298: 0.01); the data term is not in the thesis's loss
#: (design symbols.md).
CLIP = 0.2
KL_WEIGHT = 0.04
DATA_WEIGHT = 1.0
#: The cap of a word's importance weight (module docstring, "Words drawn at a temperature"; D288: Yao et al. 2025's C).
IMPORTANCE_CAP = 2.0


@dataclass(frozen=True)
class PieceMemory:
    """The GPU memory of one piece of an update (`update_step` on it: the model's forward and backward, the frozen
    models' scores), estimated from its shape: ``fixed + per_row × B·R + per_square × B·R²`` bytes, B its samples
    and R its longest (the self-attention of a row reads every row before it: the R² part). Fitted to measured pieces
    (`campaign.memory_measure.piece_memory_fit`); `Samples.packed` reads it."""

    fixed: float
    per_row: float
    per_square: float

    def bytes(self, samples: int, length: int) -> float:
        return self.fixed + self.per_row * samples * length + self.per_square * samples * length * length


@dataclass(frozen=True)
class Samples:
    """A batch of spoken samples: their rows (``rows.targets`` the words said, ``rows.asked`` the rows said), the
    speaker's records of them, the traffic module's input, each row's advantage (``advantage`` [B, R] float) and the
    rows it applies to (``counted`` [B, R] bool, within ``rows.asked``). ``key``: the piece's place in its round's
    written groups (`campaign.round_pass.update_pairs`: the file, the group in it, the piece of the group), the same in
    every pass of the round, so its pass start's and base's scores are read once (`PassStart.scores`); None: read at
    every use."""

    rows: RowTensors
    permitted: Permitted
    traffic: Traffic
    advantage: torch.Tensor
    counted: torch.Tensor
    key: tuple[int, int, int] | None = None

    @cached_property
    def records(self) -> RecordMasks:
        """The speaker's records read on these rows once (`prior.train.RecordMasks`): the model, its pass start and the
        base score them (`piece_step`); `campaign.round_pass.prefetched` reads them ahead, beside the device's work."""
        return RecordMasks(self.rows, self.permitted)

    @cached_property
    def owners(self) -> torch.Tensor | None:
        """The samples with counted rows (`base_log_probability`), in order; None when every sample has some.
        Read once, like `records`."""
        owners = self.counted.any(dim=1)
        return None if bool(owners.all()) else torch.nonzero(owners)[:, 0]

    def to(self, device: torch.device) -> Samples:
        """These samples on ``device``, with the records and owners already read (`records`, `owners`) carried over:
        an update is drawn ahead on the CPU (`campaign.round_pass.prefetched`) and each piece moved to the device just
        before its step (`update_step`), so the device holds one piece's inputs at a time."""
        traffic = self.traffic
        moved = Samples(RowTensors(*(tensor.to(device) for tensor in self.rows)), self.permitted,
                        Traffic(traffic.tokens.to(device), traffic.present.to(device),
                                None if traffic.windows is None else traffic.windows.to(device),
                                None if traffic.key is None else traffic.key.to(device)),
                        self.advantage.to(device), self.counted.to(device), self.key)
        if "records" in self.__dict__:
            moved.__dict__["records"] = self.records.on(device)
        if "owners" in self.__dict__:
            moved.__dict__["owners"] = None if self.owners is None else self.owners.to(device)
        return moved

    def select(self, indices: Sequence[int]) -> Samples:
        """The samples ``indices``, in that order (each tensor's first axis), padded as here; of window samples, whole
        windows only (`Traffic.select`)."""
        chosen = torch.as_tensor(list(indices), device=self.advantage.device)
        return Samples(RowTensors(*(tensor[chosen] for tensor in self.rows)), self.permitted.select(indices),
                       self.traffic.select(chosen), self.advantage[chosen],
                       self.counted[chosen])

    def trimmed(self) -> Samples:
        """These samples without the rows past the last row any of them has (`RowTensors.between`): a row reads only
        itself and the rows before it (`prior.model`), so no row reads one cut, and the words and the gradient do not
        change, to float rounding; the memory and the time are those of the longest sample, not of the longest of
        the batch they were cut from. The speaker's records are read by time (`masked_log_probability`): kept whole.
        Window samples only (`pieces`, `packed`)."""
        length = int(self.rows.present.any(dim=0).nonzero().max()) + 1
        if length == self.rows.present.shape[1]:
            return self
        traffic = self.traffic
        cut = Traffic(traffic.tokens[:, :length], traffic.present[:, :length], traffic.windows, traffic.key[:, :length])
        return Samples(self.rows.between(0, length), self.permitted, cut, self.advantage[:, :length],
                       self.counted[:, :length], self.key)

    def pieces(self, windows: int = 1) -> list[Samples]:
        """The pieces of these samples for `update_step` (module docstring, "One update in pieces"): of window samples,
        one piece for each ``windows`` windows in their order, the last perhaps fewer (a window reads no row of another
        window, so the gradient does not change, to float rounding, and the memory is that many windows'; fewer pieces
        make fewer passes of the model), each `trimmed` to its own longest sample; samples alone, one piece."""
        if windows < 1:
            raise ValueError(f"the windows of a piece are 1 or more, not {windows}")
        if self.traffic.windows is None:
            return [self]
        rows = [window[window >= 0].tolist() for window in self.traffic.windows]
        return [self.select([row for window in rows[k:k + windows] for row in window]).trimmed()
                for k in range(0, len(rows), windows)]

    def packed(self, memory: PieceMemory, budget: int) -> list[Samples]:
        """The pieces of these samples for `update_step` (module docstring, "One update in pieces") by their memory: of
        window samples, the windows from the longest to the shortest (by their longest sample; ties in their order),
        each added to the piece being filled while its estimate (``memory``, `PieceMemory.bytes`, of the piece's samples
        and its longest) stays within ``budget`` bytes, else starting the next; each piece `trimmed`. A window whose own
        estimate is past the budget is a piece alone (a window is never cut). The gradient does not change, to float
        rounding (as `pieces`); samples alone, one piece."""
        if budget <= 0:
            raise ValueError(f"a piece's memory budget is above 0 bytes, not {budget}")
        if self.traffic.windows is None:
            return [self]
        # each sample's length: past its last present row (argmax finds the first True from the end)
        length = self.rows.present.shape[1] - self.rows.present.flip(1).int().argmax(dim=1)
        rows = [window[window >= 0].tolist() for window in self.traffic.windows]
        longest = [int(length[window].max()) for window in rows]
        order = sorted(range(len(rows)), key=lambda w: -longest[w])
        pieces: list[list[int]] = []
        held, reach = 0, 0
        for w in order:
            if pieces and memory.bytes(held + len(rows[w]), max(reach, longest[w])) <= budget:
                pieces[-1].append(w)
                held, reach = held + len(rows[w]), max(reach, longest[w])
            else:
                pieces.append([w])
                held, reach = len(rows[w]), longest[w]
        return [self.select([row for w in piece for row in rows[w]]).trimmed() for piece in pieces]

    def __post_init__(self) -> None:
        shape = tuple(self.rows.asked.shape)
        if tuple(self.advantage.shape) != shape or tuple(self.counted.shape) != shape or self.counted.dtype != torch.bool:
            raise ValueError(f"the advantage and the counted rows are [B, R] = {shape} beside the rows")
        if (self.counted & ~self.rows.asked).any():
            raise ValueError("a counted row is a row the speaker said")
        counts = self.counted.any(dim=1)
        if self.traffic.windows is not None:              # window samples: every window counts some rows
            windows = self.traffic.windows
            real = windows >= 0
            if not (counts[windows.clamp(min=0)] & real).any(dim=1).all():
                raise ValueError("every window sample counts some rows: one without carries no gradient")
            in_window = torch.zeros_like(counts)
            in_window[windows[real]] = True
            counts = counts | in_window                   # the other rows of a window count none
        if not counts.all():
            raise ValueError("every sample counts some rows: a sample without one carries no gradient")


@dataclass(frozen=True)
class Extremes:
    """An update's extreme words (module docstring): over its counted words, the largest ratio, the largest
    weight in the surrogate's gradient (r·|A| where the word's gradient flows, 0 where a clip holds it), the largest |A|
    of a counted row, the count of words the dual clip holds (0 without it) and of those whose importance weight the cap
    holds (D288; 0 of words drawn at 1). The weight in the gradient carries the importance weight."""

    ratio_max: float
    weight_max: float
    advantage_max: float
    dual_clipped: int
    importance_capped: int



@dataclass(frozen=True)
class Tally:
    """A piece's (or an update's) counts and extremes held on the device until the update has run (`read`, once an
    update: no piece waits for the device): ``maxima`` [3] the largest ratio, weight and |A| (`Extremes`), ``counts``
    [4] the words counted and clipped and those the dual clip and the importance cap hold."""

    maxima: torch.Tensor
    counts: torch.Tensor

    def joined(self, other: Tally) -> Tally:
        """The tally of the two sets of words together."""
        return Tally(torch.maximum(self.maxima, other.maxima), self.counts + other.counts)

    def read(self) -> tuple[int, int, Extremes]:
        """The words counted, the words clipped and the extremes (`Extremes`), read from the device at once."""
        ratio, weight, advantage, words, clipped, held, capped = torch.cat(
            [self.maxima.double(), self.counts.double()]).tolist()
        return int(words), int(clipped), Extremes(ratio, weight, advantage, int(held), int(capped))


@dataclass(frozen=True)
class LossParts:
    """One update's loss and its parts (each a scalar tensor), the words counted and those whose ratio left the clip;
    after a step of `passes`, the norm of its gradient before the gradient-norm clip and whether it was clipped (None
    and False from `update_step` alone); its extreme words (`update_step`)."""

    loss: torch.Tensor
    surrogate: torch.Tensor
    kl: torch.Tensor
    data: torch.Tensor | None
    words: int
    clipped: int
    extremes: Extremes
    grad_norm: torch.Tensor | None = None
    grad_clipped: bool = False


class PassStart:
    """A frozen copy of the model at the start of a pass: the model that drew the pass's samples (module docstring).
    Thesis: Θ_old (design symbols.md)."""

    def __init__(self, model: Prior) -> None:
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.grad = None
            parameter.requires_grad_(False)
        self._kept: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}

    def scores(self, base: Prior, piece: Samples, log_p: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """This start's and ``base``'s log-probabilities of ``piece``'s words at temperature 1 (`masked_log_probability`,
        `base_log_probability`; ``log_p`` the model's) and, of words drawn at another temperature, each word's importance
        weight (module docstring, "Words drawn at a temperature"; None: drawn at 1). The models are frozen, so a keyed
        piece (`Samples.key`) is read once: its counted words' scores are kept, and a later pass of the round gets them
        back at the counted words and ``log_p`` (detached; weight 1) at the others, which no part of the loss reads (so a
        second pass does not read the models again)."""
        kept = None if piece.key is None else self._kept.get(piece.key)
        if kept is None:
            start_log_p = log_probability_under(self.model, piece.rows, piece.records, 1.0, piece.traffic)
            base_log_p = base_log_probability(base, piece, log_p)
            weight = None
            if piece.permitted.temperature != 1.0:
                drawn = log_probability_under(self.model, piece.rows, piece.records, piece.permitted.temperature,
                                              piece.traffic)
                weight = torch.exp(start_log_p - drawn).clamp(max=IMPORTANCE_CAP)
            if piece.key is not None:
                self._kept[piece.key] = (start_log_p[piece.counted], base_log_p[piece.counted],
                                         None if weight is None else weight[piece.counted])
            return start_log_p, base_log_p, weight
        start_log_p, base_log_p = log_p.detach().clone(), log_p.detach().clone()
        start_log_p[piece.counted], base_log_p[piece.counted] = kept[0], kept[1]
        weight = None
        if kept[2] is not None:
            weight = torch.ones_like(log_p)
            weight[piece.counted] = kept[2]
        return start_log_p, base_log_p, weight


def _counted_sum(values: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """The batch's sum over its counted words ``values`` [B, R, 5] (a row not counted adds nothing)."""
    return torch.where(counted[..., None], values, torch.zeros_like(values)).sum()


def _surrogate_words(log_p: torch.Tensor, start_log_p: torch.Tensor, advantage: torch.Tensor, counted: torch.Tensor,
                     clip: float, dual_clip: float | None = None, importance: torch.Tensor | None = None
                     ) -> tuple[torch.Tensor, Tally]:
    """Each word's clipped-ratio loss [B, R, 5] (the surrogate term of the thesis's GRPO loss; with ``dual_clip``, the
    dual clip's; with ``importance`` [B, R, 5], each word's loss times its importance weight, D288) and the tally of
    its words (`Tally`: the words counted, those clipped and their extremes, module docstring). Every value read is
    0 or more and the batch counts some word, so a word not counted reads 0 and changes no largest value."""
    ratio = torch.exp(log_p - start_log_p)
    a = advantage[..., None]
    unclipped, clamped = ratio * a, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a
    loss = -torch.minimum(unclipped, clamped)
    flows = unclipped <= clamped                          # the term the minimum takes carries the word's gradient
    held = torch.zeros_like(flows)
    if dual_clip is not None:
        held = (a < 0) & (loss > -dual_clip * a)
        loss = torch.where(held, -dual_clip * a, loss)
        flows = flows & ~held
    words = counted[..., None].expand_as(ratio)
    capped = torch.zeros((), dtype=torch.int64, device=ratio.device)
    if importance is not None:
        loss = importance * loss
        capped = ((importance >= IMPORTANCE_CAP) & words).sum()
    with torch.no_grad():
        weight = torch.where(flows, ratio * a.abs(), torch.zeros_like(ratio))
        if importance is not None:
            weight = importance * weight
        zero = torch.zeros_like(ratio)
        maxima = torch.stack([torch.where(words, ratio, zero).max(), torch.where(words, weight, zero).max(),
                              torch.where(counted, advantage.abs(), torch.zeros_like(advantage)).max()])
        counts = torch.stack([words.sum(), (((ratio - 1.0).abs() > clip) & words).sum(), (held & words).sum(), capped])
    return loss, Tally(maxima, counts)


def _pull_words(log_p: torch.Tensor, base_log_p: torch.Tensor) -> torch.Tensor:
    """Each word's pull to the base [B, R, 5] (the KL term of the thesis's GRPO loss; module docstring). Thesis: the
    summand of L_KL; ``gap`` is δ (design symbols.md)."""
    gap = base_log_p - log_p
    return torch.exp(gap) - gap - 1.0


def base_log_probability(base: Prior, samples: Samples, model_log_p: torch.Tensor) -> torch.Tensor:
    """The base's log-probability of ``samples``' words (`masked_log_probability`, no traffic input), read on the
    sentences with counted rows only (module docstring, window samples); every other sentence gets ``model_log_p``
    (the model's, detached), so its pull is zero. With every sentence counted (samples alone), every one is read."""
    index = samples.owners
    if index is None:
        return log_probability_under(base, samples.rows, samples.records, 1.0)
    out = model_log_p.detach().clone()
    out[index] = log_probability_under(base, RowTensors(*(tensor[index] for tensor in samples.rows)),
                                       samples.records.select(index), 1.0)
    return out


def data_term(model: Prior, rows: RowTensors) -> torch.Tensor:
    """The teacher-forced loss per step of a batch of single-aircraft samples (`batch_nll`), in
    training mode (dropout on); the model is put back in eval mode after it."""
    model.train()
    try:
        nll, speaks = batch_nll(model, rows)
    finally:
        model.eval()
    return nll.sum() / speaks


def _data_part(model: Prior, data: RowTensors, data_weight: float) -> torch.Tensor:
    """The data term on ``data`` and its backward times ``data_weight``, its value detached. At weight 0 there is no
    backward: the term is read without a gradient, so the
    pass's record keeps the real sentences' NLL a step as a readout of how the model says them, and the gradients are
    those of the weight-0 term (zero) without its backward."""
    if data_weight == 0:
        with torch.no_grad():
            return data_term(model, data)
    teacher = data_term(model, data)
    (data_weight * teacher).backward()
    return teacher.detach()


def update_step(model: Prior, start: PassStart, base: Prior, pieces: Sequence[Samples], data: RowTensors | None,
                data_weight: float = DATA_WEIGHT, dual_clip: float | None = None,
                kl_weight: float = KL_WEIGHT) -> LossParts:
    """One update's loss in pieces (module docstring, "One update in pieces"): for each piece of the update's samples
    its surrogate and pull, summed over its counted words and divided by the counted rows of all the pieces, and their
    backward; then the data term on ``data`` and its backward (None: no data term, the part ``data`` None). The gradients are left in the model's parameters (the
    caller zeroes them before and steps after); the parts, detached, and the gradient are those of the pieces joined
    into one (to float rounding). The words are scored in eval mode (a base or a pass-start copy with any module in
    training mode is refused by `masked_log_probability`), the data term in training mode. ``data_weight``: the data
    term's weight (at 0 read without a gradient, `_data_part`); ``dual_clip``: the dual clip's c (None: none);
    ``kl_weight``: the pull's weight in the loss and its gradient (the part ``kl`` is the pull before its weight); the
    parts carry the update's extreme words (module docstring). Words drawn at a temperature other than 1 are scored at 1
    and weighed by their importance (module docstring, D288)."""
    model.eval()
    device = next(model.parameters()).device                   # each piece moved there just before its step
    rows = sum(piece.counted.sum() for piece in pieces).to(device=device, dtype=torch.float32)
    surrogate_sum = torch.zeros((), device=device)
    kl_sum = torch.zeros((), device=device)
    tally = None
    for piece in pieces:
        reward, kl, piece_tally = piece_step(model, start, base, piece.to(device), rows, dual_clip=dual_clip,
                                             kl_weight=kl_weight)
        tally = piece_tally if tally is None else tally.joined(piece_tally)
        surrogate_sum += reward
        kl_sum += kl
    words, clipped, extremes = tally.read()                         # the update's one wait for the device
    reward, kl = surrogate_sum / rows, kl_sum / rows
    if data is None:
        return LossParts(reward + kl_weight * kl, reward, kl, None, words, clipped, extremes=extremes)
    teacher = _data_part(model, RowTensors(*(tensor.to(device) for tensor in data)), data_weight)
    return LossParts(reward + kl_weight * kl + data_weight * teacher, reward, kl, teacher, words, clipped,
                     extremes=extremes)


def piece_step(model: Prior, start: PassStart, base: Prior, piece: Samples, rows: torch.Tensor, *,
               dual_clip: float | None = None, kl_weight: float = KL_WEIGHT
               ) -> tuple[torch.Tensor, torch.Tensor, Tally]:
    """One piece of `update_step`: its surrogate and pull summed over its counted words, their sum (the pull at
    ``kl_weight``) divided by ``rows`` (the update's counted rows) and its backward; the two sums (detached) and the
    tally of its words (`Tally`, on the device). The model in eval mode (the caller's)."""
    log_p = log_probability_under(model, piece.rows, piece.records, 1.0, piece.traffic)
    with torch.no_grad():
        start_log_p, base_log_p, importance = start.scores(base, piece, log_p)
    loss, tally = _surrogate_words(log_p, start_log_p, piece.advantage, piece.counted, CLIP, dual_clip, importance)
    reward = _counted_sum(loss, piece.counted)
    kl = _counted_sum(_pull_words(log_p, base_log_p), piece.counted)
    ((reward + kl_weight * kl) / rows).backward()
    return reward.detach(), kl.detach(), tally


def passes(model: Prior, base: Prior, optimizer: torch.optim.Optimizer,
           each: Sequence[Iterable[tuple[Sequence[Samples], RowTensors | None]]], step: Callable[..., LossParts] = update_step,
           clip_norm: float | None = None) -> list[list[LossParts]]:
    """E passes over a round's samples (E = ``len(each)``): the model at the start of the first is the one that
    drew them, and every pass's ratio is against it (one `PassStart`); pass e's updates drawn from ``each[e]`` (its own
    order): each update's samples, in pieces (``step``: `update_step`), paired with a batch of the data term, drawn one
    at a time (a round's samples need not be held at once); one optimizer step for each, its gradient clipped to
    ``clip_norm`` first (None: not clipped). The parts of each pass's updates, detached, each with its gradient's
    norm before the clip."""
    start = PassStart(model)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    return [_updates(model, start, base, optimizer, parameters, pairs, step, clip_norm) for pairs in each]


def _updates(model: Prior, start: PassStart, base: Prior, optimizer: torch.optim.Optimizer,
             parameters: Sequence[torch.nn.Parameter], pairs: Iterable[tuple[Sequence[Samples], RowTensors | None]],
             step: Callable[..., LossParts], clip_norm: float | None) -> list[LossParts]:
    """One pass's updates against ``start`` (`passes`)."""
    out = []
    for pieces, rows in pairs:
        optimizer.zero_grad(set_to_none=True)
        parts = step(model, start, base, pieces, rows)
        norm, clipped = clipped_step(optimizer, parameters, clip_norm)
        out.append(replace(parts, grad_norm=norm, grad_clipped=clipped))
    return out


def clipped_step(optimizer: torch.optim.Optimizer, parameters: Sequence[torch.nn.Parameter], clip_norm: float | None
                 ) -> tuple[torch.Tensor, bool]:
    """One step of ``optimizer`` on the gradients of ``parameters``, clipped first to ``clip_norm`` (None: not
    clipped): the gradients' norm before the clip (detached) and whether they were clipped."""
    norm = torch.nn.utils.get_total_norm([p.grad for p in parameters if p.grad is not None])
    clipped = clip_norm is not None and bool(norm > clip_norm)
    if clip_norm is not None:
        torch.nn.utils.clip_grads_with_norm_(parameters, clip_norm, norm)
    optimizer.step()
    return norm.detach(), clipped


def update_row(parts: LossParts) -> dict[str, float | int]:
    """One update of a pass of `update_step` for its log: its gradient's norm before the clip, its counted
    words, its surrogate and pull, and its extreme words (`Extremes`)."""
    return {"grad_norm": float(parts.grad_norm), "words": parts.words, "surrogate": float(parts.surrogate),
            "kl": float(parts.kl), **asdict(parts.extremes)}


def stacked(parts: Sequence[LossParts]) -> dict[str, float]:
    """The means of a pass's parts (``data`` only of a pass with the data term), its share of clipped words, its updates'
    gradient norms before the clip (mean and largest) and the share of its updates clipped (for its log)."""
    words = sum(p.words for p in parts)
    norms = torch.stack([p.grad_norm for p in parts])
    return {"loss": float(torch.stack([p.loss for p in parts]).mean()),
            "surrogate": float(torch.stack([p.surrogate for p in parts]).mean()),
            "kl": float(torch.stack([p.kl for p in parts]).mean()),
            **({} if parts[0].data is None else {"data": float(torch.stack([p.data for p in parts]).mean())}),
            "words": words, "clipped_share": sum(p.clipped for p in parts) / words,
            "grad_norm_mean": float(norms.mean()), "grad_norm_max": float(norms.max()),
            "grad_clipped_share": sum(p.grad_clipped for p in parts) / len(parts)}
