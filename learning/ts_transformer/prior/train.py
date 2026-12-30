"""Training the prior (the pre-training of the base model): teacher forcing, the loss of each step and column, and the
stop on the select days.

**The loss** (the thesis's pre-training loss) is the five columns' (primitives') cross entropy at every asked row
(`batch.RowTensors.asked`: present, at or after the first predicted step), each head reading the truth of the columns
before it. The per-step loss of a set of instruction sequences (sentences) is the sum over its asked rows and the five
columns, divided by its asked rows.

**The loop** trains on a run's train sentences (`runs.RunData`) with AdamW, a linear warm-up and gradient clipping,
in batches of sentences of similar length of at most ``tokens_per_batch`` padded rows, shuffled each epoch. After each
epoch it reads the per-step loss on the run's select sentences, keeps the state of the epoch with the smallest one
and stops after ``patience`` epochs without a smaller one, or at ``max_epochs``. It reads nothing else.
`TrainConfig`'s defaults are configuration C (the start configuration of the design); the stop: 15 epochs without a
smaller select loss, at most 150.

**The schedule** (`SCHEDULES`): after the warm-up the learning rate stays constant (``constant``, the default; a run
recorded without a schedule reads as constant), or falls along a cosine to 0 at the last step of ``max_epochs``
(``cosine``, every epoch trained: its patience is at least ``max_epochs``). Each epoch's row records the learning rate
of its last step and the mean and largest gradient norm before the clip.

**The learning-rate range test** (`learning_rate_range`, Smith 2017): from the initial weights, a few hundred steps with
the learning rate rising exponentially; `range_choice` takes a tenth of the learning rate at the smallest smoothed loss.

Design: prior.md §5, §7, §12 (D31, D40, D96, D107, D205).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import torch
from torch import nn

from vocabulary.words import COLUMNS, RUNWAY
from ts_transformer.prior.batch import RowTensors, SentenceRows, collate, require_words
from ts_transformer.prior.model import Prior, require_eval
from ts_transformer.prior.runs import RunData
from ts_transformer.prior.speaker import Permitted


#: The learning-rate schedules after the warm-up (module docstring).
SCHEDULES = ("constant", "cosine")


@dataclass(frozen=True)
class TrainConfig:
    tokens_per_batch: int = 16_384
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    clip_norm: float = 1.0
    max_epochs: int = 150                # a limit of time; the stop is the patience
    patience: int = 15                   # epochs without a smaller select loss
    seed: int = 1337
    schedule: str = "constant"           # `SCHEDULES` (a run recorded without it: constant)

    def __post_init__(self) -> None:
        for name in ("tokens_per_batch", "warmup_steps", "max_epochs", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule {self.schedule!r} is not one of {SCHEDULES}")
        if self.schedule == "cosine" and self.patience < self.max_epochs:
            raise ValueError(f"a cosine schedule trains every one of its {self.max_epochs} epochs: patience "
                             f"{self.patience} would cut it")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def length_groups(lengths: Sequence[int], tokens: int, rng: np.random.Generator | None) -> list[list[int]]:
    """Indices in groups of similar length, each at most ``tokens`` padded rows (a longer one is a group of its own).
    With ``rng`` the sentences of one length are drawn in a new order and the groups shuffled, so each call makes new
    groups; without it, in length order."""
    groups: list[list[int]] = []
    current: list[int] = []
    ties = rng.permutation(len(lengths)) if rng is not None else np.arange(len(lengths))
    for i in sorted(range(len(lengths)), key=lambda i: (lengths[i], ties[i])):
        if current and lengths[i] * (len(current) + 1) > tokens:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    if rng is not None:
        rng.shuffle(groups)
    return groups


def learning_rate_factor(step: int, config: TrainConfig, total_steps: int) -> float:
    """The learning rate's factor at optimiser step ``step`` (0 the first) of a run of ``total_steps`` steps: linear over
    the warm-up, then 1 (``constant``) or a cosine from 1 at the first step after the warm-up toward 0 one step after
    the last (``cosine``: every step learns)."""
    if step < config.warmup_steps:
        return (step + 1) / config.warmup_steps
    if config.schedule == "constant":
        return 1.0
    span = max(total_steps - config.warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(step - config.warmup_steps, span) / span))


def step_nll(logits: Sequence[torch.Tensor], rows: RowTensors) -> torch.Tensor:
    """``[B, R, 5]``: the teacher-forced loss of each row and column, 0 where the row is not asked."""
    nll = logits[0].new_zeros((*rows.asked.shape, len(logits)))
    for c, logit in enumerate(logits):
        nll[..., c][rows.asked] = nn.functional.cross_entropy(logit[rows.asked], rows.targets[..., c][rows.asked],
                                                              reduction="none")
    return nll


def column_nll(logits: Sequence[torch.Tensor], rows: RowTensors) -> torch.Tensor:
    """``[5]``: each column's cross entropy summed over the asked rows."""
    return step_nll(logits, rows).sum(dim=(0, 1))


def batch_nll(model: Prior, rows: RowTensors) -> tuple[torch.Tensor, int]:
    """``(each column's summed loss [5], the asked rows)`` of one batch, teacher-forced."""
    return column_nll(model(rows), rows), int(rows.asked.sum())


@torch.no_grad()
def evaluate(model: Prior, sentences: Sequence[SentenceRows], tokens_per_batch: int, device: torch.device
             ) -> dict[str, Any]:
    """The per-step loss of ``sentences``, in all and for each column, with dropout off."""
    model.eval()
    total, steps = torch.zeros(len(COLUMNS), dtype=torch.float64, device=device), 0
    for group in length_groups([s.rows for s in sentences], tokens_per_batch, None):
        nll, asked = batch_nll(model, collate([sentences[i] for i in group], device))
        total += nll.double()
        steps += asked
    per_column = (total / steps).cpu().numpy()
    return {"loss_per_step": float(per_column.sum()), "per_column": dict(zip(COLUMNS, per_column.tolist())),
            "steps": steps}


class RecordMasks:
    """A batch's speaker's records read on its rows once (`masked_log_probability`): for each aircraft its asked rows and
    the record row said at each, refused when a row has no record or when its own-state inputs are not the record's
    (records of another aircraft or another row; the caller keeps records and rows of the same aircraft in the same
    order); each column's mask on the batch's rows read once for each width of the logits and kept (`column`), so the
    models that score the same rows under the same records (the model, its pass start, the base) build it once."""

    def __init__(self, rows: RowTensors, permitted: Permitted) -> None:
        count, length = rows.asked.shape
        if permitted.time_s.shape[0] != count:
            raise ValueError(f"records of {permitted.time_s.shape[0]} aircraft for a batch of {count}")
        asked, times, own = rows.asked.cpu().numpy(), rows.time_s.cpu().numpy(), rows.own.cpu().numpy()
        aircraft, where, said = [], [], []
        for b in range(count):
            at_rows = np.flatnonzero(asked[b])
            at = {float(t): k for k, t in enumerate(permitted.time_s[b])}
            missing = [float(times[b, r]) for r in at_rows if float(times[b, r]) not in at]
            if missing:
                raise ValueError(f"aircraft {b}: no record of the rows at {missing[:3]} s")
            rows_said = np.array([at[float(times[b, r])] for r in at_rows], dtype=np.int64)
            if not np.array_equal(own[b, at_rows], permitted.own[b, rows_said]):
                raise ValueError(f"aircraft {b}: its rows' inputs are not those its records were said with (another "
                                 f"aircraft's records, or another sentence)")
            aircraft.append(np.full(len(at_rows), b, dtype=np.int64))
            where.append(at_rows)
            said.append(rows_said)
        self.shape = (count, length)
        self.device = rows.asked.device
        self.stored = permitted.masks
        self._at = (np.concatenate(aircraft), np.concatenate(where), np.concatenate(said))
        self._columns: dict[tuple[int, int], torch.Tensor] = {}

    def column(self, column: int, width: int) -> torch.Tensor:
        """Column ``column``'s mask ``[B, R, width]`` on the device: at each asked row the record's permitted words (a
        record narrower than ``width`` permits none of the extra classes, one wider is refused unless its extra
        classes are all blocked), every word at a row not asked."""
        key = (column, width)
        if key not in self._columns:
            stored = self.stored[column]
            if stored.shape[-1] > width and stored[..., width:].any():
                raise ValueError(f"column {COLUMNS[column]}: the records permit a class past the batch's {width}")
            stored = np.pad(stored[..., :width], ((0, 0), (0, 0), (0, max(0, width - stored.shape[-1]))))
            record = np.ones((*self.shape, width), dtype=bool)
            aircraft, where, said = self._at
            record[aircraft, where] = stored[aircraft, said]
            self._columns[key] = torch.as_tensor(record, device=self.device)
        return self._columns[key]

    def on(self, device: torch.device) -> RecordMasks:
        """These records with their masks built on ``device`` (read on another device, e.g. ahead on the CPU:
        `campaign.round_pass.prefetched`); the masks built on the other device are dropped and built again here."""
        out = copy.copy(self)
        out.device, out._columns = torch.device(device), {}
        return out

    def select(self, index: torch.Tensor) -> SelectedMasks:
        """The masks of the aircraft ``index`` (a tensor of the batch's aircraft), in that order (`SelectedMasks`)."""
        return SelectedMasks(self, index)


class SelectedMasks:
    """The masks of some aircraft of a batch (`RecordMasks.select`): each column's the batch's at those aircraft."""

    def __init__(self, masks: RecordMasks, index: torch.Tensor) -> None:
        self.masks, self.index = masks, index

    def column(self, column: int, width: int) -> torch.Tensor:
        return self.masks.column(column, width)[self.index]


def masked_log_probability(model: Prior, rows: RowTensors, permitted: Permitted, extra: Any = None) -> torch.Tensor:
    """``[B, R, 5]``: the log-probability of the words ``rows.targets`` at each asked row, under the speaker's records
    ``permitted`` (`speaker.Permitted`: the words every mask permitted at each row it said, the rows' times, the
    temperature), teacher-forced with the caller's input of the added modules ``extra``, with gradients; 0 at a row that
    is not asked. Each asked row reads the record of the row said at its time (`RecordMasks`, refused by name when there
    is none or when its own-state inputs are not the record's). At the parameters that spoke, the probability is the
    one the speaker drew the word from (within the float tolerance); a word the record blocks has probability 0.
    Refused for a model with any module in training mode: the teacher-forced loss (`batch_nll`) is not. A caller that
    scores the same rows under the same records with several models reads the records once (`RecordMasks`,
    `log_probability_under`)."""
    return log_probability_under(model, rows, RecordMasks(rows, permitted), permitted.temperature, extra)


def log_probability_under(model: Prior, rows: RowTensors, masks: RecordMasks | SelectedMasks, temperature: float,
                          extra: Any = None) -> torch.Tensor:
    """`masked_log_probability` with the records read already (``masks``, of these rows) at ``temperature``."""
    require_eval(model, "the log-probability under the speaker's records")
    count, length = rows.asked.shape
    logits = model(rows, extra)
    out = logits[0].new_zeros((count, length, len(logits)))
    for column, logit in enumerate(logits):
        masked = logit.masked_fill(~masks.column(column, logit.shape[-1]), float("-inf"))
        log_p = torch.log_softmax(masked / temperature, dim=-1)
        chosen = log_p.gather(-1, rows.targets[..., column: column + 1])[..., 0]
        out[..., column] = torch.where(rows.asked, chosen, torch.zeros_like(chosen))
    return out


@torch.no_grad()
def first_step_runway(model: Prior, sentences: Sequence[SentenceRows], tokens_per_batch: int, device: torch.device
                      ) -> dict[str, Any]:
    """The runway word of the first predicted step (a readout of a cross-validation fold, not used for the choice): of
    ``sentences``, how many the model's most probable runway class there (the head's own, teacher-forced up to that
    row; the runway head reads no column before it) is the labelled one."""
    model.eval()
    right = 0
    for group in length_groups([s.rows for s in sentences], tokens_per_batch, None):
        rows = collate([sentences[i] for i in group], device)
        runway = model(rows)[RUNWAY]
        right += int((runway[rows.first].argmax(dim=-1) == rows.targets[..., RUNWAY][rows.first]).sum())
    return {"sentences": len(sentences), "top1": right, "share": right / len(sentences)}


class TrainResult(NamedTuple):
    state: dict[str, torch.Tensor]       # the weights of the best epoch
    best_epoch: int
    history: list[dict[str, Any]]        # one row an epoch


def train(model: Prior, data: RunData, config: TrainConfig, device: torch.device, log: Callable[[str], None]
          ) -> TrainResult:
    """Train ``model`` (on ``device``; the caller seeds its initial weights) on ``data`` (module docstring). The seed
    sets the batch order and dropout."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    for sentences in (data.train, data.select):
        require_words(sentences, model.config.word_values)
    lengths = [s.rows for s in data.train]
    # the same number of batches every epoch: the groups' sizes depend on the lengths alone, not on their order
    total_steps = len(length_groups(lengths, config.tokens_per_batch, None)) * config.max_epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser,
                                                 lambda step: learning_rate_factor(step, config, total_steps))
    best, best_state, best_epoch, stale, history = float("inf"), {}, 0, 0, []
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        total, steps, norms = 0.0, 0, []
        for group in length_groups(lengths, config.tokens_per_batch, rng):
            nll, asked = batch_nll(model, collate([data.train[i] for i in group], device))
            loss = nll.sum() / asked
            if not torch.isfinite(loss):
                raise FloatingPointError(f"epoch {epoch}: the loss is {float(loss.detach())}")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm).detach())
            rate = optimiser.param_groups[0]["lr"]
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * asked
            steps += asked
        norm = torch.stack(norms).double().cpu()
        select = evaluate(model, data.select, config.tokens_per_batch, device)
        if not np.isfinite(select["loss_per_step"]):
            raise FloatingPointError(f"epoch {epoch}: the select loss is {select['loss_per_step']}")
        row = {"epoch": epoch, "train_loss_per_step": total / steps, "select_loss_per_step": select["loss_per_step"],
               "select_per_column": select["per_column"], "learning_rate": rate,
               "grad_norm": {"mean": float(norm.mean()), "max": float(norm.max())},
               "seconds": time.perf_counter() - started}
        history.append(row)
        improved = select["loss_per_step"] < best
        if improved:
            best, best_epoch, stale = select["loss_per_step"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        log(f"epoch {epoch:2d}  train {row['train_loss_per_step']:.4f}  select {row['select_loss_per_step']:.4f}"
            f"{'  (best)' if improved else ''}  {row['seconds']:.0f}s")
        if stale >= config.patience:
            break
    return TrainResult(best_state, best_epoch, history)


def learning_rate_range(model: Prior, data: RunData, config: TrainConfig, device: torch.device, *, steps: int,
                        low: float, high: float) -> list[dict[str, float]]:
    """The learning-rate range test (module docstring): from ``model``'s weights, up to ``steps`` AdamW steps (the
    config's weight decay and clip, no warm-up, no schedule) on the train batches drawn as `train` draws them (the
    config's seed), the learning rate of step k = ``low`` · (``high`` / ``low``)^(k / (steps − 1)); each step's
    learning rate and training loss per asked row. Stops after a step whose loss is not finite or above 4 times the
    smallest smoothed loss so far (`smoothed`): the loss has diverged."""
    if steps < 2 or not 0 < low < high:
        raise ValueError(f"a range test needs at least 2 steps and 0 < low < high, got {steps}, {low}, {high}")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    require_words(data.train, model.config.word_values)
    optimiser = torch.optim.AdamW(model.parameters(), lr=low, weight_decay=config.weight_decay)
    lengths = [s.rows for s in data.train]
    model.train()
    rows: list[dict[str, float]] = []
    while len(rows) < steps:
        for group in length_groups(lengths, config.tokens_per_batch, rng):
            rate = low * (high / low) ** (len(rows) / (steps - 1))
            for parameters in optimiser.param_groups:
                parameters["lr"] = rate
            nll, asked = batch_nll(model, collate([data.train[i] for i in group], device))
            loss = nll.sum() / asked
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            rows.append({"learning_rate": rate, "loss": float(loss.detach())})
            smooth = smoothed([row["loss"] for row in rows])
            if not math.isfinite(rows[-1]["loss"]) or smooth[-1] > 4.0 * min(smooth) or len(rows) == steps:
                return rows
    raise AssertionError("unreachable: the loop returns at its last step")


#: The smoothing of the range test's losses: an exponential moving average with this weight on the past, corrected for
#: its start (fastai's ``lr_find``).
RANGE_SMOOTHING = 0.98
#: The range test's choice: the learning rate at the smallest smoothed loss divided by this (fastai's "minimum / 10").
RANGE_DIVISOR = 10.0


def smoothed(losses: Sequence[float]) -> list[float]:
    """The range test's losses smoothed (`RANGE_SMOOTHING`, bias-corrected)."""
    average, out = 0.0, []
    for k, loss in enumerate(losses, start=1):
        average = RANGE_SMOOTHING * average + (1.0 - RANGE_SMOOTHING) * loss
        out.append(average / (1.0 - RANGE_SMOOTHING ** k))
    return out


def range_choice(rows: Sequence[dict[str, float]]) -> dict[str, Any]:
    """The learning rate a range test chooses: `RANGE_DIVISOR` below the one at the smallest smoothed loss (the steps
    whose loss is finite); whether the test diverged before its last step, and whether that smallest loss is at its last
    step run, finite (then where the test stopped decides the choice, not the loss)."""
    finite = [row for row in rows if math.isfinite(row["loss"])]
    smooth = smoothed([row["loss"] for row in finite])
    at = int(np.argmin(smooth))
    return {"rule": f"the learning rate at the smallest smoothed loss (smoothing {RANGE_SMOOTHING}, bias-corrected) "
                    f"divided by {RANGE_DIVISOR:g}",
            "diverged": len(finite) < len(rows) or smooth[-1] > 4.0 * min(smooth),
            "minimum_at_last_step": finite[at] is rows[-1],
            "smallest_smoothed_loss": smooth[at], "at_step": at, "at_learning_rate": finite[at]["learning_rate"],
            "chosen_learning_rate": finite[at]["learning_rate"] / RANGE_DIVISOR}


def largest_batches(sentences: Sequence[SentenceRows], tokens_per_batch: int) -> list[list[int]]:
    """The batches of `length_groups` that may need the most memory: the one with the most padded row-candidates
    (the candidate tokens) and the one of the longest sentences (the time attention, whose cost can grow with the
    square of the rows) — one batch when they are the same."""
    groups = length_groups([s.rows for s in sentences], tokens_per_batch, None)
    most = max(groups, key=lambda group: max(sentences[i].rows for i in group) * len(group)
               * max(sentences[i].candidates.shape[1] for i in group))
    longest = max(groups, key=lambda group: max(sentences[i].rows for i in group))
    return [most] if longest == most else [most, longest]


def largest_batch_memory(model: Prior, sentences: Sequence[SentenceRows], config: TrainConfig, device: torch.device
                         ) -> dict[str, Any]:
    """One teacher-forced forward and backward pass of each of `largest_batches`, the gradients cleared: the peak GPU
    memory the allocator reserved on a CUDA ``device`` (None on the CPU), the memory the training adds on top (AdamW's
    two moments, the gradients and the copy of the best state: four times the parameters) and each batch's shape — the
    check at the formal size before a run."""
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    shapes = []
    for group in largest_batches(sentences, config.tokens_per_batch):
        rows = collate([sentences[i] for i in group], device)
        nll, asked = batch_nll(model, rows)
        (nll.sum() / asked).backward()
        model.zero_grad(set_to_none=True)
        shapes.append({"sentences": len(group), "rows": int(rows.present.shape[1]),
                       "candidates": int(rows.valid.shape[1])})
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_reserved(device))
    state = 4 * sum(p.numel() * p.element_size() for p in model.parameters())
    return {"batches": shapes, "gpu_peak_reserved_bytes": peak, "training_state_bytes": state}
