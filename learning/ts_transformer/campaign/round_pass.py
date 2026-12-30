"""The training pass of a round (step 4 of a round in `campaign_train`): its updates drawn from the round's groups files
(`update_pairs`), the passes and their record.

Design: post_training.md §2 (D94, D130, D168, D169); multi_control.md §2.3, §4 (D219, D221, D243, D260, D268, D274).
"""

from __future__ import annotations


import queue
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.round_settings import SHUFFLED, Context, Settings
from ts_transformer.post.branches import EQUAL, SPREAD, EasyWindows, Group, samples, samples_apart
from ts_transformer.post.loss import (
    DATA_WEIGHT, KL_WEIGHT, LossParts, PieceMemory, Samples, passes, stacked, update_row, update_step,
)
from ts_transformer.prior.batch import RowTensors, collate
from ts_transformer.prior.model import Prior



# ---- the training pass
def update_pairs(directory: Path, data: Sequence[Any] | None, settings: Settings, rng: np.random.Generator,
                 device: torch.device, *, reversal_weight: float = 0.0, waste_weight: float = 0.0,
                 shortfall_weight: float = 0.0, shortfall_rows: bool = False,
                 windows_per_piece: int = 1, packing: tuple[PieceMemory, int] | None = None,
                 carry_groups: bool = False, whole_windows: bool = False, start_recorded: bool = False,
                 distil_share: float | None = None, easy: EasyWindows | None = None
                 ) -> Iterator[tuple[list[Samples], RowTensors | None]]:
    """The updates of a round's pass: its written groups, file by file in the order `Settings.update_order` gives
    (`DRAWN`: the order they were drawn; `SHUFFLED`: an order drawn by ``rng``, the pass's numbers, so that the kinds of
    window alternate), each file's groups in an order shuffled by ``rng`` (so that an update mixes windows),
    `Settings.update_groups` at
    a time (a file's last update may hold fewer; in memory pieces, `post.loss.update_step`: by ``packing`` or
    ``windows_per_piece``, below), each paired with
    `Settings.data_sentences` labelled instruction sequences of ``data`` drawn by ``rng`` (``data`` None: none, no
    data term, stage D since 2026-11-17: the user). A file is read when its first
    update is drawn. Each group's advantages are weighed by `group_scale` under `Settings.group_weight` (`SPREAD`: divided
    by its rewards' standard deviation; `EQUAL`: as they are).
    ``reversal_weight``, ``waste_weight``, ``shortfall_weight``: a group whose rewards are all the same
    gives its reversals', its spacing waste's and its margin shortfall's advantage
    (`post.branches.Group.tied_advantages`), weight 1 (`group_scale`); all 0: such a group gives no sample.
    ``shortfall_rows``: the margin shortfall row by row in every group (stage C's `Settings.shortfall_credit` `ROWS`,
    D325; `post.branches.samples`).
    ``windows_per_piece``: the windows of a group's piece (`Samples.pieces`; stage D's
    `MultiSettings.windows_per_piece`); 1: a piece a window. ``packing``: the pieces' memory estimate and the budget
    of a piece in bytes (`Samples.packed`; stage D's `MultiSettings.piece_gib` with the profile's fit,
    `Context.piece_memory`), in place of ``windows_per_piece``: the windows of every group of an update packed together,
    each with its group's weight (a piece may hold windows of several groups: fewer, fuller pieces; the gradient the
    same to float rounding, the user 2026-11-17); None: by ``windows_per_piece``, a group's pieces its own. ``carry_groups``: a
    file's groups past its last full update go first into the next file's updates (stage D's
    `MultiSettings.carry_groups`), so that only the round's last update may hold fewer; False: each file's last update
    may hold fewer. By ``windows_per_piece``, each piece carries its key (`Samples.key`: its group's file and place
    there before the shuffle, and its number in the group), the same in every pass, so the frozen models score it once
    a round (`PassStart.scores`); a group with runs drawn at two temperatures gives its pieces of each
    (`post.branches.samples_apart`); packed, a piece's groups change with each pass's order: no key, scored at each use.
    ``whole_windows`` (stage D's `MultiSettings.window_samples` `PER_WINDOW`; with ``packing`` only): a file's groups
    are shuffled window by window (`Group.window`), an update takes whole windows until it holds
    `Settings.update_groups` groups or more (so it may hold up to a window's aircraft less one more), and its samples
    give one window sample for each window and run (`post.branches.samples`' ``merge_windows``): the model reads each
    window once for all of its aircraft (`_window_updates`). ``start_recorded`` (`Settings.start_scores`
    `START_RECORDED`): the samples carry the words' drawn log-probabilities (`post.branches.samples`'
    ``recorded_start``). ``distil_share``: the samples mark the success term's rows (`post.branches.samples`'
    ``distil_share``; None: none marked). ``easy``: the samples mark the easy windows' rows
    (`post.branches.samples_apart`'s ``easy``; not with ``packing``; None: none marked)."""
    if easy is not None and packing:
        raise ValueError("easy: not with packing (stage D's pieces mark no easy windows)")
    if whole_windows and not packing:
        raise ValueError("whole_windows: with packing only (a piece of a group alone splits a window's sample)")
    def cut(chosen: Sequence[tuple[tuple[int, int], Group]]) -> list[Samples]:
        """An update's pieces (``chosen``: its groups, each with its place); with ``start_recorded`` its first piece
        checks its first group's file (`Samples.check`)."""
        if packing:
            every = samples([group for _, group in chosen], device,
                            [group_scale(group, settings.group_weight) for _, group in chosen],
                            reversal_weight, waste_weight, shortfall_weight, shortfall_rows,
                            merge_windows=whole_windows, recorded_start=start_recorded, distil_share=distil_share)
            pieces = every.packed(*packing)
        else:
            pieces = [replace(piece, key=(*origin, p)) for origin, group in chosen
                      for p, piece in enumerate(
                          piece for part in samples_apart([group], device, group_scale(group, settings.group_weight),
                                                          reversal_weight, waste_weight, shortfall_weight,
                                                          shortfall_rows, recorded_start=start_recorded,
                                                          distil_share=distil_share, easy=easy)
                          for piece in part.pieces(windows_per_piece))]
        if start_recorded:
            pieces[0] = replace(pieces[0], check=chosen[0][0][0])
        return pieces

    read = sorted(directory.glob("groups_*.pt"), key=file_number)
    if settings.update_order == SHUFFLED:
        read = [read[int(i)] for i in rng.permutation(len(read))]
    if whole_windows:
        yield from _window_updates(read, data, settings, rng, cut, carry_groups)
        return
    carried: list[tuple[tuple[int, int], Group]] = []
    for place, path in enumerate(read):
        loaded: list[Group] = torch.load(path, weights_only=False)
        # each group with its place (the file's number, the group in it): its pieces' key in every pass (`Samples.key`)
        groups = carried + [((file_number(path), int(i)), loaded[int(i)]) for i in rng.permutation(len(loaded))]
        full = len(groups)
        if carry_groups and place < len(read) - 1:
            full -= full % settings.update_groups
        carried = groups[full:]
        for k in range(0, full, settings.update_groups):
            pieces = cut(groups[k:k + settings.update_groups])
            if data is None:
                yield pieces, None
                continue
            chosen = rng.choice(len(data), size=min(settings.data_sentences, len(data)), replace=False)
            yield pieces, collate([data[int(i)] for i in chosen], device)


def _window_updates(read: Sequence[Path], data: Sequence[Any] | None, settings: Settings, rng: np.random.Generator,
                    cut: Any, carry_groups: bool) -> Iterator[tuple[list[Samples], RowTensors | None]]:
    """`update_pairs`' updates with ``whole_windows`` (in the files' order ``read``): each file's groups by window
    (`Group.window`, in the file's order), the windows in an order drawn by ``rng``, each update whole windows until it
    holds `Settings.update_groups` groups or more, cut in pieces by ``cut``; with ``carry_groups`` a file's last update
    short of that goes first into the next file's (only the round's last may hold fewer). No data term (stage D's
    pass: ``data`` None)."""
    if data is not None:
        raise ValueError("whole_windows: stage D's pass, without the data term")
    carried: list[tuple[tuple[int, int], Group]] = []
    for place, path in enumerate(read):
        loaded: list[Group] = torch.load(path, weights_only=False)
        by_window: dict[int, list[tuple[tuple[int, int], Group]]] = {}
        for i, group in enumerate(loaded):
            by_window.setdefault(group.window, []).append(((file_number(path), i), group))
        units = list(by_window.values())
        current = carried
        for k in rng.permutation(len(units)):
            current = current + units[int(k)]
            if len(current) >= settings.update_groups:
                yield cut(current), None
                current = []
        carried = current
        if carried and not (carry_groups and place < len(read) - 1):
            yield cut(carried), None
            carried = []


def file_number(path: Path) -> int:
    """A groups file's number (``groups_<n>.pt``): its batch's place in the round's draw."""
    return int(path.stem.split("_")[1])


#: The updates `prefetched` prepares ahead of the one the device runs.
PREFETCHED = 1


def prefetched(pairs: Iterable[tuple[list[Samples], RowTensors | None]]
               ) -> Iterator[tuple[list[Samples], RowTensors | None]]:
    """``pairs`` (`update_pairs`) drawn in a thread `PREFETCHED` updates ahead of the caller, each piece's records and
    owners read there too (`Samples.records`, `Samples.owners`): a file read, its samples built and packed while the
    device runs the update before. The thread draws an update only once the caller has taken all but `PREFETCHED` of
    those drawn before (``free``), so at most `PREFETCHED` updates wait beside the one that runs. The pass draws them
    where `Context.pass_draws_on` says (`pass_parts`): by default on the CPU, as an update packed together is about a
    GiB or more, which a small device does not hold beside the one it runs (D316 ran out of an 8 GB device's memory on
    2026-11-17); `update_step` moves each piece to the device just before its step. The pairs are drawn in their order
    by one thread (the round's numbers are drawn as without it), so the pass is the same; an error of the thread is
    raised here; a caller that stops early stops it."""
    held: queue.Queue = queue.Queue()
    free = threading.Semaphore(PREFETCHED)
    stop = threading.Event()
    end = object()

    def put(item: Any) -> bool:
        held.put(item)
        while not stop.is_set():                      # the next update is drawn once the caller has taken this one
            if free.acquire(timeout=0.1):
                return True
        return False

    def draw() -> None:
        try:
            free.acquire()
            for pieces, rows in pairs:
                for piece in pieces:
                    piece.records, piece.owners
                if not put((pieces, rows)):
                    return
            put(end)
        except BaseException as error:                                   # raised in the caller's thread
            put(error)

    thread = threading.Thread(target=draw, name="prefetched", daemon=True)
    thread.start()
    try:
        while (item := held.get()) is not end:
            free.release()
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def piece_packing(fit: Mapping[str, Any], gib: float) -> tuple[PieceMemory, int]:
    """The packing of `update_pairs`: the estimate of a piece's memory from its fit as recorded
    (`memory_measure.piece_memory_fit`) and the budget of ``gib`` GiB in bytes."""
    return PieceMemory(*(fit[k] for k in ("fixed", "per_row", "per_square"))), int(gib * (1 << 30))


def group_scale(group: Group, weight: str = SPREAD) -> float:
    """A written group's weight in the pass (`update_pairs`) under the group weight ``weight``: `SPREAD` (GRPO's; stage
    D's one value), 1 over its rewards' spread; `EQUAL`, 1. 1 for a group whose rewards are all the same (its spread is
    0): such a group gives only its tied advantage, of its heading and angle reversals, its spacing waste and its time
    to a loss (`post.branches.Group.tied_advantages`), or as an easy window's its sentences at advantage 0
    (`post.branches.EasyWindows`)."""
    if weight not in (SPREAD, EQUAL):
        raise ValueError(f"group weight {weight!r} is neither {SPREAD!r} nor {EQUAL!r}")
    return 1.0 / group.spread if weight == SPREAD and group.informative else 1.0


def pass_seed(seed: int, round_: int) -> int:
    """The torch seed of round ``round_``'s pass (the data term's dropout): a round is the same from its last
    checkpoint, so a resumed campaign is the campaign run through."""
    return int(np.random.default_rng([seed, round_, 2]).integers(1 << 62))


def pass_orders(rng: np.random.Generator, epochs: int) -> list[np.random.Generator]:
    """The numbers of each of a round's ``epochs`` passes: the first pass the round's own (``rng``, so a campaign of one
    pass reads the round's numbers only); pass e ≥ 1 its own, from the round's seed words (the seed, the round, 1) with
    1 << 31 and e after them (a key of five words that no run of a branch group draws either)."""
    words = [int(w) for w in np.atleast_1d(rng.bit_generator.seed_seq.entropy)]      # a word, or the round's words
    return [rng, *(np.random.default_rng([*words, 1 << 31, e]) for e in range(1, epochs))]


def pass_means(each: Sequence[Sequence[LossParts]]) -> dict[str, Any]:
    """A round's pass record: its updates and means over every pass (no means where none updated), and each pass's."""
    every = [part for parts in each for part in parts]
    return {"updates": len(every), **(stacked(every) if every else {}),
            "passes": [{"updates": len(parts), **(stacked(parts) if parts else {})} for parts in each]}


def train_pass(*args: Any, **options: Any) -> dict[str, Any]:
    """Step 4 of a round: the passes of `pass_parts` over every groups file of the round, recorded (`pass_record`)."""
    return pass_record(pass_parts(*args, **options))


def pass_record(each: Sequence[Sequence[LossParts]]) -> dict[str, Any]:
    """A round's pass record: the means of its passes ``each`` (`pass_means`) and each pass's updates a row each
    (``update_rows``, `post.loss.update_row`: its gradient's norm, its terms, its largest ratio and the words the dual
    clip held); no update where the round has no informative group."""
    return pass_means(each) | {"update_rows": [[update_row(part) for part in parts] for parts in each]}


def pass_parts(model: Prior, context: Context, optimizer: torch.optim.Optimizer, directory: Path, settings: Settings,
               rng: np.random.Generator, *, clip_norm: float | None = None, epochs: int = 1,
               data_term: bool = True, data_weight: float = DATA_WEIGHT, dual_clip: float | None = None,
               reversal_weight: float = 0.0, waste_weight: float = 0.0,
               shortfall_weight: float = 0.0, shortfall_rows: bool = False, windows_per_piece: int = 1,
               packing: tuple[PieceMemory, int] | None = None,
               carry_groups: bool = False, kl_weight: float = KL_WEIGHT, whole_windows: bool = False,
               start_recorded: bool = False, distil_weight: float = 0.0,
               distil_share: float | None = None, kl_reference: Prior | None = None,
               kl_easy_weight: float | None = None, easy: EasyWindows | None = None) -> list[list[LossParts]]:
    """``epochs`` passes (`post.loss.passes`: the model at the first pass's start is the one that drew the groups, and
    every pass's ratio is against it) over `update_pairs`, each in its own order (`pass_orders`), each update's gradient
    clipped to ``clip_norm``. Stage C's `Settings.clip_norm` and `Settings.epochs` (`STAGE_C`), stage D's
    `MultiSettings.clip_norm` and `MultiSettings.epochs`; None and 1 (not clipped, one pass) for a stage whose settings
    do not name them. ``dual_clip``: the surrogate's dual clip (`post.loss.update_step`; stage D's
    `MultiSettings.dual_clip`; None: none). ``data_term``: each update with the data term (stage C's); False: none
    (stage D's, the user 2026-11-17). ``data_weight``: the data term's weight (`post.loss.update_step`). ``kl_weight``: the weight of the pull to the base (`post.loss.update_step`; stage C's
    `Settings.kl_weight`, stage D's `MultiSettings.kl_weight`, D297).
    ``reversal_weight``: the reversals' weight of a group whose rewards are all the same (`update_pairs`; stage D's
    `MultiSettings.reversal_weight`; 0: none). ``waste_weight``: the spacing waste's weight of such a group
    (`update_pairs`; stage D's `MultiSettings.waste_weight`; 0: none).
    ``shortfall_weight``: the margin shortfall's weight of a group whose rewards are all the same (`update_pairs`; stage
    D's `MultiSettings.shortfall_weight`, D301; 0: none). ``shortfall_rows``: it is given row by row in every group
    (`update_pairs`; stage C's `Settings.shortfall_credit` `ROWS`, D325).
    ``windows_per_piece``, ``packing``: the windows of a piece, or their packing by memory (`update_pairs`).
    ``carry_groups``: a file's groups past its last full update go into the next file's (`update_pairs`).
    ``distil_weight``, ``distil_share``: the success term's weight (`post.loss.update_step`) and the share that marks
    its rows (`update_pairs`; stage C's `Settings.distil_weight` and `Settings.distil_share`, None at weight 0).
    ``kl_reference``: the model the KL term pulls toward (`post.loss.base_log_probability`; stage C's
    `Settings.kl_reference` `START`: the campaign's start model); None: the base. ``kl_easy_weight``, ``easy``: the KL
    term's weight on the easy windows' rows (`post.loss.update_step`) and which windows are easy (`update_pairs`; stage
    C's `Settings.kl_easy_weight` and `Settings.easy`, both or neither).
    Each pass's updates (`post.loss.LossParts`, none where no group was written)."""
    if (distil_weight > 0) != (distil_share is not None):
        raise ValueError(f"the success term's weight {distil_weight:g} with a share exactly when above 0")
    if (kl_easy_weight is None) != (easy is None):
        raise ValueError("the easy windows' pull: its weight and which windows are easy go together")
    # drawn ahead on the CPU (the device holds the piece it runs: `prefetched`, `update_step`) or on the device
    drawn_on = {"cpu": torch.device("cpu"), "device": context.device}[context.pass_draws_on]
    return passes(model, context.base if kl_reference is None else kl_reference, optimizer,
                  [prefetched(update_pairs(directory, context.data if data_term else None, settings, numbers,
                                           drawn_on, reversal_weight=reversal_weight, waste_weight=waste_weight,
                                           shortfall_weight=shortfall_weight, shortfall_rows=shortfall_rows,
                                           windows_per_piece=windows_per_piece, packing=packing,
                                           carry_groups=carry_groups, whole_windows=whole_windows,
                                           start_recorded=start_recorded, distil_share=distil_share, easy=easy))
                   for numbers in pass_orders(rng, epochs)],
                  step=lambda *args: update_step(*args, data_weight=data_weight, dual_clip=dual_clip,
                                                 kl_weight=kl_weight, distil_weight=distil_weight,
                                                 kl_easy_weight=kl_easy_weight),
                  clip_norm=clip_norm)
