"""One update's memory and time on a round's groups: the measure that a campaign takes
before its training pass (`round_loop.pass_memory_of`), and the clocks and memory figures both use.

Design: post_training.md §8 (D116); multi_control.md (D268).
"""

from __future__ import annotations

import resource
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np
import torch

from ts_transformer.post.branches import EasyWindows, samples, samples_apart
from ts_transformer.campaign.round_pass import piece_packing
from ts_transformer.post.loss import PassStart, PieceMemory, Samples, piece_step, update_step
from ts_transformer.prior.batch import collate

if TYPE_CHECKING:
    from ts_transformer.campaign.round_settings import Context, Settings


def memory(device: torch.device) -> dict[str, Any]:
    """This process's peak resident memory and the host's free memory, and on a GPU its peak allocated and reserved
    memory and its free memory, in GiB."""
    gib = float(1 << 30)
    with open("/proc/meminfo", encoding="utf-8") as f:
        info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f}
    out: dict[str, Any] = {"host_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / gib,
                           "host_available_gib": info["MemAvailable"] / gib}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        out.update(gpu_peak_allocated_gib=torch.cuda.max_memory_allocated(device) / gib,
                   gpu_peak_reserved_gib=torch.cuda.max_memory_reserved(device) / gib, gpu_free_gib=free / gib,
                   gpu_total_gib=total / gib)
    return out


def timed(device: torch.device, run: Callable[[], Any]) -> tuple[Any, float]:
    """``run()`` and its wall time (s), the GPU's queue drained before the clock stops; the GPU's peak memory is reset
    before it, so `memory` after it gives the part's own peak."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return out, time.perf_counter() - start


def group_size(group: Any) -> tuple[int, int]:
    """What an update holding ``group`` is padded to: its longest sentence's rows and the most traffic tokens at a row
    of any of its sentences (the update's tensors grow with both)."""
    return (max(len(s.tokens) for s in group.sentences),
            max([1] + [len(row) for s in group.sentences for row in s.tokens]))


#: The pieces `piece_memory_fit` measures: at most this many, spread over the sizes of the windows held.
FIT_PIECES = 12


def piece_memory_fit(model: Any, start: PassStart, base: Any, held: Sequence[Samples], device: torch.device
                     ) -> dict[str, Any]:
    """The GPU memory of one piece of an update (`post.loss.piece_step`: forward, frozen scores, backward), fitted as
    `PieceMemory` by least squares to the measured peaks of single windows of ``held`` (window samples) and of pairs of
    them: `FIT_PIECES` at most, spread evenly over their B·R² (B its samples, R its longest), each measured from
    what this process holds before it (its peak allocated less that), the gradients dropped before each (so each
    measure holds them: the estimate is above a later piece's of an update, which finds them held). The coefficients,
    each point (samples, length, bytes) and the fit's largest relative error on them. Refused by name with fewer than
    4 shapes. On a GPU only (`round_loop.pass_memory_of` measures nothing off one)."""
    windows = [w for samples in held for w in samples.pieces()]
    pairs = [samples.pieces(2) for samples in held]
    shapes = sorted([w for w in windows] + [p for group in pairs for p in group if len(p.traffic.windows) == 2],
                    key=lambda p: (p.rows.present.shape[0] * p.rows.present.shape[1] ** 2, p.rows.present.shape[0]))
    distinct: dict[tuple[int, int], Samples] = {}
    for piece in shapes:
        distinct.setdefault(tuple(int(n) for n in piece.rows.present.shape), piece)
    chosen = list(distinct.values())
    if len(chosen) < 4:
        raise SystemExit(f"the pieces' memory is fitted on 4 shapes or more: the groups held give {len(chosen)}")
    chosen = [chosen[int(round(k))] for k in np.linspace(0, len(chosen) - 1, min(FIT_PIECES, len(chosen)))]
    points = []
    for piece in chosen:
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        piece_step(model, start, base, piece, piece.counted.sum().to(torch.float32))
        torch.cuda.synchronize(device)
        points.append((*(int(n) for n in piece.rows.present.shape), torch.cuda.max_memory_allocated(device) - before))
    model.zero_grad(set_to_none=True)
    return fitted(points)


def fitted(points: Sequence[tuple[int, int, int]]) -> dict[str, Any]:
    """`PieceMemory` fitted by least squares to ``points`` (samples, length, bytes): its coefficients, the points and
    the fit's largest relative error on them (`piece_memory_fit`)."""
    samples_, length, used = (np.array(column, dtype=np.float64) for column in zip(*points))
    design = np.stack([np.ones_like(used), samples_ * length, samples_ * length ** 2], axis=1)
    fixed, per_row, per_square = np.linalg.lstsq(design, used, rcond=None)[0]
    fit = PieceMemory(float(fixed), float(per_row), float(per_square))
    error = max(abs(fit.bytes(int(b), int(r)) - u) / u for b, r, u in points)
    return {"fixed": fit.fixed, "per_row": fit.per_row, "per_square": fit.per_square,
            "points": [list(p) for p in points], "largest_relative_error": float(error)}


def pass_memory(model: Any, context: Context, directory: Path, settings: Settings, counts: Sequence[int],
                saved: Callable[[dict[str, Any]], None] = lambda part: None, *, windows_per_piece: int = 1,
                piece_gib: float | None = None, data_term: bool = True, tied: tuple[float, float, float, bool],
                easy: EasyWindows | None = None) -> dict[str, Any]:
    """The measure of the module docstring: for each k of ``counts`` (ascending), one update's forward and backward on
    k groups written in ``directory``, in memory pieces of a group each (of window samples, of ``windows_per_piece``
    windows each, `Samples.pieces`) as the campaign runs it (`update_step`): its peak is its largest piece's (a piece
    padded to its own longest sentence and widest traffic, `group_size`) and
    the data term's, so the size of k matters little. The k are the longest group, the widest group (by traffic, then
    rows) and the next longest; besides k = 1 (the longest), the widest alone (``1_widest``) and the group of the
    largest rows × traffic (``1_densest``) when they are other groups. A PROXY, not a bound: a group long and wide but
    none of these three is not measured. With ``data_sentences`` sentences of the data term; its peak GPU memory, its
    time and its shape (the pieces' sentences, the longest piece's rows, the widest piece's traffic); the gradients
    dropped after each, no optimizer step; each update's groups recorded (``groups``). The groups are read file by file,
    the longest and the widest kept (the round's are not held at once). A k past the groups held is recorded as such.
    An update out of the GPU's memory is recorded and stops
    the rest. ``saved`` gets the record after each one measured. APPROXIMATIONS, stated: the data term's sentences are
    one random sample, not a bound (the pass draws them again for each update; they carry no traffic); an update of the
    pass holds the groups of one file (`update_pairs`), so a k past a file's groups is
    measured but never formed; the first update's time includes the process's first backward. With ``piece_gib`` the
    pieces' memory is fitted first on the groups held (`piece_memory_fit`, recorded as ``piece_memory``) and each
    group's pieces packed within ``piece_gib`` GiB by it (`Samples.packed`), as the campaign's pass packs them.
    ``data_term`` False: the updates without the data term (stage D's pass, `round_pass.pass_parts`). ``tied``: the pass's
    weights of a group whose rewards are all the same (reversals, waste, shortfall) and stage C's shortfall row by row
    (D325): `post.branches.samples`' arguments after the scale, so that such a group written gives its samples as in
    the pass; ``easy`` likewise (stage C's `Settings.easy`, `post.branches.samples_apart`'s ``easy``; not with
    ``piece_gib``)."""
    device = context.device
    wanted = max(counts)
    longest: list[Any] = []
    widest: Any = None
    densest: Any = None
    sizes: list[tuple[int, int]] = []
    for path in sorted(directory.glob("groups_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        loaded = torch.load(path, weights_only=False)
        sizes += [group_size(g) for g in loaded]
        longest = sorted(longest + loaded, key=group_size, reverse=True)[:wanted]
        widest = max(([widest] if widest is not None else []) + loaded, key=lambda g: group_size(g)[::-1],
                     default=None)
        densest = max(([densest] if densest is not None else []) + loaded,
                      key=lambda g: (group_size(g)[0] * group_size(g)[1], group_size(g)[0]), default=None)
    order = longest if widest is None or widest is longest[0] else (
        [longest[0], widest] + [g for g in longest[1:] if g is not widest])
    runs = []
    for k in sorted(counts):
        runs.append((str(k), order[:k]))
        if k == 1 and order and order[0] is not widest:
            runs.append(("1_widest", [widest]))
        if k == 1 and order and densest is not order[0] and densest is not widest:
            runs.append(("1_densest", [densest]))
    data = []
    if data_term:
        chosen = np.random.default_rng([settings.seed, 0, 3]).choice(
            len(context.data), size=min(settings.data_sentences, len(context.data)), replace=False)
        data = [context.data[int(i)] for i in chosen]
    start = PassStart(model)
    out: dict[str, Any] = {"data_sentences": len(data), "groups_written": len(sizes),
                           "largest_rows": max([0] + [r for r, _ in sizes]),
                           "largest_traffic": max([0] + [n for _, n in sizes]), "updates": {}, "piece_memory": None}

    def cut(group: Any) -> list[Samples]:                                    # the campaign's pieces (`update_pairs`)
        if piece_gib is None:
            return [piece for part in samples_apart([group], device, 1.0, *tied, easy=easy)
                    for piece in part.pieces(windows_per_piece)]
        return samples([group], device, 1.0, *tied).packed(*packing)

    if piece_gib is not None:                     # the pieces' memory fitted first on every group held, then packed
        kept = {id(g): g for g in [*longest, widest, densest] if g is not None}.values()
        held = [one for one in (samples([g], device, 1.0, *tied) for g in kept) if one.traffic.windows is not None]
        out["piece_memory"] = piece_memory_fit(model, start, context.base, held, device)
        packing = piece_packing(out["piece_memory"], piece_gib)
        held = None
        saved(out)
    for label, groups in runs:
        if label not in ("1_widest", "1_densest") and int(label) > len(groups):
            out["updates"][label] = "fewer groups held"
            continue
        try:
            batch = [piece for group in groups for piece in cut(group)]
            rows = collate(data, device) if data_term else None
            shape = {"sentences": sum(int(p.rows.asked.shape[0]) for p in batch),
                     "rows": max(int(p.rows.asked.shape[1]) for p in batch),
                     "traffic": max(int(p.traffic.tokens.shape[2]) for p in batch),
                     **({"data_rows": int(rows.asked.shape[1])} if data_term else {})}
            _, seconds = timed(device, lambda: update_step(model, start, context.base, batch, rows))
            out["updates"][label] = {"s": seconds, "groups": len(groups), **shape, **memory(device)}
        except torch.OutOfMemoryError:
            out["updates"][label] = "out of memory"
            break
        finally:
            batch = rows = None
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            saved(out)
    return out
