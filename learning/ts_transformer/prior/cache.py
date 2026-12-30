"""The prior's cache of the time attention (C-Attn): each layer's rotated keys and values of the instruction steps drawn
(`Past`), the rows that the copies of a branch point share stored once (`Front`), and how a line reads them (`COPIED`,
`MERGED`).

Design: prior.md §7; multi_control.md (D153).
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
import torch
from torch.nn import functional


#: The number of rows by which a speaker's cache grows when it is full (64 rows = 256 s at 4 s a row). The attention
#: reads only the rows written, so the spare room changes no result.
CACHE_STEP_ROWS = 64


#: How a line reads a front that it shares with other lines (`Past.attend`). `COPIED`: the front is copied to each
#: line, one layer at a time; the result is the same, bit for bit, as for a line that holds all its rows. `MERGED`:
#: the front is read once for all its lines, and the scores of the front and of the line's own rows are normalised
#: together; there is no copy, but the last bits of a sum can differ.
COPIED, MERGED = "copied", "merged"


FRONT_ATTENTIONS = (COPIED, MERGED)


class Front(NamedTuple):
    """The first `start` rows that the continuations of a branch point share, stored once.

    At a branch point the speaker copies a window K times (K = 4) and speaks each copy on with other random draws.
    Before the branch point the K copies are the same, so their cached keys and values of those rows are the same.
    Without a front each copy holds them: K times the memory. With a front the cache holds them once, and each copy
    holds only the rows it says after the branch point.

    A line (one aircraft of one copy) that has no copy gets a front of its own. So every line uses one front: B lines
    use F fronts (F <= B). Example: a window of 3 aircraft, copied 4 times, has B = 12 lines. The 4 copies of one
    aircraft use one front, so F = 3. Training and plain speaking have no copies and no front (`Past.front` is None).

    ``runs`` is for the `MERGED` attention. It reads the lines of a front in one batched product, which needs the same
    number of lines n for every front in the product. ``runs`` has one group for each n: (the first front of the group,
    n, the lines of the group's fronts, front after front). The groups follow each other in front order, the largest n
    first. In the example there is one group, with n = 4.
    """

    keys: torch.Tensor      # [F, heads, start, head]: the rotated keys of the front's rows
    values: torch.Tensor    # [F, heads, start, head]: the values of the front's rows
    present: torch.Tensor   # [F, start] bool: which rows of the front exist
    of: torch.Tensor        # [B] int: the front that each line uses
    runs: tuple[tuple[int, int, torch.Tensor], ...]


class Past(NamedTuple):
    """The cache of one layer for B lines: the rotated keys and values of the time attention.

    A line is one aircraft's sequence of rows (one item of the batch). Its time attention reads only its own rows.
    The rows of a line are in two places:

    - The first `start` rows are in ``front``, shared with the copies of the line. None: no copies, `start` is 0.
    - The other rows are in ``keys`` and ``values`` ``[B, heads, room, head]`` and ``present`` ``[B, room]``. Row
      ``start + j`` of the line is at index ``j``. The indexes up to ``rows - start`` are written; the rest of
      ``room`` is spare.

    Example: a line has 250 rows and its branch point is at row 200. Then `start` is 200 and ``rows`` is 250. The 50
    rows after the branch point are at indexes 0 to 49.

    ``kin`` and ``kin_rows`` ``[B]`` say which lines are copies of one another. Lines with the same ``kin`` are
    copies. ``kin_rows[i]`` is the number of leading rows that line i has in common with its copies (the rows up to
    the branch point). `together` uses them to choose `start`. ``attention`` (`COPIED` or `MERGED`) is how `attend`
    reads the front.

    The tensors are written in place. To branch, make new storage with `together`: two extends from the same `Past`
    overwrite each other's rows. A gradient cannot flow back through an extend that a later one overwrote. The speaker
    extends without gradients, and training encodes a whole sentence at once."""

    keys: torch.Tensor
    values: torch.Tensor
    present: torch.Tensor
    rows: int
    front: Front | None
    kin: np.ndarray
    kin_rows: np.ndarray
    attention: str

    @property
    def start(self) -> int:
        """The rows of each line's front."""
        return 0 if self.front is None else self.front.keys.shape[2]

    def grown(self, capacity: int) -> Past:
        """The same rows with room for ``capacity`` own rows in each line (new storage). A line that outgrows its room
        is moved, never cut. The front does not change."""
        extra = capacity - self.keys.shape[2]
        pad = self.keys.new_zeros((*self.keys.shape[:2], extra, self.keys.shape[3]))
        return self._replace(keys=torch.cat((self.keys, pad), dim=2), values=torch.cat((self.values, pad), dim=2),
                             present=torch.cat((self.present, self.present.new_zeros((self.present.shape[0], extra))),
                                               dim=1))

    def attend(self, q: torch.Tensor, dropout_p: float) -> torch.Tensor:
        """The time attention ``[B, heads, R, head]`` for the queries ``q`` of the last R rows written. A row reads the
        rows of its line that are present and not after it, and itself.

        Without a front, one attention reads the line's own rows. With a front: `COPIED` copies the front to each line
        for this layer and reads one attention for each line, as for a line that holds all its rows (the same tensors,
        bit for bit). `MERGED` reads each front once for all its lines (`Front.runs`) and reads the own rows of each
        line apart; the scores of both are normalised together and the values are summed. There is no copy, but the
        order of the sums differs, so the last bits can differ."""
        # Thesis eq:c-attn (Eq. 4.8): ``own`` is the set J_i of each query row i, the rows j ≤ i that are present plus
        # i itself; the attention below is softmax over J_i of q_i^h · k_j^h / √d_k, applied to v_j^h
        count = q.shape[2]
        start, written = self.start, self.rows - self.start
        steps = torch.arange(start, self.rows, device=q.device)
        queries = steps[-count:, None]
        own = (steps[None, :] <= queries) & (self.present[:, None, :written] | (steps[None, :] == queries))
        keys, values = self.keys[:, :, :written], self.values[:, :, :written]
        if self.front is None:
            return functional.scaled_dot_product_attention(q, keys, values, attn_mask=own[:, None],
                                                           dropout_p=dropout_p)
        if dropout_p:
            raise ValueError("a front held once is read without dropout (the speaker reads in eval mode)")
        front = self.front
        # every row of a front is before the rows written: a query reads the front rows that are present
        allowed = torch.cat((front.present.index_select(0, front.of)[:, None, :].expand(-1, count, -1), own), dim=2)
        if self.attention == COPIED:
            whole = []
            for held, mine in ((front.keys, keys), (front.values, values)):
                line = held.new_empty((len(front.of), held.shape[1], self.rows, held.shape[3]))
                torch.index_select(held, 0, front.of, out=line[:, :, :start])
                line[:, :, start:] = mine
                whole.append(line)
            return functional.scaled_dot_product_attention(q, *whole, attn_mask=allowed[:, None])
        batch, heads, _, head = q.shape

        def by_front(x: torch.Tensor, n: int, lines: torch.Tensor) -> torch.Tensor:
            """``x`` [B, heads, R, w] of a run's lines as [its fronts, heads, n R, w]: a front's lines one after another."""
            fronts = len(lines) // n
            return x.index_select(0, lines).view(fronts, n, heads, count, -1).transpose(1, 2).reshape(
                fronts, heads, n * count, -1)

        def by_line(x: torch.Tensor, n: int) -> torch.Tensor:
            """`by_front` undone: [fronts, heads, n R, w] → [the run's lines, heads, R, w]."""
            fronts = x.shape[0]
            return x.view(fronts, heads, n, count, -1).transpose(1, 2).reshape(fronts * n, heads, count, -1)

        scores = q.new_empty((batch, heads, count, self.rows))
        for first, n, lines in front.runs:
            held = front.keys[first:first + len(lines) // n]
            scores[:, :, :, :start].index_copy_(0, lines, by_line(by_front(q, n, lines) @ held.transpose(-1, -2),
                                                                  n))
        scores[:, :, :, start:] = q @ keys.transpose(-1, -2)
        weights = torch.softmax((scores * head ** -0.5).masked_fill(~allowed[:, None], float("-inf")), dim=-1)
        out = weights[:, :, :, start:] @ values
        for first, n, lines in front.runs:
            held = front.values[first:first + len(lines) // n]
            out.index_add_(0, lines, by_line(by_front(weights[:, :, :, :start], n, lines) @ held, n))
        return out

    def _read(self, lines: torch.Tensor, first: int, last: int, keys: torch.Tensor, values: torch.Tensor,
              present: torch.Tensor) -> None:
        """Write the rows [first, last) of the lines ``lines`` into ``keys``, ``values`` and ``present``.

        The three are views of the rows of these lines, in order. A row inside the front is read from the front, any
        other row from the line's own rows. ``lines`` is on this past's device. When the output is on the same device,
        `torch.index_select` writes straight into it, with no copy between."""
        start = self.start
        pieces = []
        if first >= last:
            return
        if first < start:
            pieces.append((self.front.keys, self.front.values, self.front.present, self.front.of.index_select(0, lines),
                           first, min(last, start), 0))
        if last > start:
            pieces.append((self.keys, self.values, self.present, lines, max(first, start) - start, last - start,
                           max(start - first, 0)))
        for held_keys, held_values, held_present, index, a, b, at in pieces:
            into = slice(at, at + b - a)
            for held, out in ((held_keys, keys[:, :, into]), (held_values, values[:, :, into])):
                if out.device == held.device:
                    torch.index_select(held[:, :, a:b], 0, index, out=out)
                else:
                    out.copy_(torch.index_select(held[:, :, a:b], 0, index))
            if present.device == held_present.device:
                torch.index_select(held_present[:, a:b], 0, index, out=present[:, into])
            else:
                present[:, into] = torch.index_select(held_present[:, a:b], 0, index)

    @staticmethod
    def together(parts: Sequence[tuple[Past, torch.Tensor, int]], room: int, device: torch.device,
                 attention: str) -> Past:
        """Join the lines of several pasts into one past, in new storage on ``device``.

        ``parts`` is a list of (past, lines, shift). ``lines`` ``[K]`` are the lines taken from the past (repeats are
        allowed; on the past's device). ``shift`` is the number of rows by which the part moves later; below 0 the
        first rows are left out, and none of the part's lines has them present. After the shift, the rows written of
        every part end at one row. A line reads the same as before: its present rows are the same rows at the same
        times (the rotation uses a row's time, not its place), and the rows moved in before them are not present.
        ``room`` is the number of spare rows that each line keeps.

        **The front.** A line taken more than once and its copies are a kin: they are the same up to every row
        written. Lines of one kin in a part, each taken once, stay a kin up to the rows moved. The front has the
        number of rows S that makes the past smallest. A front of S rows is held once for each kin of two lines or more
        that are the same up to S rows or more, and once for each other line. Each line holds its own rows from S on.
        ``attention`` is how the lines read their front (`FRONT_ATTENTIONS`)."""
        if attention not in FRONT_ATTENTIONS:
            raise ValueError(f"attention {attention!r} is none of {FRONT_ATTENTIONS}")
        ends = {past.rows + shift for past, _, shift in parts}
        if len(ends) != 1:
            raise ValueError(f"the parts' rows, moved, end at the rows {sorted(ends)}, not one")
        (rows,) = ends
        # each line's kin (a label unique over the parts) and the rows it is the same as its kin to
        label, same, offset = [], [], 0
        for past, index, shift in parts:
            lines = index.cpu().numpy()
            copies = np.bincount(lines, minlength=len(past.kin))[lines] > 1
            label.append(np.where(copies, offset + lines, offset + len(past.kin) + past.kin[lines]))
            same.append(np.where(copies, rows, np.clip(past.kin_rows[lines] + shift, 0, rows)))
            offset += 2 * len(past.kin)
        kins, kin, members = np.unique(np.concatenate(label), return_inverse=True, return_counts=True)
        kin_rows = np.concatenate(same).astype(np.int64)
        kin_same = np.zeros(len(kins), dtype=np.int64)
        kin_same[kin] = kin_rows
        batch = len(kin)

        def held(s: int) -> int:                         # the rows held with a front of s rows, room aside
            fronts = int(np.where((members > 1) & (kin_same >= s), 1, members).sum())
            return fronts * s + batch * (rows - s)

        start = min(sorted({0, *kin_same[members > 1].tolist()}), key=held)
        like = parts[0][0].keys
        heads, head = like.shape[1], like.shape[3]
        keys = like.new_zeros((batch, heads, rows - start + room, head), device=device)
        values = torch.zeros_like(keys)
        present = torch.zeros((batch, rows - start + room), dtype=torch.bool, device=device)
        part_of = np.concatenate([np.full(len(index), p) for p, (_, index, _) in enumerate(parts)])
        line_of = np.concatenate([index.cpu().numpy() for _, index, _ in parts])
        at = 0
        for past, index, shift in parts:                 # each line's own rows
            lines = slice(at, at + len(index))
            first = max(start, shift)
            past._read(index, first - shift, rows - shift, keys[lines, :, first - start:rows - start],
                       values[lines, :, first - start:rows - start], present[lines, first - start:rows - start])
            at += len(index)
        front = None
        if start:
            # a front for each kin that shares one, and for each other line; the fronts of as many lines in a run
            unit = np.where(((members > 1) & (kin_same >= start))[kin], kin, len(kins) + np.arange(batch))
            _, of, lines_of = np.unique(unit, return_inverse=True, return_counts=True)
            order = np.argsort(-lines_of, kind="stable")              # the fronts by their lines, most first
            place = np.empty_like(order)
            place[order] = np.arange(len(order))
            of = place[of]
            counts = lines_of[order]
            by_front = np.argsort(of, kind="stable")                 # the lines, front after front
            first_line = by_front[np.concatenate(([0], np.cumsum(counts)[:-1]))]
            front_keys = like.new_zeros((len(order), heads, start, head), device=device)
            front_values = torch.zeros_like(front_keys)
            front_present = torch.zeros((len(order), start), dtype=torch.bool, device=device)
            for p, (past, _, shift) in enumerate(parts):
                mine = np.flatnonzero(part_of[first_line] == p)
                if not len(mine):
                    continue
                index = torch.as_tensor(line_of[first_line[mine]], device=past.keys.device)
                into = torch.as_tensor(mine, device=device)
                first = max(0, shift)
                k = like.new_zeros((len(mine), heads, start, head), device=device)
                v, pr = torch.zeros_like(k), torch.zeros((len(mine), start), dtype=torch.bool, device=device)
                past._read(index, first - shift, start - shift, k[:, :, first:], v[:, :, first:], pr[:, first:])
                front_keys.index_copy_(0, into, k)
                front_values.index_copy_(0, into, v)
                front_present.index_copy_(0, into, pr)
            runs, f, at = [], 0, 0
            for n in sorted(set(counts.tolist()), reverse=True):
                fronts = int((counts == n).sum())
                runs.append((f, n, torch.as_tensor(by_front[at:at + fronts * n], device=device)))
                f, at = f + fronts, at + fronts * n
            front = Front(front_keys, front_values, front_present, torch.as_tensor(of, device=device), tuple(runs))
        return Past(keys, values, present, rows, front, kin.astype(np.int64), kin_rows, attention)

    @classmethod
    def nothing(cls, batch: int, heads: int, head: int, capacity: int, like: torch.Tensor) -> Past:
        """A past with no rows and room for ``capacity`` rows. ``like`` gives the device and dtype. Every line is its
        own kin, and there is no front."""
        return cls(like.new_zeros((batch, heads, capacity, head)), like.new_zeros((batch, heads, capacity, head)),
                   torch.zeros((batch, capacity), dtype=torch.bool, device=like.device), 0, None,
                   np.arange(batch, dtype=np.int64), np.zeros(batch, dtype=np.int64), COPIED)
