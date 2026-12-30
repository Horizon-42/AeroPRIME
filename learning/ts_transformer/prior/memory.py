"""What a speaker keeps of the rows it has encoded or said, so that it can run the model on the next row: the cache of
the time attention (`Cached`, every speaker's) or, for the experiment that measures what the cache changes, the inputs
of the rows (`Uncached`).

At a new row, each layer's time attention reads the keys and values of the earlier rows of the line. `Cached` keeps
them, one `cache.Past` for each layer, and runs the layers on the new rows only (`Prior.extend`). `Uncached` keeps no
key or value: it keeps the inputs of every row (`batch.RowTensors`) and the input of the added modules of each, runs
the model on all the rows again at each new row (`Prior.encode`) and takes the outputs of the new rows. The two give
the same outputs up to the last bits of the float sums (the attention reads the same rows in another order of
operations), and the time of a row without the cache grows with the rows before it.

**The input of the added modules without the cache.** The caller gives it row by row (`Layer.added`'s ``extra``).
`Uncached` joins the inputs of all the rows into one: None for every row (the prior alone), or an object whose class
joins such inputs along the rows, ``along_rows(parts)`` (`RowsInput`; the traffic module's `post.traffic_attention.
Traffic`). A batch that gives None for some rows and an input for others is refused.

**Copies.** `Cached` copies and joins lines as the speaker's branch points need (`copy`, `together`). An `Uncached`
speaker speaks a readout through and is never copied or joined: both refuse.

Design: prior.md §7 (D96, D304); multi_control.md (D183, D190).
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np
import torch

from ts_transformer.prior.batch import RowTensors
from ts_transformer.prior.cache import CACHE_STEP_ROWS, FRONT_ATTENTIONS, Past
from ts_transformer.prior.model import Prior


class RowsInput(Protocol):
    """An input of the added modules that `Uncached` can join along the rows (module docstring)."""

    @classmethod
    def along_rows(cls, parts: Sequence[RowsInput]) -> RowsInput:
        """The inputs ``parts`` of successive rows of one batch as the input of all their rows, in order."""


class Cached:
    """The cache of the time attention: one `Past` for each layer (``layers``). ``attention``: how the copies of a line
    read the front they hold once (`cache.FRONT_ATTENTIONS`)."""

    def __init__(self, layers: list[Past], attention: str) -> None:
        if attention not in FRONT_ATTENTIONS:
            raise ValueError(f"attention {attention!r} is none of {FRONT_ATTENTIONS}")
        self.layers, self.attention = layers, attention

    @classmethod
    def empty(cls, model: Prior, batch: int, capacity: int, attention: str) -> Cached:
        """No rows, with room for ``capacity`` rows (`Prior.no_past`)."""
        return cls(model.no_past(batch, capacity), attention)

    def extend(self, model: Prior, rows: RowTensors, extra: Any) -> tuple[torch.Tensor, torch.Tensor, Cached]:
        """``model`` on the new rows ``rows`` after the rows kept (`Prior.extend`): their h ``[B, R, d]``, their tokens
        ``[B, R, K, d]`` and the memory that holds them too. The keys and values are written into the cache in place."""
        h, tokens, layers = model.extend(rows, self.layers, extra)
        return h, tokens, Cached(layers, self.attention)

    def copy(self, indices: Sequence[int], device: torch.device | None) -> Cached:
        """The lines ``indices`` (repeats permitted) in new storage on ``device`` (this cache's when None), with one step
        of room (`Past.together`)."""
        index = torch.as_tensor(list(indices), device=self.layers[0].keys.device)
        target = self.layers[0].keys.device if device is None else torch.device(device)
        return Cached([Past.together([(p, index, 0)], CACHE_STEP_ROWS, target, self.attention) for p in self.layers],
                      self.attention)

    @staticmethod
    def together(parts: Sequence[tuple[Cached, np.ndarray, int]], room: int | None, device: torch.device,
                 spent: Cached | None) -> Cached:
        """The lines of several caches as one (`Past.together`, layer after layer), on ``device``: ``parts`` each a
        cache, its lines and its shift; ``room`` the spare rows of each line (None: one step); ``spent``: a cache of the
        parts that nothing reads after, each of its layers freed once it is copied. The attention is the first part's."""
        attention = parts[0][0].attention
        layers = []
        for layer in range(len(parts[0][0].layers)):
            layers.append(Past.together([(c.layers[layer], torch.as_tensor(i, device=c.layers[layer].keys.device), shift)
                                         for c, i, shift in parts],
                                        CACHE_STEP_ROWS if room is None else room, device, attention))
            if spent is not None:
                spent.layers[layer] = None                # copied: the spent cache's layer freed
        return Cached(layers, attention)


class Uncached:
    """The inputs of every row kept (``rows``, None before the first) and the input of the added modules given with
    each call (``extras``, in order); no cache (module docstring)."""

    def __init__(self, rows: RowTensors | None, extras: tuple[RowsInput | None, ...]) -> None:
        self.rows, self.extras = rows, extras

    @classmethod
    def empty(cls) -> Uncached:
        return cls(None, ())

    def extend(self, model: Prior, rows: RowTensors, extra: RowsInput | None
               ) -> tuple[torch.Tensor, torch.Tensor, Uncached]:
        """``model`` on every row kept and the new rows ``rows`` (`Prior.encode`): the new rows' h ``[B, R, d]`` and
        tokens ``[B, R, K, d]``, and the memory that holds them too."""
        every = rows if self.rows is None else self.rows.followed_by(rows)
        extras = (*self.extras, extra)
        h, tokens = model.encode(every, _along_rows(extras))
        new = rows.present.shape[1]
        return h[:, -new:], tokens[:, -new:], Uncached(every, extras)

    def copy(self, indices: Sequence[int], device: torch.device | None) -> Uncached:
        raise ValueError("an uncached speaker is not copied: it speaks a readout through (module docstring)")

    @staticmethod
    def together(parts: Sequence[tuple[Uncached, np.ndarray, int]], room: int | None, device: torch.device,
                 spent: Uncached | None) -> Uncached:
        raise ValueError("an uncached speaker is not joined: it speaks a readout through (module docstring)")


def _along_rows(extras: Sequence[RowsInput | None]) -> RowsInput | None:
    """The inputs of the added modules of successive calls as one (module docstring)."""
    given = [extra is not None for extra in extras]
    if not any(given):
        return None
    if not all(given):
        raise ValueError("an input of the added modules for some rows and none for others: the rows cannot be joined")
    return type(extras[0]).along_rows(extras)
