"""`BaselineConfig`: every setting of one baseline run. The checkpoint stores it, and loading refuses unknown or
missing fields.

The model sizes are the two-tier base model's (the user, 2026-11-06; B22's chosen arm A: latent width 128, four layers,
four heads, feed-forward width 512, 985,005 parameters). This is MAIFormer's own rule of a fair comparison (Yoon & Lee
2025, §III-C: every model "configured with the same key hyperparameters as MAIFormer, including the latent dimension,
number of layers, and feedforward network dimension"), applied to the model under test here. The parameter counts still
differ by structure: PatchTST 798,348, iTransformer 795,656, MAIFormer 3,189,992 (its agent attention is 3 · D wide). The
paper's own sizes (D 256, three layers, feed-forward 1024) are not used. The decoder of MAIFormer halves from D to 32, as
§III-B's does from 256. The paper's schedule is kept: Adam at 1e-4, the rate × 0.1 every 50 epochs, at most 300 epochs, early stop
after 10 epochs without a better selection error.

The grid is the two-tier line's: one row every 2 s on the UTC clock. The paper predicts 2 min from 2 min of history at
6 s steps. Here (the user, 2026-11-06) the history is the two-tier model's: 9 rows, 16 s, that end at the first predicted
step (`autopilot.start.start_row`: the prior's 16 s observation). The model predicts 8 rows (16 s, as long as the
history) and is rolled on to the runway threshold (`baselines/rollout.py`): each step appends its 8 rows and keeps the
last 9 rows as the next history. PatchTST's patches are 4 rows at a stride of 2 (3 patches of the 9 rows, a 4th from
its end padding).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

#: The model names, in report order.
MODELS = ("patchtst", "itransformer", "maiformer")

#: The position variates, in tensor order: east and north in the airport frame, and geometric height MSL. Metres. The
#: models read and write them in the frame of `BaselineConfig.frame` (`frame.py`).
VARIATES = ("e_m", "n_m", "altitude_m")

#: The frames a model reads and writes its positions in (`frame.py`): ``relative`` (the user, 2026-11-06; every run before
#: 2026-11-07) and ``runway``, the landed runway's, an oracle (the user, 2026-11-07).
FRAMES = ("relative", "runway")


@dataclass(frozen=True)
class BaselineConfig:
    model: str

    # ── frame ───────────────────────────────────────────────────────────────
    frame: str = "relative"         # `FRAMES`; the frame of the model's positions (`frame.py`)

    # ── grid and scenes ─────────────────────────────────────────────────────
    step_s: float = 2.0             # the artefact's row step; checked against the data
    history_rows: int = 9           # rows up to and including the anchor (16 s)
    future_rows: int = 8            # rows after the anchor that the model predicts (16 s)
    #: Training anchors are UTC times on a multiple of this stride. Each epoch moves the phase by one step, so every
    #: 2 s anchor is trained once in ``train_anchor_stride_s / step_s`` epochs. Evaluation reads every 2 s anchor.
    train_anchor_stride_s: float = 10.0

    # ── model sizes (shared by the three models) ────────────────────────────
    d_model: int = 128
    n_heads: int = 4
    e_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    # PatchTST only
    patch_len: int = 4
    patch_stride: int = 2
    # MAIFormer only: the hidden widths of the MLP decoder, from d_model down to the future rows
    decoder_widths: tuple[int, ...] = (128, 64, 32)

    # ── training ────────────────────────────────────────────────────────────
    batch_scenes: int = 256
    learning_rate: float = 1e-4
    lr_step_epochs: int = 50
    lr_step_factor: float = 0.1
    max_epochs: int = 300
    patience_epochs: int = 10
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, not {self.model!r}")
        if self.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, not {self.frame!r}")
        if self.history_rows < 2 or self.future_rows < 1:
            raise ValueError("history_rows must be at least 2 and future_rows at least 1")
        ratio = self.train_anchor_stride_s / self.step_s
        if ratio < 1 or abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("train_anchor_stride_s must be a whole multiple of step_s")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.max_epochs < 1 or self.patience_epochs < 1 or self.batch_scenes < 1:
            raise ValueError("max_epochs, patience_epochs and batch_scenes must be at least 1")
        if self.patch_len > self.history_rows:
            raise ValueError("patch_len must not exceed history_rows")
        if self.future_rows > self.history_rows:
            raise ValueError("future_rows must not exceed history_rows: a rolled step's history is its own last rows")
        object.__setattr__(self, "decoder_widths", tuple(int(w) for w in self.decoder_widths))

    @property
    def reads_scene(self) -> bool:
        """The model reads the other aircraft of its scene (MAIFormer)."""
        return self.model == "maiformer"

    @property
    def stride_rows(self) -> int:
        """The training anchor stride in rows."""
        return int(round(self.train_anchor_stride_s / self.step_s))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["decoder_widths"] = list(self.decoder_widths)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineConfig:
        """Strict: every field present, no unknown field. A config stored before the field ``frame`` (2026-11-07) reads
        as the ``relative`` frame it was trained in (the user's standing permission of 2026-10-07: a new setting whose
        default is the old behaviour)."""
        if "frame" not in data:
            data = {**data, "frame": "relative"}
        names = {f.name for f in fields(cls)}
        if set(data) != names:
            raise ValueError(f"baseline config fields differ: missing {sorted(names - set(data))}, "
                             f"unknown {sorted(set(data) - names)}")
        return cls(**data)
