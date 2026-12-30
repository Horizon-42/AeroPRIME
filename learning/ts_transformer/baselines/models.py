"""The three baselines behind one scene interface::

    model(history: [B, N, L, F], agent_mask: [B, N]) -> future: [B, N, S, F]

All tensors are values of the relative frame (`frame.py`): inputs relative to an origin, outputs displacements from
each aircraft's last observed row. ``F`` = 3 variates (`config.VARIATES`).

- ``patchtst`` and ``itransformer`` are single-aircraft models: the vendored upstream code (`backbone/vendor/`, byte
  for byte as published) runs on each member alone. At evaluation the other aircraft never reach its output. In
  training PatchTST's BatchNorm pools its statistics over every series of the batch, as upstream does.
- ``maiformer`` reads the whole scene (`maiformer.py`).

The vendored constructors read their settings off an attribute namespace. `_itransformer_settings` and
`_patchtst_settings` build it from `BaselineConfig`. Their own instance normalisation (iTransformer ``use_norm``,
PatchTST ``revin``) stays off: the relative frame removes the absolute position for all three models alike, and the
runway frame keeps the position relative to the landed runway, which a normalisation would remove.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from ts_transformer.backbone.vendor.itransformer import Model as VendoredITransformer
from ts_transformer.backbone.vendor.patchtst import Model as VendoredPatchTST
from ts_transformer.baselines.config import BaselineConfig, VARIATES
from ts_transformer.baselines.maiformer import MAIFormer


def _itransformer_settings(config: BaselineConfig) -> SimpleNamespace:
    return SimpleNamespace(
        seq_len=config.history_rows, pred_len=config.future_rows,
        d_model=config.d_model, n_heads=config.n_heads, e_layers=config.e_layers, d_ff=config.d_ff,
        dropout=config.dropout, activation="gelu",
        use_norm=False, output_attention=False, factor=1, class_strategy="projection",
        embed="timeF", freq="h",   # read by the constructor, unused on the inverted path
    )


def _patchtst_settings(config: BaselineConfig) -> SimpleNamespace:
    return SimpleNamespace(
        enc_in=len(VARIATES), seq_len=config.history_rows, pred_len=config.future_rows,
        d_model=config.d_model, n_heads=config.n_heads, e_layers=config.e_layers, d_ff=config.d_ff,
        dropout=config.dropout, fc_dropout=config.dropout, head_dropout=0.0,
        patch_len=config.patch_len, stride=config.patch_stride, padding_patch="end",
        individual=False, revin=False, affine=False, subtract_last=False, decomposition=False, kernel_size=25,
    )


class SingleAircraft(nn.Module):
    """Runs a per-aircraft forecaster ``[M, L, F] -> [M, S, F]`` on every member of a scene batch.

    ``agent_mask`` is the batch's member mask. Padded slots are not run; their output rows are zero."""

    def __init__(self, forecaster: nn.Module, future_rows: int):
        super().__init__()
        self.forecaster = forecaster
        self.future_rows = future_rows

    def forward(self, history: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        b, n, _, f = history.shape
        predicted = self.forecaster(history[agent_mask])                    # [M, S, F]
        out = history.new_zeros(b, n, self.future_rows, f)
        out[agent_mask] = predicted
        return out


class _ITransformer(nn.Module):
    """The vendored iTransformer with its four-argument call reduced to one (no covariate tokens)."""

    def __init__(self, config: BaselineConfig):
        super().__init__()
        self.inner = VendoredITransformer(_itransformer_settings(config))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x, None, None, None)


def build_model(config: BaselineConfig) -> nn.Module:
    """The scene model named by ``config.model``."""
    if config.model == "maiformer":
        return MAIFormer(config)
    if config.model == "itransformer":
        return SingleAircraft(_ITransformer(config), config.future_rows)
    if config.model == "patchtst":
        return SingleAircraft(VendoredPatchTST(_patchtst_settings(config), act="gelu"), config.future_rows)
    raise ValueError(f"unknown baseline model {config.model!r}")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
