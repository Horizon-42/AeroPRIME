"""MAIFormer: the Multi-Agent Inverted Transformer (Yoon & Lee 2025, IEEE T-ITS, arXiv:2509.21004).

Paper: `docs/literature/procedure_hard_constraints/papers/yoon2025_multiagent_itransformer_tp.pdf`; notes:
`docs/literature/procedure_hard_constraints/notes_C.md` §2.9.

The model, as in the paper's §II-C to §II-D and Algorithm 1:

1. Tokenisation (eq. 3). Each variate of each aircraft is one token: its whole history of ``L`` rows goes through one
   shared linear map to ``D`` values. A scene of ``N`` aircraft with ``F`` variates gives ``N · F`` tokens. There is no
   positional encoding, because aircraft have no order.
2. ``L_enc`` layers, each of three pre-norm residual blocks (eqs. 4–6):
   - Masked multivariate attention (MMA, eq. 9): a token attends only to the tokens of its own aircraft.
   - Agent attention (AA, eqs. 10–11): the ``F`` tokens of an aircraft are joined into one agent token of width
     ``F · D``, and agent tokens attend to each other. Then the agent tokens are split back into variate tokens.
   - A feed-forward network (eq. 7), shared by all tokens: ``D → 4D → D`` with GELU.
3. An MLP decoder (eq. 12) maps each variate token to its ``S`` future values, all rows at once.

Two implementation choices, equal to the paper's maths:

- MMA. The paper's mask ``M`` is block-diagonal with one ``F × F`` block per aircraft. Attention under that mask
  equals attention over each aircraft's ``F`` tokens alone, so MMA runs as a batch of ``B · N`` small attentions.
  This costs ``N · F²`` scores instead of ``(N · F)²``.
- Padding. A batch pads scenes to the largest ``N``. Padded aircraft are masked out as KEYS of AA, so no real aircraft
  reads them. Their own outputs are computed and then ignored by the loss.

``agent_mask`` is the batch's MEMBER mask (`scenes.py`): every aircraft with a whole history at the anchor, whether or
not its future is scored. So which neighbours the model reads depends on the past only.

The decoder follows §III-B: "four linear layers with sizes 256, 128, 64 and 32, followed by a final output size of 20
(S)" at D = 256, the widths halving from D to 32. Here D is 128 (`BaselineConfig`), so the hidden widths are
``D → 128 → 64 → 32 → S`` with GELU between them (`BaselineConfig.decoder_widths`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ts_transformer.baselines.config import BaselineConfig, VARIATES


class MAIFormerLayer(nn.Module):
    """One layer: MMA, then AA, then the FFN, each a pre-norm residual block (Algorithm 1, lines 2–6)."""

    def __init__(self, n_variates: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_variates = n_variates
        agent_width = n_variates * d_model

        self.mma_norm = nn.LayerNorm(d_model)
        self.mma = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # AA projects the joined agent token with (F·D) × (F·D) matrices (eq. 11), so its norm spans F·D values.
        self.aa_norm = nn.LayerNorm(agent_width)
        self.aa = nn.MultiheadAttention(agent_width, n_heads, dropout=dropout, batch_first=True)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        """``tokens`` [B, N, F, D] → [B, N, F, D]. ``agent_mask`` [B, N] is True for a real aircraft."""
        b, n, f, d = tokens.shape

        # MMA: attention inside each aircraft (eq. 4, the block-diagonal mask of eq. 9).
        per_agent = tokens.reshape(b * n, f, d)
        x = self.mma_norm(per_agent)
        attended, _ = self.mma(x, x, x, need_weights=False)
        tokens = (per_agent + self.dropout(attended)).reshape(b, n, f, d)

        # AA: attention between aircraft over the joined agent tokens (eqs. 5, 10, 11).
        agents = tokens.reshape(b, n, f * d)
        x = self.aa_norm(agents)
        attended, _ = self.aa(x, x, x, key_padding_mask=~agent_mask, need_weights=False)
        tokens = (agents + self.dropout(attended)).reshape(b, n, f, d)

        # FFN, shared by every variate token (eqs. 6, 7).
        return tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))


class MAIFormer(nn.Module):
    """Scene in, scene out: ``history`` [B, N, L, F] → future [B, N, S, F], values of the relative frame (`frame.py`)."""

    def __init__(self, config: BaselineConfig):
        super().__init__()
        n_variates = len(VARIATES)
        self.embedding = nn.Linear(config.history_rows, config.d_model)   # eq. 3, shared by all variate tokens
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            MAIFormerLayer(n_variates, config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.e_layers)
        )
        widths = (config.d_model, *config.decoder_widths)
        decoder: list[nn.Module] = []
        for width_in, width_out in zip(widths[:-1], widths[1:]):
            decoder += [nn.Linear(width_in, width_out), nn.GELU()]
        decoder.append(nn.Linear(widths[-1], config.future_rows))
        self.decoder = nn.Sequential(*decoder)

    def forward(self, history: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        # [B, N, L, F] → one token per variate: [B, N, F, L] → [B, N, F, D]
        tokens = self.embedding_dropout(self.embedding(history.transpose(2, 3)))
        for layer in self.layers:
            tokens = layer(tokens, agent_mask)
        # [B, N, F, D] → [B, N, F, S] → [B, N, S, F]
        return self.decoder(tokens).transpose(2, 3)
