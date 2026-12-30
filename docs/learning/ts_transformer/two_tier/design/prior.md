# The prior (Tier 1)

**Summary.** The prior $P_\Theta$ is a decoder-only Transformer over the instruction steps of one aircraft. At each
step $i$ it embeds the aircraft's state, the instructions in force and the runway geometry, passes the embedding
through $L$ layers — causal self-attention over the aircraft's own steps, Traffic Attention over the other aircraft,
Joint Control Attention over the other commanded aircraft, and a feed-forward network — and decodes the five
primitives one after the other under the feasibility masks. The thesis describes it in Methodology, "Model
Architecture" (`sec:model-arch` to `mtd:decoding`), and Implementation, "Core Model Implementation".

$$
P_\Theta(u_i \mid \cdot) = \prod_{q \in \mathcal{Q}}
\mathrm{softmax}\big(\mathrm{Head}_q(\mathbf{h}_i^{(L)}, u_i^{<q}) + \mathbf{M}_i^{q}\big)\big[u_i^{q}\big]
$$

The chosen size is configuration A: $d_{\mathrm{model}} = 128$, $L = 4$ layers, 4 heads of width 32, feed-forward width
512 (`campaign/prior_choice.py`). `PriorConfig`'s defaults are configuration C (192, 4, 6, 768).

Paths are relative to `learning/ts_transformer/`.

---

## 1 Inputs

At step $i$ the prior reads four groups of inputs (`prior/inputs.py`, `prior/batch.py`). Every input is a physical value
divided by a fixed constant in SI units, or passed through $\operatorname{asinh}$; no input is scaled by a statistic of
the data.

**Kinematic state $\boldsymbol\kappa_i$** (4 features, code `own`). Position and heading are not here; they enter through
the runway vectors.

| # | Feature | Normalisation |
|---|---|---|
| 1 | height above the airport, $h_i - E$ | / 1 km |
| 2 | ground speed $v_i$, from the displacement over $\delta = 2\ \mathrm{s}$ | / 100 m/s |
| 3 | vertical rate $w_i$, over the same 2 s | / 10 m/s |
| 4 | unknown-motion flag $m_i$: 1 at the first step, else 0 (features 2 and 3 are 0 there) | — |

**Instructions in force $\bar u_i$**, the time since each was issued $\mathbf a_i$, and the go-around flag $g_i$.
$\mathbf a_i$ has one value per primitive, the seconds since its value in force was issued ("unchanged" does not reset
it, nor does a go-around reset the runway's), normalised as $\log(1 + t/2\,\mathrm{s})/5$. The heading in force enters
as $(\sin\bar\psi_i, \cos\bar\psi_i)$, relative to the course of the runway in force, because a change of runway moves
it off the 5° grid.

**Runway vector $\mathbf c_i^k$** of each candidate runway $k$ (6 features, code `candidates`): the aircraft in the
frame of the runway.

| # | Feature | Normalisation |
|---|---|---|
| 1 | distance to the threshold $d_{i,k}$ | $\operatorname{asinh}(\cdot/1\ \mathrm{km})$ |
| 2 | cross-track offset $y_{i,k}$ | $\operatorname{asinh}(\cdot/100\ \mathrm{m})$ |
| 3 | height above the threshold $h_i - z_k$ | / 1 km |
| 4, 5 | track angle error $\sin(\chi_i - \psi_k)$, $\cos(\chi_i - \psi_k)$ (0 where the motion is unknown) | — |
| 6 | height above the published glidepath, $\Delta h_{i,k} - g_k(d_{i,k})$ with earth curvature | $\operatorname{asinh}(\cdot/100\ \mathrm{m})$ |

**Traffic features $\mathbf o_{i,j}$** of each other aircraft $j$ at the step (20 features, code `TOKEN_FEATURES`,
`post/edges.py`): the runway relation of the pair (one-hot of 5: same, single, dependent, independent, unrelated; all 0
when a runway is not in force), the in-trail distance and a no-trail flag, the required horizontal separation of the
pair, the relative position ahead and left, the height difference, the closing rate, the time to the closest approach
(clipped to 120 s) and the miss distances there, the other aircraft's unknown-motion flag, ground speed, vertical rate
and relative track. Distances are $\operatorname{asinh}(\cdot/3\ \mathrm{NM})$, heights / 1 km, speeds / 100 m/s.

## 2 Embedding

$$
\mathbf h_i^{(0)} = \mathbf x_i + \mathrm{AttnPool}\big(\mathbf x_i, \{\mathbf z_i^k\}_{k=1}^K\big), \qquad
\mathbf x_i = \mathbf W_{\mathrm{cont}}[\boldsymbol\kappa_i; \mathbf a_i; g_i; \sin\bar\psi_i; \cos\bar\psi_i]
  + \sum_{q \in \{\mathrm{alt},\mathrm{fpa},\mathrm{spd}\}} \mathbf E_q[\bar u_i^q] + \mathbf r_i
$$

- $\mathbf W_{\mathrm{cont}}$ is one linear layer over the 12 continuous inputs (`Prior.state`).
- $\mathbf E_q$ are lookup tables of the altitude, angle and speed in force (`in_force`); index 0 is "none yet".
- The runway tokens $\mathbf z_i^k = \mathrm{MLP}(\mathbf c_i^k)$ (linear, GELU, linear; shared by all runways; padded
  slots are 0). $\mathrm{AttnPool}$ is one-head attention from $\mathbf x_i$ to the valid tokens (`CandidatePool`): its
  output has one size for any number of runways and does not depend on their order.
- The runway term $\mathbf r_i = \mathbf W_r \mathbf z_i^{\bar u_i^{\mathrm{rwy}}}$ when a runway is in force, else the
  learned vector $\mathbf r_0$ (`no_runway`). A go-around keeps the runway in force, so $\mathbf r_0$ occurs only before
  the first runway value.

## 3 Layers

Each of the $L$ layers is pre-norm and residual:

$$
\tilde{\mathbf h}_i = \mathbf h_i + \mathrm{C\text{-}Attn}(\mathbf h_{\le i}), \quad
\hat{\mathbf h}_i = \tilde{\mathbf h}_i + \mathrm{T\text{-}Attn}(\tilde{\mathbf h}_i, \mathcal N_i)
  + \mathrm{J\text{-}Attn}(\tilde{\mathbf h}_i, \mathcal W_i), \quad
\mathbf h_i' = \hat{\mathbf h}_i + \mathrm{FFN}(\hat{\mathbf h}_i)
$$

A final layer norm follows the last layer, before the heads.

- **Causal self-attention** (C-Attn, `Layer`): multi-head attention over the aircraft's own steps up to $i$. RoPE
  rotates the queries and keys by the time of each step in seconds (base 10 000), not by the step index, so a score
  depends on the time difference alone and means the same at every $\Delta$.
- **Traffic Attention** (T-Attn, `post/traffic_attention.py`): the step's hidden state attends to the tokens of the
  other aircraft at the same step. The tokens come from the traffic features through a two-layer MLP (20 → 64 → $d$)
  shared by all layers, so they are computed once per step. 4 heads; the query is layer-normed, the tokens are not.
  Its output is 0 when there is no other aircraft. Its output projection starts at 0, so a new module changes nothing
  until it is trained.
- **Joint Control Attention** (J-Attn, `multi/joint.py`): in a window with several commanded aircraft, the step's
  hidden state attends to the hidden states of the other commanded aircraft at the same step (4 heads, never to
  itself). It lets each aircraft see what the prior is about to say to the others. Its output projection also starts at
  0.
- **FFN**: linear, GELU, dropout, linear (width 512).

T-Attn and J-Attn are off in pre-training (no other aircraft) and are trained only in post-training.

## 4 Constrained decoding

The heads decode the primitives in the order of $\mathcal Q$; each head reads the final hidden state plus the embedding
of the values already chosen at this step ($u_i^{<q}$).

- **Runway.** The logits are $[\boldsymbol\eta^{\mathrm{fix}}; \boldsymbol\eta^{\mathrm{cand}}]$: two from a linear layer
  ("unchanged", "go-around") and $K$ from the hidden state's scaled dot product with the runway tokens. Padded runway
  slots are $-\infty$. The chosen runway is embedded from its token, or from a table for "unchanged" and "go-around".
- **Heading, altitude, angle, speed.** Each is a linear layer over its classes; the chosen value is added from a lookup
  table before the next head.

The feasibility masks $\mathbf M_i^q$ are 0 for an allowed value and $-\infty$ otherwise. The model's own masks: at the
first predicted step, "unchanged" in every column and "go-around"; padded runways. When the prior *speaks* (the speaker,
`prior/speaker.py`, in free generation and in post-training) it adds:

- the procedure masks on the altitude and angle columns (`vocabulary.md` §4);
- the masks of the caller: the go-around bound (at most 2 go-arounds) and the speed mask of post-training (`training.md`
  §5), fixed for the row before it is drawn; and the caller's masks by column (`ColumnMasks`, the separation mask of
  post-training, `training.md` §5): after the runway value, before each later column, the caller is given the values
  drawn so far in the row and the masks of that column, and its mask is and-ed with them; the recorded masks include
  it, so a drawn value's log-probability is the one it was drawn under;
- the grammar (`vocabulary.md` §3): a value only where some values of the later columns can complete a valid step.

The speaker draws each value by the inverse-transform draw with a uniform number that the caller gives, one per
aircraft and column. An aircraft's instructions so depend only on its own numbers and inputs, and a run can be drawn
again exactly.

## 5 Key–value cache

In closed-loop generation the prior encodes one step at a time. Each layer keeps the keys and values of the steps already
encoded (`prior/cache.py`, `Past`): tensors of shape [aircraft, heads, room, head width] with a mask of the rows written.
The room grows by 64 rows (256 s at $\Delta = 4\ \mathrm{s}$). A key is stored after its RoPE rotation by its own time and
is never rotated again; the query of a new step is rotated by its time. In pre-training (teacher forcing) the whole
sequence is encoded in one pass, without a cache. Tests check that step-by-step encoding equals one-pass encoding, that
a cache that grows gives the same rows, that a shift of all times changes nothing, and that a permutation of the
candidates only permutes the runway scores.

For the measurement of the cache only (`experiments/kv_cache.py`), a speaker runs without it (`Speaker(…,
cache=False)`, passed on by the speaking and window loops): it keeps the inputs of every row, and the input of the
traffic modules of each, and runs the model on all of them at each row, taking the new row's outputs
(`prior/memory.py` `Uncached`; the default `Cached` is the cache above). The two are equal to the last bits of the float
sums; the readout speaks one model twice with the same random numbers and compares the words, the outcomes and the time.
An uncached speaker is never copied or joined.

## 6 The checkpoint and its identity

A checkpoint (`ts-prior-checkpoint-v10`, `prior/checkpoint.py`) holds the weights and the identity of the instruction
artefact it was trained on: the spec, the day split, the candidate table, $\Delta$, the digests of the sequence and
signal files, and the selection of the sequences. A checkpoint opens only on the same meaning of the words and inputs
and the same day split; anything else is refused by what differs. `open_prior` opens a trained prior with its record,
its checkpoint and its procedure masks.

## 7 Public interface

- `Prior`, `PriorConfig` (`prior/model.py`); `Prior.extend` encodes the next step with the cache.
- `Speaker` (`prior/speaker.py`): constrained decoding, `Permitted` (the masks of a drawn step), `draw`, `ColumnMasks`
  (a caller's masks by column).
- `train.masked_log_probability`: the log-probability of drawn values under the masks they were drawn under;
  `train.RecordMasks` and `train.log_probability_under` the same in two steps, the masks read once for several models
  that score the same rows (the post-training pass: the model, its pass start, the base).
- The batch format (`prior/batch.py`): `OWN_FEATURES`, `CANDIDATE_FEATURES`, the rows of a sequence.
- The checkpoint (`prior/checkpoint.py`): `save_checkpoint`, `load_checkpoint`, `open_prior`, the claims of a
  validation read; a run's record without its weights (`run_config`) and the settings it trained with
  (`trained_settings`), which the Training sets of every stage name.

## 8 Key code

| What | Where |
|---|---|
| The network (embedding, layers, heads) | `prior/model.py` (`Prior` :231, `Layer` :142, `CandidatePool` :212) |
| RoPE by time | `prior/model.py:114` (`rope_angles`) |
| The input features and their scales | `prior/inputs.py:36`, `prior/batch.py:51` |
| The traffic features | `post/edges.py:62` (`TOKEN_FEATURES`) |
| Traffic Attention | `post/traffic_attention.py` |
| Joint Control Attention | `multi/joint.py` |
| The speaker and its masks | `prior/speaker.py:227` (`Speaker`), `:115` (`ColumnMasks`) |
| The cache | `prior/cache.py:57` (`Past`) |
| With or without the cache | `prior/memory.py` (`Cached`, `Uncached`, `RowsInput`); `post/traffic_attention.py` (`Traffic.along_rows`) |
| The checkpoint | `prior/checkpoint.py` |
| The sizes A–E | `campaign/prior_choice.py:36` |
