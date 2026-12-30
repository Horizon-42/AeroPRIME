# The prior (Tier 1)

**Summary.** The prior $P_\Theta$ is a decoder-only Transformer over the instruction steps of one aircraft. At each
step $i$ it embeds the aircraft's state, the words in force and the runway geometry, passes the embedding through $L$
layers — causal self-attention over the aircraft's own steps, Traffic Attention over the other aircraft, Joint Control
Attention over the other commanded aircraft, and a feed-forward network — and decodes the four primitives one after the
other under the feasibility masks. After each class of the heading, altitude and speed columns, a position head gives
the position in the class's band. The thesis describes it in Methodology, "Model Architecture" (`sec:model-arch` to
`mtd:decoding`), and Implementation, "Core Model Implementation".

$$
P_\Theta(u_i \mid \cdot) = \prod_{q \in \mathcal{Q}}
\mathrm{softmax}\big(\mathrm{Head}_q(\mathbf{h}_i^{(L)}, u_i^{<q}) + \mathbf{M}_i^{q}\big)\big[c_i^{q}\big]
\cdot \pi_i^q(\text{said}_i^q)\, f_i^q(p_i^q)
$$

with $c_i^q$ the class, $\pi_i^q$ the probability of "a new position is said" and $f_i^q$ the position's density
(§4; the runway column has neither).

The chosen size is configuration A: $d_{\mathrm{model}} = 128$, $L = 4$ layers, 4 heads of width 32, feed-forward width
512 (`campaign/prior_choice.py` `CONFIGURATIONS`; each configuration's learning rate by a range test). `PriorConfig`'s
defaults are configuration C (192, 4, 6, 768).

Paths are relative to `learning/ts_transformer/`.

---

## 1 Inputs

At step $i$ the prior reads four groups of inputs (`prior/inputs.py`, `prior/batch.py`). Every input is a physical value
divided by a fixed constant in SI units, or passed through $\operatorname{asinh}$; no input is scaled by a statistic of
the data.

**Kinematic state $\boldsymbol\kappa_i$** (4 features, `OWN_FEATURES`). Position and heading are not here; they enter
through the runway vectors.

| # | Feature | Normalisation |
|---|---|---|
| 1 | height above the airport, $h_i - E$ | / 1 km |
| 2 | ground speed $v_i$, from the displacement over $\delta = 2\ \mathrm{s}$ | / 100 m/s |
| 3 | vertical rate $w_i$, over the same 2 s | / 10 m/s |
| 4 | unknown-motion flag $m_i$: 1 at the first step, else 0 (features 2 and 3 are 0 there) | — |

**Words in force $\bar u_i$**, the time since each column's word $\mathbf a_i$, and the go-around flag $g_i$.
$\mathbf a_i$ has one value per primitive, the seconds since its word was last said (a class or a position), normalised
as $\log(1 + t/2\,\mathrm{s})/5$. The heading in force enters as $(\sin\bar\psi_i, \cos\bar\psi_i)$ of its exact value
(class and position), relative to the course of the runway in force. The altitude and speed classes in force enter as
embeddings (`IN_FORCE_WORDS`). The positions in force of the heading, altitude and speed columns enter beside the own
state (0 before the first). The altitude value in force is an angle (an angle class) or a level $T$ (a level class):
both are what the executor is flying now.

**Runway vector $\mathbf c_i^k$** of each candidate runway $k$ (8 features under the variant `wind`,
`CANDIDATE_FEATURES` + `WIND_FEATURES`): the aircraft in the frame of the runway.

| # | Feature | Normalisation |
|---|---|---|
| 1 | distance to the threshold $d_{i,k}$ | $\operatorname{asinh}(\cdot/1\ \mathrm{km})$ |
| 2 | cross-track offset $y_{i,k}$ | $\operatorname{asinh}(\cdot/100\ \mathrm{m})$ |
| 3 | height above the threshold $h_i - z_k$ | / 1 km |
| 4, 5 | direction of motion less the course, $\sin(\chi_i - \psi_k)$, $\cos(\chi_i - \psi_k)$ (0 where the motion is unknown) | — |
| 6 | height above the published glidepath, $\Delta h_{i,k} - g_k(d_{i,k})$ with earth curvature | $\operatorname{asinh}(\cdot/100\ \mathrm{m})$ |
| 7, 8 | headwind and crosswind along the runway at the aircraft | / 10 m/s |

**Traffic features $\mathbf o_{i,j}$** of each other aircraft $j$ at the step (21 features, `post-edges-v3`,
`TOKEN_FEATURES`, `post/edges.py`):

| Group | Features | Value |
|---|---|---|
| position | `front`, `left`, `height` | $j$ ahead of and left of $i$ along $i$'s motion; its height less $i$'s |
| kind | `arrival`, `departure`, `other` | one-hot of $j$'s kind; a commanded aircraft is an arrival, `other` an overflight or a track no roster assigned |
| lift-off | `since_liftoff` | a departure's time since its estimated lift-off / 600 s, at most 1; negative before it; 0 for any other aircraft |
| runways | `same`, `single`, `dependent`, `independent`, `unrelated` | one-hot of the relation of $i$'s runway in force and $j$'s (a departure's departure runway); all 0 where either has none |
| separation | `lateral`, `lateral_required`, `vertical`, `vertical_required` | the separation judge's answer on the pair at the step under the window's judge contract (`separation.judged_pair`): the horizontal distance it compares and its minimum; the height difference and 1,000 ft where vertical separation counts, else 0 |
| motion | `motion_unknown`, `ground_speed`, `vertical_rate`, `direction_sin`, `direction_cos` | either motion unknown; $j$'s ground speed, vertical rate and track less $i$'s |

Distances are $\operatorname{asinh}(\cdot/3\ \mathrm{NM})$, heights / 1 km, speeds / 100 m/s, vertical rates / 10 m/s.
No time-based minimum: the separation judge has none.

## 2 Embedding

$$
\mathbf h_i^{(0)} = \mathbf x_i + \mathrm{AttnPool}\big(\mathbf x_i, \{\mathbf z_i^k\}_{k=1}^K\big), \qquad
\mathbf x_i = \mathbf W_{\mathrm{cont}}[\boldsymbol\kappa_i; \mathbf a_i; g_i; \sin\bar\psi_i; \cos\bar\psi_i; \bar{\mathbf p}_i]
  + \sum_{q \in \{\mathrm{alt},\mathrm{spd}\}} \mathbf E_q[\bar c_i^q] + \mathbf r_i
$$

- $\mathbf W_{\mathrm{cont}}$ is one linear layer over the continuous inputs, the positions in force
  $\bar{\mathbf p}_i$ among them (`Prior.state`).
- $\mathbf E_q$ are lookup tables of the altitude and speed classes in force; index 0 is "none yet".
- The runway tokens $\mathbf z_i^k = \mathrm{MLP}(\mathbf c_i^k)$ (linear, GELU, linear; shared by all runways; padded
  slots are 0). $\mathrm{AttnPool}$ is one-head attention from $\mathbf x_i$ to the valid tokens (`CandidatePool`): its
  output has one size for any number of runways and does not depend on their order.
- The runway term $\mathbf r_i = \mathbf W_r \mathbf z_i^{\bar u_i^{\mathrm{rwy}}}$ when a runway is in force, else the
  learned vector $\mathbf r_0$. A go-around keeps the runway in force, so $\mathbf r_0$ occurs only before the first
  runway word.

There is no airport embedding, no row-position embedding and no time-from-row-0 input.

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
  other aircraft at the same step. The tokens come from the traffic features through a two-layer MLP shared by all
  layers. 4 heads; the query is layer-normed, the tokens are not. Its output is 0 when there is no other aircraft. Its
  output projection starts at 0, so a new module changes nothing until it is trained.
- **Joint Control Attention** (J-Attn, `multi/joint.py`): in a window with several commanded aircraft, the step's
  hidden state attends to the hidden states of the other commanded aircraft at the same step (4 heads, never to
  itself). Its output projection also starts at 0.
- **FFN**: linear, GELU, dropout, linear.

T-Attn and J-Attn are off in pre-training (no other aircraft) and are trained only in post-training.

## 4 Heads and decoding

The heads decode the columns in the order of $\mathcal Q$. Each reads the final hidden state $\mathbf g$ plus what the
earlier columns chose at this step: the truth in teacher forcing, the drawn words when the prior speaks.

- **Runway.** The logits are $[\boldsymbol\eta^{\mathrm{fix}}; \boldsymbol\eta^{\mathrm{cand}}]$: two from a linear layer
  ("unchanged", "go-around") and $K$ from the hidden state's scaled dot product with the runway tokens. Padded runway
  slots are $-\infty$.
- **Heading, altitude, speed: the class.** A linear layer over the column's classes; the chosen class is embedded and
  added to $\mathbf g$ before the position head.
- **Heading, altitude, speed: the position** (`PositionHead`). It reads $\mathbf g$ and gives the logit of "a new
  position is said" and a mixture of 3 Gaussians, each truncated to $[0, 1]$: a centre $\mu_m = \sigma(\cdot)$ in
  $[0, 1]$ and a spread $s_m = 0.01 + \mathrm{softplus}(\cdot)$ (`LEAST_SPREAD`),
  $g_m(x) = \varphi\big((x - \mu_m)/s_m\big) / \big(s_m Z_m\big)$, $Z_m = \Phi\big((1 - \mu_m)/s_m\big) - \Phi(-\mu_m/s_m)$.
  The floor on the spread bounds how fast a density can change with the head's outputs, which the policy ratio of
  post-training needs (a Kumaraswamy mixture before it learned needles of shapes up to 54 and 1,827, whose ratio
  reached $10^{14}$). The distribution function is read in log space (`torch.special.log_ndtr`, mirrored to the lower
  tail), so a part many spreads from every centre keeps its mass. A row that says a new class says its position, so
  there "said" is certain. Then the
  position in force after the row and whether it was said are added to $\mathbf g$, so later columns read them (the
  speed reads the altitude's value). The last column's position is not added back.

**The loss** (`prior/train.py`). The four columns' cross entropy at every asked row; for each position column the
binary cross entropy of "said" at the rows whose class is unchanged, and the negative log density of the position said
at the rows that say one, every weight 1. The density is the untruncated one, as the class head's softmax is unmasked
in training; the masks renormalise when the prior speaks. The density is finite on all of $[0, 1]$, so no position
is clipped. Teacher forcing, AdamW, a linear warm-up, gradient clipping at 5, weight decay on the
weights only; a cosine schedule to 0 over 120 epochs; the stop chooses the epoch with the smallest select loss.

**The masks.** The feasibility masks $\mathbf M_i^q$ are 0 for an allowed word and $-\infty$ otherwise. The model's own:
at the first predicted step, "unchanged" in every column and "go-around"; padded runways. When the prior *speaks* (the
speaker, `prior/speaker.py`, in free generation and in post-training) it adds:

- the procedure masks and the bounds of the altitude column (`vocabulary.md` §5.1, §5.2) under the loop's contract;
- the speed masks (`vocabulary.md` §5.3);
- the caller's masks: the go-around bound (at most 2 go-arounds a flight), and the caller's masks by column
  (`ColumnMasks`, the separation mask of post-training): after the runway word, before each later column, the caller is
  given the words drawn so far and the masks of that column, and its mask is and-ed with them; the recorded masks
  include it, so a drawn word's log-probability is the one it was drawn under;
- the grammar (`vocabulary.md` §4): a word only where some words of the later columns complete a valid step.

**Drawing.** The class is drawn by the inverse-transform draw with a uniform number the caller gives, one per aircraft
and column; the temperature acts on the classes only. Then "said" is drawn with its own number. A new position is drawn
at temperature 1 from the mixture truncated to the part of the band its kind permits: the altitude's interval of its
kind (angle or level), the speed's part under rule 107; the heading's is not truncated. The truncated mixture weights
each component again by $w_m(F_m(b) - F_m(a))$, picks a component with one number, and draws
$p = F_m^{-1}(F_m(a) + u\,(F_m(b) - F_m(a)))$ with a second, in log space (`scipy.special.ndtri_exp`). Where the value
in force has left its interval, a new
position is forced. A row uses 13 numbers (`NUMBERS_PER_ROW`: 4 classes, 3 "said", 3 × 2 positions). An aircraft's
words so depend only on its own numbers and inputs, and a run can be drawn again exactly. The mass the truncation cuts
off, $1 - \sum_m w_m(F_m(b) - F_m(a))$, is kept for the readout.

**A drawn row's probability** (`train.masked_log_probability`, read by post-training). A row has ten drawn terms
(`DRAWN_TERMS`): the four classes under the masks they were drawn under, then each position column's "said", then each
position column's position:

$$
\log P(\text{said}) = \mathbb 1[\text{free}]\,\log\sigma(\pm\pi), \qquad
\log P(p) = \mathbb 1[\text{new},\ b > a]\,\Big(\log f(p) - \log\big(F(b) - F(a)\big)\Big),
$$

with "free" where "said" was drawn (the class unchanged, the value in force inside its part, and the aircraft not
silent in the column), the sign + where a new position was said, and $f$, $F$ the mixture's density and distribution
(`model.position_log_probability`, in float64). The two are separate terms, each with its own ratio and clip, so a
density ratio past the clip does not take the "said" decision's gradient with it. A term where nothing was drawn has
log-probability 0. The speaker records each row's parts $[a, b]$ and freedom (`Permitted.positions`) and the terms'
log-probabilities as drawn (`drawn_position_log_p`), so the teacher-forced values at the parameters that spoke are the
drawn ones. An aircraft the caller marks silent in a column (`silent`: its own mask permits only "unchanged" there, not
a row the speed masks leave "unchanged" alone) says no new position there.

## 5 Key–value cache

In closed-loop generation the prior encodes one step at a time. Each layer keeps the keys and values of the steps
already encoded (`prior/cache.py`, `Past`): tensors of shape [aircraft, heads, room, head width] with a mask of the rows
written. A key is stored after its RoPE rotation by its own time and is never rotated again; the query of a new step is
rotated by its time. In pre-training (teacher forcing) the whole sequence is encoded in one pass, without a cache. Copies
of one line share their common front (`Front`), read by copy or merged. Tests check that step-by-step encoding equals
one-pass encoding, that a cache that grows gives the same rows, that a shift of all times changes nothing, and that a
permutation of the candidates only permutes the runway scores.

For the measurement of the cache only (`experiments/kv_cache.py`), a speaker runs without it (`prior/memory.py`
`Uncached`): it runs the model on every row again at each row and takes the new row's outputs.

## 6 The checkpoint and its identity

A checkpoint (`ts-prior-checkpoint-v15`, `prior/checkpoint.py`) holds the weights and the identity of the instruction
artefact it was trained on: the spec, the day split, the candidate table, $\Delta$, the digests of the sequence and
signal files, the selection of the sequences, the distribution family of the position heads and the procedure masks'
name. A checkpoint opens only on the same meaning of the words and inputs and the same day split; anything else is
refused by what differs. `open_prior` opens a trained prior with its record, its checkpoint and its procedure masks.

## 7 Public interface

- `Prior`, `PriorConfig` (`prior/model.py`); `Prior.extend` encodes the next step with the cache.
- `Speaker` (`prior/speaker.py`): constrained decoding, `Permitted` (the masks of a drawn step), `draw`,
  `truncated_draw`, `ColumnMasks` (a caller's masks by column), `NUMBERS_PER_ROW`.
- `train.masked_log_probability`: the log-probability of a drawn row's terms (`DRAWN_TERMS`: the classes and the
  position parts) under the records they were drawn under; `train.RecordMasks` and `train.log_probability_under` the
  same in two steps.
- The batch format (`prior/batch.py`): `OWN_FEATURES`, `CANDIDATE_FEATURES`, `WIND_FEATURES`, `POSITION_COLUMNS`,
  the rows of a sequence.
- The checkpoint (`prior/checkpoint.py`): `save_checkpoint`, `load_checkpoint`, `open_prior`, the claims of a
  validation read; a run's record without its weights (`run_config`) and the settings it trained with
  (`trained_settings`).

## 8 Key code

| What | Where |
|---|---|
| The network (embedding, layers, heads) | `prior/model.py` (`Prior` :366, `Layer` :180, `CandidatePool` :250) |
| The position head and its distribution | `prior/model.py:287` (`PositionOutput`), `:339` (`PositionHead`) |
| A position part's probability | `prior/model.py:318` (`position_log_probability`), `prior/train.py:342` (`log_probability_under`), `:61` (`DRAWN_TERMS`) |
| RoPE by time | `prior/model.py:152` (`rope_angles`) |
| The input features and their scales | `prior/batch.py:56`, `:63`, `:70`; `prior/inputs.py` |
| The traffic features | `post/edges.py:78` (`TOKEN_FEATURES`) |
| Traffic Attention | `post/traffic_attention.py` |
| Joint Control Attention | `multi/joint.py` |
| The speaker, its draws and masks | `prior/speaker.py:376` (`Speaker`), `:175` (`truncated_draw`), `:243` (`ColumnMasks`), `:271` (`Permitted`) |
| The loss and the training loop | `prior/train.py` |
| The cache | `prior/cache.py:57` (`Past`) |
| The checkpoint | `prior/checkpoint.py` |
| The sizes A–E | `campaign/prior_choice.py:36` |
