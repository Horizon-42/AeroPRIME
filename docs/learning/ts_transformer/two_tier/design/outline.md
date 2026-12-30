# AeroPRIME: outline of the design

**Summary.** AeroPRIME is the two-tier model of the thesis. It generates the
future approach trajectory of an aircraft from its observed history and the airport context. Tier 1, the *prior*, is a
decoder-only Transformer that acts as the approach controller: at each instruction step it draws one discrete
instruction for each commanded aircraft. Tier 2, the *executor*, is an autopilot that flies these instructions with
3-DOF point-mass dynamics. The vocabulary of instructions is the only interface between them. The prior is pre-trained
on instruction sequences read from observed tracks, then post-trained with GRPO in traffic windows of recorded traffic.

This document gives the problem, the closed loop, the documents of the design and what passes between them, and the
principles that all of them share. The design documents are written top-down and stop where the code's own comments
take over: each document ends with a key-code table.

**Notation and facts.** The symbols and names are the thesis's. Where the code uses another name, `symbols.md` maps it,
and a comment at the code's definition gives the thesis's name. The code is the fact: each document describes what the
code does, and where the thesis text says something else, `symbols.md` §3 lists the difference. Units are SI (m, m/s,
s, rad or deg as stated); values of regulations in feet, knots or nautical miles are quoted with their SI value.

**Decision numbers.** Code comments cite decisions (D1, D2, …) and sections of earlier design documents, which are not
in this repository; the comment states the rule itself.

---

## 1 Problem

Let $S = (\mathbf{s}_0, \dots, \mathbf{s}_n)$ be a 4D trajectory sampled every $\Delta t$; a state $\mathbf{s}_k$ holds the
position and the kinematic quantities of the aircraft. The trajectory is split at sample $k_0$ into the history
$S_{\mathrm{obs}}$ and the future $S_{\mathrm{fut}}$. Given $S_{\mathrm{obs}}$ and the ATM context
$C = (\mathcal{R}, \mathcal{N})$ — the $K$ candidate runways $\mathcal{R}$ with their thresholds, courses and published
glidepaths, and the surrounding traffic $\mathcal{N}_k$, known only up to sample $k$ — the model generates a future
$\hat S_{\mathrm{fut}}$, whose end $\hat n$ may differ from $n$.

The objective is the landing rate. A generated trajectory is *landed* ($\mathbb{I}_{\mathrm{land}} = 1$) when the aircraft
crosses the threshold of the runway in force, lined up with it, inside the lateral, vertical and speed gates of the
landing judge (`executor.md` §6). The generated states obey the aircraft dynamics $F$ under admissible controls, and the
commanded aircraft keep the separation minima $D_{\mathrm{h}}$ or $D_{\mathrm{v}}$ to every other aircraft.

In the code, the observed history is the first 16 s of the flight (`OBSERVATION_S`); the states are rows every 2 s on the
UTC clock; the first predicted step $i_0$ follows the history.

## 2 The closed loop

At each instruction step $i$, every $\Delta = 4\ \mathrm{s}$, the prior draws the instruction $u_i$ from its policy,
conditioned on the earlier instructions, the trajectory up to the step and the context known at that time. The executor
then flies $u_i$ from the current state for the next $\Delta$ seconds, in control cycles of $\Delta t = 1\ \mathrm{s}$:

$$
u_i \sim \pi\big(\cdot \mid u_{<i},\ \hat{\mathbf{s}}_{\le i\Delta},\ C\big), \qquad
\hat{\mathbf{s}}_{i\Delta+1:(i+1)\Delta} = \mathrm{Exec}\big(\hat{\mathbf{s}}_{i\Delta},\ u_i\big).
$$

The states that the executor flies are fed back to the prior at the next step. Before $i_0$ the states are the observed
ones. In a traffic window, all commanded aircraft are stepped together on one clock (a *tick* is one instruction step on
the window's clock); the other aircraft replay their records.

The code that runs this loop: `learning/ts_transformer/prior/loop.py` and `prior/speaker.py` (one aircraft, free
generation), `campaign/window_loop.py` (a traffic window), `simulation/executor/` (the executor, C++).

## 3 The documents

| Document | What it holds | Thesis |
|---|---|---|
| `vocabulary.md` | The four columns (the thesis's five primitives, alt and fpa in one column), classes and positions, the step grid, the vertical reach, the grammar, the masks and their contracts | Methodology, Instruction Primitives |
| `executor.md` | The point-mass plant, the dynamic inversion and its limits, the ends of a flight, the landing judge | Methodology, Tier-2; Experiment, Metrics |
| `prior.md` | The network: inputs and their embedding, the three attentions, the constrained decoding, the key–value cache | Methodology, Model Architecture; Implementation, Core Model |
| `training.md` | The training data (instruction labelling, splits, traffic windows), the pre-training, the two phases of post-training with GRPO | Methodology, Training; Implementation, Data |
| `symbols.md` | The thesis's symbols mapped to the code's names; where the thesis text differs from the code | `symbols.tex` |
| `frontend.md` | The Training view of the frontend | — |

The documents depend on each other as the code does: the vocabulary reads no other document; the executor reads the
vocabulary; the prior reads the vocabulary; the training reads all three. A document reads another only through that
document's public interface (its last sections).

| Public interface | What it gives | Read by |
|---|---|---|
| `vocabulary.md` §5 | The spec and the words, the grammar and the masks, the step grid, the candidate runways | executor, prior, training |
| `executor.md` §7 | The executor spec, one flight or a window of flights, the ends, the landing judge | prior (free generation), training |
| `prior.md` §7 | The model, its checkpoint and identity, the speaker (constrained decoding), the batch format | training, frontend |
| `training.md` §6 | The labelled-instruction artefact, the traffic windows, the campaigns and their rounds | prior (pre-training data), frontend |

## 4 Principles

1. **The instructions are the only interface.** The prior gives no control values. The executor reads the instructions,
   the aircraft's dynamics and the runway geometry; it reads no procedure data.
2. **The model decides the path.** No executor law turns onto the final, follows the centreline or follows the
   glidepath. The model must issue the instructions that do these things.
3. **Procedures are masks and judgements only.** The published procedure (glidepath, decision altitude, final approach
   segment) blocks values in the constrained decoding and judges the flown track. It never makes a track.
4. **Airport facts are inputs, not identities.** An instruction means the same at every airport. Facts of the airport
   (runway geometry) enter as measured values; no input is a code for the airport.
5. **One frame for the heading.** A heading value is relative to the course of the runway in force.
6. **Each instruction has a target and a tolerance.** The labelling, the landing judge and the display use one envelope
   code (`simulation/vocabulary/envelope.py`).
7. **Inputs hold only what a controller knows before the step.** Labelled instructions are targets, never inputs, except
   the instructions issued before the step.
8. **No compatibility.** A changed primitive, spec or payload gets a new name; the code refuses an artefact of another
   name.
9. **No leakage.** The data are split by operating day; the test days are sealed; the validation and test days are
   read once for each model and reader (`training.md` §2; the ledger `data_pipe/labeller/test_reads.py`).
10. **One set of windows for every method** (the user, 2026-11-13). The traffic windows and the code that builds them
   exist once, below every method (`data_pipe/traffic_windows`: who may be commanded, who joins, who is taken over,
   the kinds, the scene with each flight's runway in force and go-around flag); a method computes its own start state
   from the window's rows. The test windows are those in which both the two-tier model and the optimizer can fly every
   commanded aircraft.

## 5 Rules of the work

The working rules of the repository (branches, reviews, tests, data) are in the root `CLAUDE.md`. Four that the design
relies on:

1. A formal run starts from a run worktree at a committed state, never from a development worktree or the main
   checkout. It reads recorded paths through `repo_layout.this_checkout`.
2. A test never writes under a live data root.
3. A formal build or readout runs only on the user's order; a smoke run writes to a scratch directory.
4. A change of a public interface is written in its document before it is built.

## 6 Key code

| What | Where |
|---|---|
| The vocabulary | `simulation/vocabulary/` |
| The executor and its plant (C++) | `simulation/executor/`, `simulation/executor/cpp/` |
| The landing judge | `simulation/judge/`, `simulation/executor/ends.py` |
| The labeller | `data_pipe/labeller/` |
| The traffic windows and the day split | `data_pipe/scenes/`, `data_pipe/traffic_windows/multi.py` |
| The prior | `learning/ts_transformer/prior/` |
| Traffic Attention, Joint Control Attention | `learning/ts_transformer/post/traffic_attention.py`, `learning/ts_transformer/multi/joint.py` |
| The post-training (reward, groups, loss) | `learning/ts_transformer/post/`, `learning/ts_transformer/multi/` |
| The campaigns (rounds, settings) | `learning/ts_transformer/campaign/` |
| The data and product places | `data_roots.py` |
