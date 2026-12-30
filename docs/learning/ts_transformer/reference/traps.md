# ts_transformer reference — traps

Full text behind the index lines of `learning/ts_transformer/CLAUDE.md`, moved here
VERBATIM on 2026-09-16 when that file had grown to 118 KB (1,202 lines) and was loaded into
every ts session. Only the `### <ID>` headings are new. Every heading has exactly one
index line in CLAUDE.md that ends in its ID; find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`.

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.** Measurements and campaign evidence still
belong in the design documents.

**2026-09-18:** the main line's 2026-09-14…09-17 additions to that CLAUDE.md (the control
contracts, the two-tier axes and traps) were placed here the same way when this branch was
rebased — same rule, new IDs.

## Traps

### T3 · arrival separation is a distance rule on the approach clock

- **Arrival separation is a DISTANCE rule, and two landings are compared on the APPROACH CLOCK** —
  `simulation/traffic_scene/runway_schedule.py` is the one definition (FAA JO 7110.65BB Change 3, every value cited to
  its paragraph; the text itself in repo `docs/literature/arrival_separation/`): 3 NM radar or the CWT
  wake minimum at the threshold on one runway and on parallels under 2,500 ft, dependent diagonals
  1.0 / 1.5 NM, independent from 4,300 ft, types -> CWT from JO 7360.1K. A distance becomes a time at the
  airport's measured approach speed, and a threshold time goes onto the approach clock by its
  threshold's along-course position: parallel thresholds are staggered (KRDU 23L/23R 0.67 NM, KSTL 11 vs
  12L 1.99 NM), and comparing the two threshold times passed 5 short pairs as 0 violations (R3 review,
  2026-09-14). Multi-aircraft work reads the same module.

### T4 · a runway/configuration model is judged on operating days

- **A runway / configuration model cannot be judged on the per-flight split** — same-day flights
  share the configuration, and hourly wind / time of day fingerprint it: the per-flight model read
  KSJC's two 30L-closure days at 100 %, the day-blocked one at 55–57 % (B1 97–98 %). The R series
  splits by OPERATING day (now `data_pipe/scenes/day_split.operational_day`, cut at 09Z — a UTC-date cut splits
  the evening peak); plan §13.

### T17 · bare ignore rules match the package's `data/` and `outputs/`

- **Two bare ignore rules match package directories**: the root `.gitignore`'s `data` and
  `4dTrajectory/.gitignore`'s `outputs` (meant for artifact directories) also matched the
  package's `data/` and `outputs/`; both are re-included by name, and the §4.2 `outputs/`
  modules went uncommitted for a day before anyone noticed (2026-09-10). A new group whose
  name is also an artifact directory needs the same negation; `git status --ignored` is the
  check, and a green suite in the worktree proves nothing about the commit.

### T24 · in a container, `/proc/meminfo` and `os.cpu_count` are the host's

- **Stage D sizes its CPU speaking workers from the host's free memory and its cores**
  (`multi_process._cpu_workers`, `speaker_workers.available_memory`). In a container (a rented GPU
  machine: Vast.ai, RunPod) both read the HOST: `/proc/meminfo` shows its whole memory and
  `os.cpu_count` all its cores, while the container gets a share (e.g. 32 vCPU and 63 GB of a host
  with 128 threads). Sized from the host's numbers, the workers would pass the memory limit and be
  killed. Since 2026-11-17 the host's memory is no more than each cgroup memory limit leaves
  (`memory_limits_left`: limit less usage without the inactive file cache) and the cores no more
  than the affinity and the tightest CPU quota (`usable_cores`); cgroup v2 from the process's own
  group to the root, v1 the controllers' mounts. Outside a container nothing binds and the numbers
  are as before. The GPU's free memory comes from `nvidia-smi`, the container's own; but its process list holds the
  HOST's PIDs, so a process never finds itself there (`round_speak.gpu_used`): in a container set
  `AEROVIZ_CUDA_CONTEXT_MIB` (the CUDA context measured on that machine, 466 MiB on a rented 4090) and a process not
  listed reads its allocator's reserve plus it; without it the refusal names the variable.

### W1 · runway intent — status by stage (moved from the "Where to go next" table)

| doing this | read first |
|---|---|
| predicting the landing runway (runway intent), multi-runway scheduling | `docs/learning/ts_transformer/history/2026-09_runway_intent/2026-09-13_runway_intent_plan.zh.md` (R0 §11: direction solved by context, the parallel SIDE is the problem; R1 §13: a per-runway head wins the side at KRDU / KSMF by 23–32 points and fails on configurations its training days lack; R1.1b §15: the candidate-symmetric `r11_lift` keeps the gain and survives KSJC's closure days; R2 §16: its pick flown end to end costs +55-79 m of FDE against the known runway (B1 +400-470 m), never-lock adopted; R3 §17: the multi-runway scheduler under the FAA minima keeps the runway intent with 0 conflicts but barely binds — its delays do not improve arrival times, ETA error is the size of the minimum — and the flown closure loses time between asks; R4 not triggered). The separation rules themselves: `simulation/traffic_scene/runway_schedule.py` and repo `docs/literature/arrival_separation/` |

### W2 · the two-tier model — which document to read (moved from the "Where to go next" table)

| doing this | read first |
|---|---|
| building or reading the two-tier model (a prior that says controller-like words, an executor that flies them) | **`docs/learning/ts_transformer/two_tier/design/`** (v4, since 2026-10-03; split into four documents 2026-10-04): `outline.md` (the documents, their public interfaces, the principles, the plan, the implementation rules), `vocabulary.md` (stage A: words, labeller, executor, judge), `prior.md` (stage B), `post_training.md` (stage C, with the multi-aircraft work); each document's §0 has its status and decisions. The single `two_tier_design.md` before the split is in `docs/learning/ts_transformer/history/2026-10_two_tier_design/`; the instruction-v3 documents are not in this repository |

## Reading one-tier results (moved verbatim from `learning/ts_transformer/CLAUDE.md` on 2026-11-15)

The conventions below were written for the one-tier paths' numbers (archived); the general ones (the route mix, the
1.5× margin, the sign test, per-airport truth values, current-artifact numbers) stay in the index.

