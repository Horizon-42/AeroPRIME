# ts_transformer reference — current defaults, selection metrics, anchor grid

(D1 `coordinate_frame`, D6 and H1–H4 — the command hooks — were deleted on 2026-11-15 with the last of their code.)

Full text behind the index lines of `learning/ts_transformer/CLAUDE.md`, moved here
VERBATIM on 2026-09-16 when that file had grown to 118 KB (1,202 lines) and was loaded into
every ts session. Only the `### <ID>` headings are new (the defaults table's rows became `D1`–`D24` sections: axis and default in the heading, the status cell verbatim below it). Every heading has exactly one
index line in CLAUDE.md that ends in its ID; find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`.

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.** Measurements and campaign evidence still
belong in the design documents.

**2026-09-18:** the main line's 2026-09-14…09-17 additions to that CLAUDE.md (the control
contracts, the two-tier axes and traps) were placed here the same way when this branch was
rebased — same rule, new IDs.

## Current defaults and their status

### D21 · `lr_plateau_metric` · default `selection`

WHICH number `ReduceLROnPlateau` measures its plateau on — never which epoch is KEPT. `objective` steps it with the macro validation objective (the SAME `val_loss` the epoch record writes, not a third number), `selection` with the checkpoint-selection value. It matters exactly when the two PART, which a fixed-anchor arm never does: on A0-random's `_grid` arm the objective improved to epoch 60 (1.147 → 0.707) while the grid ADE stalled after epoch 8, so the scheduler halved the LR from epoch 20 and reached **9.4e-7 by 60** — the model stopped training at the epoch the READOUT stalled. `checkpoint_metadata.json`'s `lr_scheduler.metric` says which it stepped on; names the run `lr-metric=objective`. **`objective` is REFUSED while the objective itself moves under the model's feet**: a `latent_beta_warmup_epochs` ramp reweights it every epoch and a `procedure_loss_dual_step` reprices the same trajectory every epoch, and under either the plateau scheduler would cut the rate straight through a schedule that is still ramping. A0.b (i)

### D26 · `control_thrust_parameterization` = `speed-command` (no default of its own)

N6 (design §12, branch `sf-n6`): **ran 2026-09-15 and FAILED — unstable in training** (§12.9: the loop hides a pull-up's energy cost until the T_max clamp binds; zoom climbs, pre-clip gradients 1e7–1e10, pooled ADE 2335 vs 1325 m). Do not train it again as is. Its premise was also wrong (§7.4). `sf_n6_arms.json` is launched only if N3's straight-in FDE veto holds against the same-code twin (§12.6). Named `first-order-lag+speed-command` / slug `lag-sc-…`; the record carries `speed_command_delta` per segment

