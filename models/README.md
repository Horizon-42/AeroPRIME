# Models

The trained models of the thesis, each a directory of its own files (copies, not links). They come with the data
snapshot, not with git (`.gitignore`: everything in `models/` but this file). The originals stay where they were written,
under `outputs/learning/POOLED/`, because the experiment records name those paths.

| Name | Model | Holds | Copied from (under `outputs/learning/POOLED/`) |
|---|---|---|---|
| `base` | Base model: the prior trained on data only (stage B, holdout B2, arm A, seed 1337) | the prior's directory (`checkpoint.pt`, `config.json`, …) | `prior/prior_holdout_b2_20261101/A/s1337` |
| `stage_c_final` | Stage C final model: base post-trained with GRPO on single-aircraft windows (IFR), round 45 | `campaign.json`, `round_45/checkpoint.pt` | `post/post_grpo_a_ifr_lr3_nodata_r48_20261102` |
| `stage_d_final` | Stage D final model: multi-aircraft post-training, campaign D309, round 7 (the model of the thesis's test reads) | `campaign.json`, `round_7/checkpoint.pt` | `multi/multi_d309_least_gap_from_d308_r11_20261115` |
| `executor` | The executor (flies the instruction words; not trained) | the executor spec's directory | `executor/v31_20261101` |

A post-trained model is its campaign's record (`campaign.json`: its settings, its inputs, its start) and the checkpoint
of its round. A read names the directory and the round, and needs only that round's checkpoint:

    scripts/prior_final_test.sh models/stage_d_final 7 <new output dir> [--test]
    scripts/prior_base_test.sh models/base <new output dir> [--test]

The inputs a campaign's record names (the base prior, the instruction artefact, the executor, the windows) are read from
`outputs/`. The Solve view flies `stage_c_final` (single aircraft) and `stage_d_final` (several aircraft)
(`apps/aeroviz_backend/solve/models.json`).

Test reads of `stage_d_final`: `outputs/learning/POOLED/multi/test_reads_d309_r7_20261118/` (real, augmented, the two
modules switched off, single, KAUS) and `multi/test_tracks_d309_r7_20261118/` (the multi-aircraft window tracks, also
under the full procedure mask and the separation mask; `docs/paper_materials/results/multi_tracks.md`); round 10's, the
earlier final model: `multi/test_reads_d309_r10_20261116/`. Of `base`: `baselines/test_inside_20261115/b22_base/`.
Validation read of `stage_c_final`: `post/validation_grpo_a_ifr_r45_20261102/`.
