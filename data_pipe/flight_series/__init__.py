"""An observed arrival as a series on the row grid, and the contracts it carries: the state channels (`channels`), the
series settings (`series_settings`), the series built from the harvest's arrival roster (`series`), the landings ahead
(`lead_landings`), the manifests a series came from (`data_provenance`), the lateral-pass roster (`lateral_eligibility`)
and the final-approach corridor read off a track (`final_approach_geometry`).

Moved from `learning/ts_transformer/data/` and `geometry/` (architecture review 2.3, 2026-11-20): the labeller and every
method read them, and none holds a model. Nothing is re-exported here.
"""
