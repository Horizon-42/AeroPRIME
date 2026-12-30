"""The observed flights judged as the models' flights are: the evaluation records of the arrival roster's flights
(`observed`: datum, airframe, crossing span, `evaluate_batch`) and the report's publication to the viewer (`publish`).

A step above the harvest and `flight_scenarios` (architecture review 2.5, 2026-11-20): it lived in `harvest/` and made
harvest ⇄ flight_scenarios a cycle, dodged by imports inside functions and a mirrored constant. The harvest's command
line (`./py -m trajectory_data_process.harvest --observed-only`, `--evaluate-only`) still runs it: the runner is the one
module that reads above its package. Nothing is re-exported here.
"""
