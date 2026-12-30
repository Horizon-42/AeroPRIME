"""What is left of the one-tier prediction paths: ``dynamics/context`` (a flight's physical context at an anchor, read
off the data plane).

The shared flight dynamics and the envelope moved to `simulation/dynamics/` (architecture step 2, 2026-11-11). The
one-tier paths themselves — the strategy registry, the state and control paths, the duration heads — are archived
(the thesis repository, the thesis repository). Nothing is re-exported here: a group is a
directory, not a namespace.
"""
