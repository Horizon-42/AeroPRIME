"""Multi-aircraft optimization: the shared traffic windows flown in slot order, and M3 (one aircraft at a time in the
recorded traffic, then the aircraft left in conflict re-solved together). The runners M1 and M2 are archived; their modes name records on disk.

Design: ``docs/optimization/multi_aircraft_optimization/design.md``.

  * :mod:`.layer_window` — a window of the shared window layer as the optimizer flies it (the commanded scenarios,
    the recorded traffic, the runway targets); the batch and the Solve view's job read every window through it;
  * :mod:`.scene` — the recorded traffic (MSL samples, each with its runway in force and go-around flag);
  * a window's metric frame is the commanded aircraft's target frame, ``approach_constraints.TargetFrame`` (the solver's
    own numbers, shared with the procedure legs);
  * :mod:`.runways` — the per-runway inputs the separation rules need (approach clock, offsets,
    "established");
  * :mod:`.rules` — the ONLY module that imports the shared rules of ``traffic_scene`` (the separation judge, read-only);
  * :mod:`.rows` — a judged loss as smooth NLP rows;
  * :mod:`.loop` — one aircraft in its traffic: baseline solve → replay → judge → rows → re-solve (the block's step).
"""

#: The ``mode`` of a traffic run's ``summary.json`` (MIRRORED by ``apps/frontend/python/build_scenario_comparison_czml.py``).
M1_MODE, M2_MODE = "traffic:m1", "traffic:m2"
#: The shared window layer's windows (`traffic.layer_window`) flown in slot order, one block per window (design §5.8).
WINDOWS_SEQ_MODE = "traffic:windows-seq"
WINDOWS_JOINT_MODE = "traffic:windows-joint"    # the sequential pass, then M3 (traffic.joint)
