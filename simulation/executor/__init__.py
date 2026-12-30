"""The executor (Tier-2): an autopilot that flies the instructions through the point-mass dynamics.

Once per control cycle it reads the aircraft's kinematic state and the instructions in force (the words in force),
turns them into the rates it wants, inverts the point-mass equations for the controls that produce them, and
integrates the cycle with the control path's own dynamics. It reads no procedure and learns nothing.

- ``frame``    the dynamics' state read the way the instructions read a flight (compass, airport frame)
- ``sentence`` which value of each primitive (column) is in force at each cycle
- ``inputs``   a flight's physical inputs as the executor takes them (`FlightInputs`; built by
  `labeller.flights`)
- ``plant``    one control cycle of the dynamics
- ``inverse``  wanted rates → bank, load factor, thrust; the limits, in their order
- ``lateral`` / ``vertical`` / ``speed``  the three laws: instructions in force → the rates wanted
- ``params``   the executor's own parameters and the design's constraints on them
- ``executor`` the cycle loop (``fly``); ``single`` one flight; ``ends`` where a flight ends; ``record`` the outcomes
- ``corrector`` the closed loop's heading and angle corrections
- ``spec``     the executor spec on disk, written once
- ``airframe_plant`` one airframe's plant for a caller that flies its own commands (the optimizer's replay)
- ``cpp/``     the computation, in C++ (module `_executor_cpp`, built per checkout); ``gen_cpp_constants`` writes its
  constants header from the Python constants

Part of the shared simulation environment (architecture step 2, 2026-11-11): it imports nothing outside `simulation/`.
The landing judge is `simulation/landing_judge.py`; the replay of a labelled batch, the closed loop's start and the
conformance checks stay in `ts_transformer.autopilot`. Design: executor.md.
"""
