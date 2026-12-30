"""The executor's record names and the time a go-around adds: the Python side of what the C++ core records. They live
apart from `executor.py` so that the build of the C++ module can read them before the module exists
(`gen_cpp_constants` writes them into `cpp/include/autopilot/constants.hpp`); `executor.py` imports them from here.

Design: vocabulary.md §5.8, §5.9.
"""

from __future__ import annotations

#: Every limit the cycle can meet, in the order they are applied; "stall": the wing could not give the load factor the
#: actuator reached by the cycle's end (the dynamics' stall cut-off, a dynamics failure).
LIMITS = ("bank_cap", "bank_rate", "load_factor", "stall_floor", "thrust_max", "thrust_min", "stall")
#: What the laws were doing each cycle: the go-around state, a level captured.
MODES = ("go_around", "level_captured")
#: The time a go-around adds to its flight's time limit, s.
GO_AROUND_EXTRA_S = 900.0
