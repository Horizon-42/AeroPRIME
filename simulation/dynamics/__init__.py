"""Readings of the flight dynamics: ``inverse`` the controls a track was flying (`actual_controls`), ``flyability``
the flyable envelope (`Envelope`). The plant the executor flies is C++ (`executor.plant`, `cpp/src/plant.cpp`).

Part of the shared simulation environment (architecture step 2, 2026-11-11; moved from `ts_transformer/outputs/` and
`ts_transformer/geometry/flyability.py`): it imports nothing outside `simulation/`.
"""
