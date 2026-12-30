"""Which split of the one-tier models' flight split a flight belongs to.

The split is BY FLIGHT: each flight's split is a pure function of ``(FLIGHT_SPLIT_SEED, airport:flight_id)``, hashed
with ``hashlib`` rather than the salted builtin ``hash()``, so a flight in the test set stays there across harvests and
across processes. The two-tier models split by day (`labeller.artefact`); the instruction artefact records how
many of its flights this split puts in its test set (`experiments.instruction_signals`).
"""

from __future__ import annotations

import hashlib

#: How a flight's split is decided, and its seed and fractions.
SPLIT_ASSIGNMENT_METHOD = "sha256(seed:airport-qualified-flight-id)"
FLIGHT_SPLIT_SEED = 1337
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


def _split_fraction(flight_id: str, seed: int) -> float:
    """One flight's deterministic position in [0, 1), independent of every other flight.

    hashlib, not the builtin ``hash()`` — that one is salted per process (PYTHONHASHSEED),
    so it would deal every run a different split.
    """
    digest = hashlib.sha256(f"{seed}:{flight_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_name_for_dataset_id(dataset_id: str) -> str:
    """The flight's split (``train``, ``val`` or ``test``), without reading any trajectory values."""
    fraction = _split_fraction(dataset_id, FLIGHT_SPLIT_SEED)
    if fraction < TEST_FRACTION:
        return "test"
    if fraction < TEST_FRACTION + VAL_FRACTION:
        return "val"
    return "train"
