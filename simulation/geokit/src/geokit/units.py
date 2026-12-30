"""Speed and length unit conversions: knots to and from metres/second, nautical miles to metres. The raw factors
(and the ones no function wraps, e.g. ``FT_M``, ``FT_MIN_MS``) live in :mod:`geokit.constants`; the conversions no
caller used (feet, feet/minute, km/h, mph, metres to nautical miles) were deleted on 2026-11-15.
"""

from __future__ import annotations

from .constants import KT_MS, NM_M

__all__ = ["kt_to_ms", "ms_to_kt", "nm_to_m"]


def kt_to_ms(knots: float) -> float:
    """Knots -> metres/second."""
    return knots * KT_MS


def ms_to_kt(metres_per_second: float) -> float:
    """Metres/second -> knots."""
    return metres_per_second / KT_MS


def nm_to_m(nautical_miles: float) -> float:
    """Nautical miles -> metres."""
    return nautical_miles * NM_M
