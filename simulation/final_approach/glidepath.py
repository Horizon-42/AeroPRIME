"""The published glidepath's height above its threshold: the one formula every judge, mask and optimizer reads.

The glidepath is a straight line in space from the threshold crossing height TCH at the threshold, at the coded
glidepath angle θ (the "straight line" reference of 8260.58D). Measured as a height above the curved earth at a
horizontal distance d before the threshold it is ``TCH + d · tan θ + d² / (2 R)``, R the earth's radius of curvature
along the course (`curvature_radius_m`): the flat formula without the last term is 8 m low at 10 km, 31 m at 20 km.

`glidepath_height_m` uses only + and ×, so it takes a number, a numpy array or a casadi expression alike (the
optimizer's glidepath window is a casadi constraint).
"""

from __future__ import annotations

import math

from geokit import wgs84_curvature_radii


def curvature_radius_m(lat_deg: float, course_deg: float) -> float:
    """The earth's radius of curvature along a compass course at a latitude: Euler's formula on the WGS84 meridional
    and prime-vertical radii."""
    meridional, prime_vertical = wgs84_curvature_radii(lat_deg)
    course = math.radians(course_deg)
    return 1.0 / (math.cos(course) ** 2 / meridional + math.sin(course) ** 2 / prime_vertical)


def glidepath_height_m(before_threshold_m, crossing_height_m: float, glidepath_deg: float, radius_m: float):
    """The published glidepath's height above the threshold at each distance ``before_threshold_m`` before it (module
    docstring)."""
    d = before_threshold_m
    return crossing_height_m + d * math.tan(math.radians(glidepath_deg)) + d * d / (2.0 * radius_m)
