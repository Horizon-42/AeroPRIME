"""The heading and speed words in the frame the spec reads them in (design `docs/wind_air_referenced_words.md` W4, W7).

Under ``words_frame = ground`` a heading word says the track and a speed word the ground speed: `WordFrame` holds the
smoothed track and ground speed. Under ``air`` a heading word says the heading and a speed word the indicated airspeed,
as a controller says them: at each row the air velocity is the smoothed ground velocity (track, ground speed, the
vertical rate smoothed as the speed is) minus the airport's wind field (`wind.WindField`) at the row's UTC time and
smoothed MSL height; its direction is the heading, its magnitude the true airspeed, and the indicated airspeed is the
true airspeed at the row's height (the executor's conversion, `aerodynamic_model.isa.ias_from_tas_mps`). A row the
field knows no wind at refuses the flight by name (``no wind known``). The angle words read the path over the ground in
both frames. The labeller reads an observed flight in it (`labeller.read`), the landing judge a flown one
(`landing_judge.judge`, layer 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerodynamic_model.isa import ias_from_tas_mps
from traffic_scene.grid import parse_utc
from vocabulary.checks import Smoothed
from vocabulary.piecewise import moving_average
from vocabulary.records import Refused
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import wrap180
from wind.field import NoWindKnown, WindField, air_velocity


@dataclass(frozen=True)
class WordFrame:
    """A flight's rows as the words read them: ``heading_deg`` (compass, unwrapped as the track is: the track under
    ``ground``), ``airspeed_mps`` (the true airspeed: the ground speed under ``ground``; what a turn's bank reads) and
    ``word_speed_mps`` (what a speed word says: the indicated airspeed, or the ground speed)."""

    heading_deg: np.ndarray
    airspeed_mps: np.ndarray
    word_speed_mps: np.ndarray


def word_frame(signals: FlightSignals, smoothed: Smoothed, spec: VocabularySpec, wind: WindField | None) -> WordFrame:
    """The rows of ``signals`` (smoothed as ``smoothed``) in the spec's frame (module docstring); ``wind`` the flight's
    airport's field, given exactly under ``air``."""
    if spec.words_frame == "ground":
        if wind is not None:
            raise ValueError("a ground-referenced spec reads no wind")
        return WordFrame(smoothed.track_deg, smoothed.ground_speed_mps, smoothed.ground_speed_mps)
    if wind is None:
        raise ValueError("an air-referenced spec reads every flight in its airport's wind field")
    if wind.airport != signals.airport:
        raise ValueError(f"{signals.dataset_id} lands at {signals.airport}, the wind field is {wind.airport}'s")
    utc_s = parse_utc(signals.entry_time_utc).timestamp() + signals.time_s
    climb = moving_average(signals.vertical_rate_mps, spec.rows(spec.speed_smoothing_s))
    try:
        air = air_rows(utc_s, smoothed.altitude_m, smoothed.track_deg, smoothed.ground_speed_mps, climb, wind)
    except NoWindKnown as missing:
        raise Refused("no wind known", str(missing)) from None
    return WordFrame(air.heading_deg, air.true_airspeed_mps, air.ias_mps)


@dataclass(frozen=True)
class AirRows:
    """Rows read in the air: ``heading_deg`` (compass, on the branch of the track given), ``true_airspeed_mps``,
    ``ias_mps`` (the indicated airspeed at the row's height) and the wind there, ``wind_east_mps``, ``wind_north_mps``
    (the direction the air moves TO)."""

    heading_deg: np.ndarray
    true_airspeed_mps: np.ndarray
    ias_mps: np.ndarray
    wind_east_mps: np.ndarray
    wind_north_mps: np.ndarray


def air_rows(utc_s: np.ndarray, height_msl_m: np.ndarray, track_deg: np.ndarray, ground_speed_mps: np.ndarray,
             climb_mps: np.ndarray, wind: WindField) -> AirRows:
    """Rows of a ground velocity (the compass ``track_deg``, the horizontal ``ground_speed_mps``, the vertical
    ``climb_mps``) at UTC ``utc_s`` and MSL height ``height_msl_m`` in the air of ``wind``: the ground velocity less the
    field's wind there. The one reading of the air; `word_frame` reads the smoothed rows with it, the Training sets
    their drawn rows. A point the field does not know raises `NoWindKnown`."""
    wind_e, wind_n = wind.at(utc_s, height_msl_m)
    track = np.radians(track_deg)
    air_e, air_n = air_velocity(ground_speed_mps, track, wind_e, wind_n)
    heading = track_deg + wrap180(np.degrees(np.arctan2(air_e, air_n)) - track_deg)
    true_airspeed = np.sqrt(air_e ** 2 + air_n ** 2 + climb_mps ** 2)
    return AirRows(heading, true_airspeed, ias_from_tas_mps(true_airspeed, height_msl_m), wind_e, wind_n)
