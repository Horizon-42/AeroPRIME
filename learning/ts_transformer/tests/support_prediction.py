"""The fixture the data tests share: synthetic KRDU series.

The one-tier config fixtures are archived (2026-11-06,
the whole file as it was).
"""

from __future__ import annotations

from ts_transformer.data.series import build_series
from ts_transformer.data.series_settings import SeriesSettings
from ts_transformer.data.synthetic import synthetic_arrivals

AIRPORT, RUNWAY = "KRDU", "05L"


def series(n_flights=8, **settings):
    """Synthetic KRDU arrivals, built into FlightSeries. Returns ``(series, settings)``."""
    config = SeriesSettings(**settings)
    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=n_flights, seed=3)
    series, report = build_series(flights, config, airport=AIRPORT)
    assert report.built == n_flights, report.format()
    return series, config
