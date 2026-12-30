"""The common-true-time metric (`geometry.metrics`).

Split from `test_ts_transformer.py` on 2026-09-10 (review §4.6); the test of the one-tier config's selection default is
archived with that config (2026-11-06).
"""


import numpy as np
import pytest

from geokit import WGS84_E2
import ts_transformer.data.channels as ch
from aerodynamic_model.coordinate_frames import ENUFrame
from ts_transformer.geometry.metrics import common_physical_time_flight_metrics

#: A frame at the equator and sea level: one chart metre east is one metre on the ground there, one metre north is
#: ``1 − e²`` of a metre (the meridional radius over the semi-major axis).
FRAME = ENUFrame(lat0=0.0, lon0=0.0, alt0=0.0)


def test_common_physical_time_metric_penalizes_an_early_ending_prediction():
    anchor = np.zeros(len(ch.CHANNELS))
    truth = np.zeros((2, len(ch.CHANNELS)))
    truth[:, ch.IDX["e"]] = [50.0, 100.0]
    predicted = np.zeros((1, len(ch.CHANNELS)))
    predicted[0, ch.IDX["e"]] = 50.0

    block = common_physical_time_flight_metrics(
        anchor_values=anchor,
        predicted_values=predicted,
        predicted_offsets_s=np.array([5.0]),
        predicted_final_time_s=5.0,
        truth_values=truth,
        truth_offsets_s=np.array([5.0, 10.0]),
        true_final_time_s=10.0,
        frame=FRAME,
        points=2,
    )

    # The old overlap-only metric saw only the exact 5 s point and returned zero.  The
    # common grid holds the predicted endpoint through the true 10 s horizon.
    assert block["ade_m"] == pytest.approx(25.0)
    assert block["fde_m"] == pytest.approx(50.0)
    assert block["final_time_error_s"] == pytest.approx(-5.0)
    assert block["coverage_ratio"] == pytest.approx(0.5)


def test_common_physical_time_metric_uses_the_truth_path_frame_on_the_ground():
    anchor = np.zeros(len(ch.CHANNELS))
    truth = np.zeros((2, len(ch.CHANNELS)))
    truth[:, ch.IDX["e"]] = [100.0, 200.0]
    predicted = truth.copy()
    predicted[:, ch.IDX["n"]] = 50.0

    block = common_physical_time_flight_metrics(
        anchor_values=anchor,
        predicted_values=predicted,
        predicted_offsets_s=np.array([1.0, 2.0]),
        predicted_final_time_s=2.0,
        truth_values=truth,
        truth_offsets_s=np.array([1.0, 2.0]),
        true_final_time_s=2.0,
        frame=FRAME,
        points=2,
    )

    assert block["along_track_m"]["mean_abs"] == pytest.approx(0.0, abs=1e-6)
    assert block["cross_track_m"]["mean_signed"] == pytest.approx(50.0 * (1.0 - WGS84_E2), abs=1e-4)
    assert block["vertical_m"]["mean_abs"] == pytest.approx(0.0, abs=1e-9)


def test_common_physical_time_metric_rejects_nonfinite_or_nonmonotonic_paths():
    anchor = np.zeros(len(ch.CHANNELS))
    path = np.zeros((2, len(ch.CHANNELS)))
    arguments = dict(
        anchor_values=anchor,
        predicted_values=path,
        predicted_final_time_s=2.0,
        truth_values=path,
        truth_offsets_s=np.array([1.0, 2.0]),
        true_final_time_s=2.0,
        frame=FRAME,
        points=2,
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        common_physical_time_flight_metrics(
            **arguments, predicted_offsets_s=np.array([1.0, 1.0])
        )
    bad = path.copy()
    bad[0, ch.IDX["u"]] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        common_physical_time_flight_metrics(
            **{**arguments, "predicted_values": bad},
            predicted_offsets_s=np.array([1.0, 2.0]),
        )
