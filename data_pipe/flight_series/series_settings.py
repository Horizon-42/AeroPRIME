"""How `data.series.build_series` builds a flight's rows (`SeriesSettings`). Torch-free, so a process that only states
the settings (the instruction signals' parent process) does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass

from aerodynamic_model.coordinate_frames import COORDINATE_FRAME_ENU


@dataclass(frozen=True)
class SeriesSettings:
    """How `build_series` builds a flight's rows: the row step ``dt_s``; ``seq_len``, the observed rows of one window
    (a flight needs ``seq_len + 1`` rows to be built, `minimum_build_samples`); the weights of the fitted tail's and the
    terminal row's positions in the supervision. Every flight is kept (one without aircraft dynamics as a scenario
    without them, C31), the channels are in the threshold's ENU chart and the reference velocities are the track fit's.
    The defaults are those every instruction artefact was built with (its ``signals.json`` records `record`)."""

    dt_s: float = 2.0
    seq_len: int = 60
    fitted_tail_position_weight: float = 0.25
    fitted_terminal_position_weight: float = 1.0

    def __post_init__(self) -> None:
        if not (self.dt_s > 0.0 and self.seq_len >= 1):
            raise ValueError(f"a positive row step and at least one row, not {self.dt_s} s and {self.seq_len}")

    def record(self) -> dict[str, object]:
        """What ``signals.json`` records of the build, and `labeller.flights.rebuild_series` compares: ``dt_s``,
        ``seq_len``, and the names of the one aircraft filter and the one chart (every flight kept, the threshold's ENU
        chart), as every artefact records them."""
        return {"dt_s": self.dt_s, "seq_len": self.seq_len, "aircraft_filter": "all-flights",
                "coordinate_frame": COORDINATE_FRAME_ENU}
