"""The executor's own parameters, and the constraints the design derives them under.

Every parameter here is the executor's or its judge's; what the vocabulary already fixes (the classes' angles, the leads,
the tolerances) is read from the `VocabularySpec`, never restated. Every value here is the decided roll rate, an assumed
actuator time constant (not identified from data; the acceptance runs over the literature's range) or one of the
design's fixed choices (the runner's constants); the decision-altitude check's bounds are no parameter (one definition
with the evaluation module), and a landing is the evaluation's verdict (`judge.landing_verdict`) — the executor takes
nothing from data; this container only checks that a set of values is one the laws can fly:

- every rate, factor, time constant and period finite and positive (first: the other checks divide by them);
- the instruction sequence's row interval (the data's step, or a coarser Δ) a whole number of cycles (the executor
  hears a row's words on the cycle that starts it);
- the plant's integrator stable at every time constant (`plant.require_stable_time_constants`);
- the start rule one of `START_RULES`;
- the airframe one of `AIRFRAMES`, the bank's error gain finite and not negative.

THE AIRFRAME: ``fleet`` is one drag polar for every type (`aircraft.aero_params`) and the thrust −0.2 … 1.0 of the
static maximum; ``openap`` is each type's OpenAP clean polar and C_L,max from its published approach speed
(`aircraft.openap_performance`, read into the flight's inputs by `flights.flight_inputs`) and the maximum thrust falling
with speed and altitude (its bypass ratio, `FlightInputs`), the floor −0.2 kept. THE BANK'S ERROR GAIN (a variant
measured against the bank's zig-zag): above 0, the bank's limit — the bank the lateral law may ask for and the bank
command after the roll — is at most this many degrees per degree of the heading error; 0 is no such cap. Both are
settings that came after the spec format: a spec written before them holds neither, and reads as ``fleet`` and 0
(`spec.params_from_dict`).

THE START RULE: how the executor's start state takes its airspeed, track and path angle from the observed 2 s rows at or
before the row it starts at (`flights.start_kinematics`), and how the stored observed rows of a labelled instruction
sequence (closed-loop sentence) take their track, ground speed and vertical rate. A rule is a least-squares line through
the rows of the seconds before the row: ``displacement-2s`` (the row and the one before), ``trailing-fit-8s``,
``trailing-fit-15s``. ``centred-fit-15s`` is the data plane's own velocity (a fit over 15 s centred on each sample,
which reads up to 7.5 s after the row): measured beside the others for comparison only, and never written into a spec by
`experiments/executor_spec.py` (`FORMAL_START_RULES`).

Design: vocabulary.md §5, §8 (D2, D38, D77); post_training.md (D215).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vocabulary.spec import VocabularySpec

#: Each start rule's window, the seconds before the row its line is fitted through (None: the data plane's centred fit).
START_RULES: dict[str, float | None] = {"displacement-2s": 2.0, "trailing-fit-8s": 8.0, "trailing-fit-15s": 15.0,
                                         "centred-fit-15s": None}
#: The airframes an executor spec may hold (above).
AIRFRAMES = ("fleet", "openap")
#: The settings added after the spec format, and the value a spec without one reads as (the executor without that
#: setting).
LATER_SETTINGS = {"airframe": "fleet", "bank_error_gain": 0.0}
#: The rules an executor spec may hold (`experiments/executor_spec.py`); the centred fit is for comparison only.
FORMAL_START_RULES = ("displacement-2s", "trailing-fit-8s", "trailing-fit-15s")


@dataclass(frozen=True)
class ExecutorParams:
    cycle_s: float                    # Δt, the control period
    bank_rate_deg_s: float            # p, the largest rate the actual bank is rolled at (thesis p, rad/s)
    thrust_time_constant_s: float     # τ_x (thesis τ_T), the thrust actuator's lag (assumed, not identified)
    bank_time_constant_s: float       # τ_φ (thesis τ_μ)
    load_time_constant_s: float       # τ_n
    timeout_factor: float             # the flight's own remaining time × this
    start_rule: str                   # how the start state reads the observed rows before it (`START_RULES`)
    airframe: str = LATER_SETTINGS["airframe"]           # `AIRFRAMES`: the polar and the thrust's range (above)
    bank_error_gain: float = LATER_SETTINGS["bank_error_gain"]   # bank limit ≤ this × heading error (deg/deg); 0: none

    @property
    def time_constants_s(self) -> tuple[float, float, float]:
        """``(τ_x, τ_φ, τ_n)``, in the order of the commands (thrust fraction, bank, load factor)."""
        return self.thrust_time_constant_s, self.bank_time_constant_s, self.load_time_constant_s

    def check(self, spec: VocabularySpec, row_interval_s: float) -> None:
        from executor.plant import require_stable_time_constants

        positive = (self.cycle_s, self.bank_rate_deg_s, *self.time_constants_s, self.timeout_factor)
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("every rate, factor, time constant and period must be finite and positive")
        for name, seconds in (("step", spec.step_s), ("row interval", row_interval_s)):
            if abs(seconds / self.cycle_s - round(seconds / self.cycle_s)) > 1e-9:
                raise ValueError(f"the sentence's {name} {seconds:g} s is not a whole number of {self.cycle_s:g} s cycles")
        require_stable_time_constants(self.time_constants_s)
        if self.start_rule not in START_RULES:
            raise ValueError(f"start rule {self.start_rule!r} is none of {tuple(START_RULES)}")
        if self.airframe not in AIRFRAMES:
            raise ValueError(f"airframe {self.airframe!r} is none of {AIRFRAMES}")
        if not (math.isfinite(self.bank_error_gain) and self.bank_error_gain >= 0.0):
            raise ValueError(f"the bank's error gain {self.bank_error_gain} is not finite and at least 0")
