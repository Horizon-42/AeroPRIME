"""The executor's own parameters, and the constraints the design derives them under.

Every parameter here is the executor's or its judge's; what the vocabulary already fixes (the flyable angles, the step,
the tolerances) is read from the `VocabularySpec`, never restated. Every value here is the decided roll rate, an assumed
actuator time constant (not identified from data; the acceptance runs over the literature's range) or one of the
design's fixed choices (the runner's constants); the decision-altitude check's bounds are no parameter (one definition
with the evaluation module), and a landing is the evaluation's verdict (`landing_judge.landing_verdict`) — the executor takes
nothing from data; this container only checks that a set of values is one the laws can fly:

- every rate, factor, time constant and period finite and positive (first: the other checks divide by them);
- the instruction sequence's row interval (the data's step, or a coarser Δ) a whole number of cycles (the executor
  hears a row's words on the cycle that starts it);
- the plant's integrator stable at every time constant (`plant.require_stable_time_constants`);
- the start rule one of `START_RULES`;
- the airframe one of `AIRFRAMES`, the bank's error gain finite and not negative;
- the flying limits (below) inside their ranges.

THE AIRFRAME: ``fleet`` is one drag polar for every type (`aircraft.aero_params`) and the thrust −0.2 … 1.0 of the
static maximum; ``openap`` is each type's OpenAP clean polar and C_L,max from its published approach speed
(`aircraft.openap_performance`, read into the flight's inputs by `flights.flight_inputs`) and the maximum thrust falling
with speed and altitude (its bypass ratio, `FlightInputs`), the floor −0.2 kept. THE BANK'S ERROR GAIN (a variant
measured against the bank's zig-zag): above 0, the bank's limit — the bank the lateral law may ask for and the bank
command after the roll — is at most this many degrees per degree of the heading error; 0 is no such cap. Both are
settings that came after the spec format: a spec written before them holds neither, and reads as ``fleet`` and 0
(`spec.params_from_dict`).

THE FLYING LIMITS (the user, 2026-11-19: the executor flies as an airliner flies in service, not at the airframe's
structural limits; review and sources in docs/simulation/executor/realism_review.zh.md):

- ``bank_max_deg`` — the largest bank, at most the flyability envelope's 45° (`inverse.BANK_MAX_RAD`);
- ``normal_accel_max_mps2`` — the largest acceleration normal to the path in the vertical plane, ``V |γ̇|``: the load
  factor is held in ``[(cos γ − a/g) / cos φ̄, (cos γ + a/g) / cos φ̄]`` as well as in the envelope's band and under the
  stall; 0 is no such limit;
- ``speed_floor_stall_ratio`` — no airspeed is asked for below this many times the stall speed at the load factor of
  the cycle; at least 1;
- ``turn_rate_max_deg_s`` — the largest turn rate: the bank is at most ``atan(V ω_max / g)``; 0 is no such limit;
- ``longitudinal_accel_max_mps2`` — the largest airspeed rate the speed law asks for, either way; 0 is no such limit;
- ``thrust_up_time_constant_s`` — the thrust's lag while it rises (the engines spool up slower than they spool down);
  0 is the thrust's one time constant both ways;
- ``go_around_bank_max_deg`` — the largest bank in a go-around's climb (G true and the aircraft below the missed
  approach altitude M of the runway in force, `vertical`); 0 is no such limit.

THE CAPTURE (the user, 2026-12-06): ``capture_accel_mps2`` — the vertical acceleration a level class's capture of its
target starts at (`laws.hpp` THE CAPTURE); required, positive and not above the largest normal acceleration where one
is set. Not varied.

All are settings that came after the spec format: a spec without one reads as the executor before it (45°, none, 1,
none, none, the one thrust lag, none; `LATER_SETTINGS`).

THE VARIATION FLOOR (the user, 2026-11-19): ``variation_floor`` — under a variation seed each flight flies its own
draw below the limits above, each varied value's factor uniform in ``[variation_floor, 1]`` (`executor.variation`);
in ``(0, 1]``. A spec without it reads as 1: no flight varies, whatever the seed.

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

from executor.inverse import BANK_MAX_RAD
from vocabulary.masks.motion import Motion
from vocabulary.spec import VocabularySpec

#: Each start rule's window, the seconds before the row its line is fitted through (None: the data plane's centred fit).
START_RULES: dict[str, float | None] = {"displacement-2s": 2.0, "trailing-fit-8s": 8.0, "trailing-fit-15s": 15.0,
                                         "centred-fit-15s": None}
#: The airframes an executor spec may hold (above).
AIRFRAMES = ("fleet", "openap")
#: What the heading and speed words mean (design `docs/wind_air_referenced_words.md` W3): ``ground`` a track and a ground
#: speed, flown with no wind; ``air`` a heading and an indicated airspeed, flown in the airport's wind field.
WORDS_FRAMES = ("ground", "air")
#: The settings added after the spec format, and the value a spec without one reads as (the executor without that
#: setting).
LATER_SETTINGS = {"airframe": "fleet", "bank_error_gain": 0.0, "bank_max_deg": math.degrees(BANK_MAX_RAD),
                  "normal_accel_max_mps2": 0.0, "speed_floor_stall_ratio": 1.0,
                  "turn_rate_max_deg_s": 0.0, "longitudinal_accel_max_mps2": 0.0, "thrust_up_time_constant_s": 0.0,
                  "go_around_bank_max_deg": 0.0, "variation_floor": 1.0, "words_frame": "ground"}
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
    capture_accel_mps2: float         # a level class's capture starts at this vertical acceleration (THE CAPTURE)
    airframe: str = LATER_SETTINGS["airframe"]           # `AIRFRAMES`: the polar and the thrust's range (above)
    bank_error_gain: float = LATER_SETTINGS["bank_error_gain"]   # bank limit ≤ this × heading error (deg/deg); 0: none
    bank_max_deg: float = LATER_SETTINGS["bank_max_deg"]         # the largest bank (THE FLYING LIMITS)
    normal_accel_max_mps2: float = LATER_SETTINGS["normal_accel_max_mps2"]   # the largest V |γ̇|; 0: none
    speed_floor_stall_ratio: float = LATER_SETTINGS["speed_floor_stall_ratio"]   # speed floor ÷ stall speed
    turn_rate_max_deg_s: float = LATER_SETTINGS["turn_rate_max_deg_s"]   # the largest turn rate; 0: none
    longitudinal_accel_max_mps2: float = LATER_SETTINGS["longitudinal_accel_max_mps2"]   # largest |V̇|; 0: none
    thrust_up_time_constant_s: float = LATER_SETTINGS["thrust_up_time_constant_s"]   # τ_x rising; 0: τ_x
    go_around_bank_max_deg: float = LATER_SETTINGS["go_around_bank_max_deg"]   # the go-around climb's bank; 0: none
    variation_floor: float = LATER_SETTINGS["variation_floor"]   # a varied value's least factor (THE VARIATION FLOOR)
    words_frame: str = LATER_SETTINGS["words_frame"]     # `WORDS_FRAMES`: what the heading and speed words mean

    def motion(self, spec: VocabularySpec) -> Motion:
        """How the masks predict an aircraft this executor flies (`vocabulary.masks.motion`): its largest turn rate and
        bank when the spec sets a turn rate, its largest longitudinal acceleration when the spec sets one; for a limit
        the spec does not set, the vocabulary's measured value (`Motion.measured`, the masks before 2026-11-19)."""
        measured = Motion.measured(spec)
        turn = ((self.turn_rate_max_deg_s, self.bank_max_deg) if self.turn_rate_max_deg_s > 0.0
                else (measured.turn_rate_deg_s, measured.bank_max_deg))
        accel = self.longitudinal_accel_max_mps2 if self.longitudinal_accel_max_mps2 > 0.0 else measured.accel_mps2
        return Motion(*turn, accel)

    @property
    def thrust_rising_s(self) -> float:
        """The thrust's lag while it rises: `thrust_up_time_constant_s`, or the one thrust lag where it is 0."""
        return self.thrust_up_time_constant_s or self.thrust_time_constant_s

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
        if self.words_frame not in WORDS_FRAMES:
            raise ValueError(f"words_frame {self.words_frame!r} is none of {WORDS_FRAMES}")
        if not (math.isfinite(self.bank_error_gain) and self.bank_error_gain >= 0.0):
            raise ValueError(f"the bank's error gain {self.bank_error_gain} is not finite and at least 0")
        if not 0.0 < self.bank_max_deg <= math.degrees(BANK_MAX_RAD):
            raise ValueError(f"the largest bank {self.bank_max_deg}° is not in (0, {math.degrees(BANK_MAX_RAD):g}°]")
        if not (math.isfinite(self.normal_accel_max_mps2) and self.normal_accel_max_mps2 >= 0.0):
            raise ValueError(f"the largest normal acceleration {self.normal_accel_max_mps2} m/s² is not finite and at "
                             f"least 0")
        if not (math.isfinite(self.speed_floor_stall_ratio) and self.speed_floor_stall_ratio >= 1.0):
            raise ValueError(f"the speed floor's stall ratio {self.speed_floor_stall_ratio} is not finite and at least 1")
        for name in ("turn_rate_max_deg_s", "longitudinal_accel_max_mps2", "thrust_up_time_constant_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} {value} is not finite and at least 0")
        require_stable_time_constants((self.thrust_rising_s, *self.time_constants_s[1:]))
        if not 0.0 <= self.go_around_bank_max_deg <= math.degrees(BANK_MAX_RAD):
            raise ValueError(f"the go-around climb's largest bank {self.go_around_bank_max_deg}° is not in "
                             f"[0, {math.degrees(BANK_MAX_RAD):g}°]")
        if not (math.isfinite(self.capture_accel_mps2) and self.capture_accel_mps2 > 0.0):
            raise ValueError(f"the capture acceleration {self.capture_accel_mps2} m/s² is not finite and positive")
        if self.capture_accel_mps2 != spec.level_capture_accel_mps2:
            raise ValueError(f"the capture acceleration {self.capture_accel_mps2} m/s² is not the labels' "
                             f"{spec.level_capture_accel_mps2} m/s² (`VocabularySpec.level_capture_accel_mps2`: a "
                             f"level is said where its capture starts)")
        if 0.0 < self.normal_accel_max_mps2 < self.capture_accel_mps2:
            raise ValueError(f"the capture acceleration {self.capture_accel_mps2} m/s² is above the largest normal "
                             f"acceleration {self.normal_accel_max_mps2} m/s²")
        if not 0.0 < self.variation_floor <= 1.0:
            raise ValueError(f"the variation floor {self.variation_floor} is not in (0, 1]")
