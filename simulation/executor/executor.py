"""The executor's cycle: kinematic state → instructions in force (words in force) → rates → commands → one cycle.

THE CODE IS C++ (`simulation/executor/cpp/`, the module `_executor_cpp`), everywhere the executor flies, the frontend's live
executor included. This module is its Python face for a batch: `Executor` takes the batch's inputs as torch tensors
(`FlightInputs`, `Runways`, `AirportCharts`), hands them to the C++ `Batch`, and gives back torch tensors on the host
(`now`, `done`, `flown` …). The executor lives in the host's memory: a ``device`` given to `take` or `together` is not
read.

Each cycle, in the design's order (each step reads the one before it; `cpp/include/autopilot/flight.hpp`):

1. the lateral law gives the track rate and the heading error; the inverse sets the bank command for them (φ_phys, the
   stopping bank, the roll rate p through the bank's lag);
2. the vertical law gives the path-angle rate at the cycle's mean bank; the inverse sets the load-factor command for it
   (the load band and the stall);
3. the speed law gives the airspeed rate, above the stall speed at that load factor;
4. the inverse sets the thrust command for it (the airframe's thrust range);
5. the plant integrates the cycle, actuators and all.

The actuators start at bank 0, load factor 1 and the first cycle's thrust. The plant's actuators are the aircraft's,
recorded as flown (`Flown.actuators`), and the laws read them (vocabulary D293).

A flight is DONE at the end of the cycle in which the landing judge ends it (the tests are `ends`, the judge's own): an
APPROACH CROSSING of the runway in force R (G false, the threshold plane crossed lined up and within the landing
screen's lateral limit), below R's threshold elevation while before it, a lined-up crossing of another candidate with G
false inside that runway's own limit, a dynamics failure (a non-finite state, no airspeed, or the stall cut-off bound in
the cycle) — or its time limit. A crossing while G is true is not an end. Each go-around word heard gives its flight
`GO_AROUND_EXTRA_S` more time (the cycles are laid out for ``reserve_s``).

THREE WAYS TO FLY, each checked against the spec's reference tracks (`conformance`): a SINGLE-AIRCRAFT BATCH starts
every flight at the batch's cycle 0; a MULTI-AIRCRAFT BATCH gives each flight its own start cycle (``start_cycle``) —
before it the flight waits and records nothing of its own, its first cycle is its own cycle 0, and `flown` hands each
flight's rows from its own cycle 0; the SINGLE FLIGHT is `executor.single`. A flight can be HALTED (`halt`): from then
on it is held, its laws run on copies (what they ask is recorded, a word they refuse is refused), its command row
repeating the last one it flew, and it does not become done.

EACH FLIGHT ITS OWN PARAMETERS: under a `variation.Variation` (one seed, each flight's key) each flight flies its own
draw below the spec's limits; without one every flight flies the spec's values (`executor.variation`). A flight keeps
its parameters in a copy (`take`, `together`): `flight_params`.

On two paths that no caller takes: a waiting flight's words are not read, and a flight not started when `flown` is
called gets its start state and zero commands as its rows.

Design: vocabulary.md §5.3, §5.8, §5.9, §6 (D57, D79, D97); multi_control.md (D188).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
import torch

from executor.in_wind import FlightWinds, require_winds
from executor.inputs import FlightInputs
from executor.frame import AirportCharts, Kinematics
from executor.lateral import RUNWAY_FIELDS, Runways
from executor.params import ExecutorParams
from executor.record import GO_AROUND_EXTRA_S, LIMITS, MODES
from executor.sentence import Sentences, WordsNow
from executor.variation import Variation
from vocabulary.words import Words

try:
    from executor import _executor_cpp as cpp
except ImportError as missing:                       # the module is built, not installed (`cpp/README.md`)
    raise ImportError("the C++ executor is not built: from the repository root, conda activate aeroviz; "
                      "cmake -S simulation/executor/cpp -B simulation/executor/cpp/build && "
                      "cmake --build simulation/executor/cpp/build -j") from missing



@dataclass(frozen=True)
class Flown:
    """What the batch flew, one row per cycle boundary (``states``: ``T + 1``) or per cycle (the rest)."""

    states: torch.Tensor                    # [B, T+1, 7] geodetic
    commands: torch.Tensor                  # [B, T, 3] thrust fraction, bank (the dynamics' sign), load factor, as sent
    actuators: torch.Tensor                 # [B, T+1, 3] what the actuators had reached at each cycle boundary (flown)
    wanted: torch.Tensor                    # [B, T, 3] track rate deg/s, path-angle rate rad/s, speed rate m/s²,
                                            # as the laws asked before the inverse's limits (the speed's before the stall)
    limits: dict[str, torch.Tensor]         # LIMITS → [B, T] bool
    modes: dict[str, torch.Tensor]          # MODES → [B, T] bool, the state AFTER the cycle's law
    runway: torch.Tensor                    # [B, T] long: the runway in force R during each cycle
    done_cycle: torch.Tensor                # [B] long: the cycle at whose end the flight was done (T − 1: never)
    sentence_s: torch.Tensor                # [B, T]: each cycle's sentence time; its words are the ones of the cycle
                                            # that started its row (`sentence`, `judge.words_said`)
    cycle_s: float


def config_of(params: ExecutorParams, words: Words, step_s: float) -> "cpp.Config":
    """The C++ executor's `Config`: the executor spec's parameters and the vocabulary values its laws read. Each word
    says the value at the next step (step targets): the heading, the altitude and the speed are reached one step
    ``step_s`` after they are heard (`vertical.py`: the altitude law solves within the spec's flyable angles)."""
    spec = words.spec
    return cpp.Config(cycle_s=params.cycle_s, bank_rate_deg_s=params.bank_rate_deg_s,
                      time_constants_s=params.time_constants_s, bank_error_gain=params.bank_error_gain,
                      bank_max_deg=params.bank_max_deg, normal_accel_max_mps2=params.normal_accel_max_mps2,
                      speed_floor_stall_ratio=params.speed_floor_stall_ratio,
                      turn_rate_max_deg_s=params.turn_rate_max_deg_s,
                      longitudinal_accel_max_mps2=params.longitudinal_accel_max_mps2,
                      thrust_up_time_constant_s=params.thrust_rising_s,
                      go_around_bank_max_deg=params.go_around_bank_max_deg,
                      capture_accel_mps2=params.capture_accel_mps2, step_s=step_s,
                      descent_angle_max_deg=spec.descent_angle_max_deg,
                      climb_angle_max_deg=spec.climb_angle_max_deg, lined_up_deg=spec.lined_up_deg,
                      air_frame=params.words_frame == "air")


def require_airframe(params: ExecutorParams, bypass_ratio: np.ndarray) -> None:
    """The flights' inputs were built for the spec's airframe: a bypass ratio is NaN exactly under ``fleet``."""
    built = ~np.isnan(bypass_ratio) if params.airframe == "openap" else np.isnan(bypass_ratio)
    if not bool(built.all()):
        raise ValueError(f"the flights' inputs were not built for the spec's airframe {params.airframe!r} (a bypass "
                         f"ratio is NaN exactly under 'fleet', `flights.flight_inputs`)")


def _host(tensor: torch.Tensor, dtype: type = np.float64) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=dtype)


def read_rows(states: np.ndarray, charts: AirportCharts) -> Kinematics:
    """``[B, K, 7]`` geodetic rows of B flights read in their airport frames (``charts``, one row per flight) by the
    C++ executor (`cpp.read_states`), ``[B, K]`` each."""
    chart = torch.stack([charts.lat0_deg, charts.lon0_deg, charts.m_per_deg_lon, charts.elevation_m], dim=1)
    return kinematics_of(cpp.read_states(np.ascontiguousarray(states, dtype=np.float64), _host(chart)))


def words_batch(force: WordsNow) -> "cpp.WordsBatch":
    """The words of one cycle (`sentence.WordsNow`, ``[B]`` tensors) as the C++ executor takes them."""
    return cpp.WordsBatch(runway=_host(force.runway, np.int64), go_around=_host(force.go_around, bool),
                          heading_rel_deg=_host(force.heading_rel_deg), angle_deg=_host(force.angle_deg),
                          level_m=_host(force.level_m), speed_mps=_host(force.speed_mps),
                          issued_step=_host(force.issued_step, np.int64))


def flown_of(record: dict) -> Flown:
    """A C++ record (`flown()`'s dict) as `Flown` (torch tensors on the host)."""
    tensors = {name: torch.from_numpy(record[name]) for name in
               ("states", "commands", "actuators", "wanted", "runway", "done_cycle", "sentence_s")}
    return Flown(**tensors, limits={name: torch.from_numpy(record["limits"][name]) for name in LIMITS},
                 modes={name: torch.from_numpy(record["modes"][name]) for name in MODES}, cycle_s=record["cycle_s"])


def kinematics_of(kin: dict) -> Kinematics:
    return Kinematics(**{name: torch.from_numpy(np.asarray(value)) for name, value in kin.items()})


def _picked(record: object, flights: np.ndarray) -> object:
    """A dataclass of per-flight tensors (and tuples, `AirportCharts.grounds`), rows ``flights``."""
    index = torch.as_tensor(flights, dtype=torch.long)

    def rows(value: object) -> object:
        return tuple(value[i] for i in index.tolist()) if isinstance(value, tuple) else value.cpu()[index]

    return type(record)(**{f.name: rows(getattr(record, f.name)) for f in fields(record)})


class Executor:
    """The executor's cycle over a batch, one cycle at a time (module docstring): `fly` runs it over whole sentences, a
    closed loop interleaves it with the speaker. The words of a cycle are given to `cycle` (or one row's words to
    `fly_row`); everything else lives in the C++ batch. ``inputs`` and ``charts`` are kept, on the host, for the callers
    that read them."""

    def __init__(self, inputs: FlightInputs, runways: Runways, charts: AirportCharts, params: ExecutorParams,
                 words: Words, *, step_s: float, time_limit_s: torch.Tensor,
                 start_cycle: torch.Tensor | None = None, reserve_s: float = 0.0,
                 variation: Variation | None = None, winds: FlightWinds | None = None) -> None:
        """``step_s``: the sentence's row interval (a row's words are heard on the cycle that starts it);
        ``reserve_s``: how much each flight's time limit may still grow (its go-arounds, `GO_AROUND_EXTRA_S` each, at
        most what is left: a go-around past the reserve is flown with no more time);
        ``variation``: each flight's draw (None: every flight the spec's values; module docstring);
        ``winds``: each flight's wind, exactly under an air-referenced spec (`in_wind`)."""
        params.check(words.spec, step_s)
        bypass = _host(inputs.bypass_ratio)
        require_airframe(params, bypass)
        batch = len(time_limit_s)
        if variation is not None and len(variation.keys) != batch:
            raise ValueError(f"a variation of {len(variation.keys)} keys for {batch} flights")
        #: each flight's parameters (module docstring)
        self.flight_params = [params] * batch if variation is None else variation.flight_params(params)
        start = np.zeros(batch, np.int64) if start_cycle is None else _host(torch.as_tensor(start_cycle), np.int64)
        start_utc_s, grids = require_winds(params, winds, _host(charts.elevation_m) + words.highest_height_m)
        table = torch.stack([getattr(runways, name) for name in RUNWAY_FIELDS], dim=2)
        chart = torch.stack([charts.lat0_deg, charts.lon0_deg, charts.m_per_deg_lon, charts.elevation_m], dim=1)
        self.params, self.words, self._step_rows = params, words, int(round(step_s / params.cycle_s))
        self.inputs = _picked(inputs, np.arange(batch))
        self.charts = _picked(charts, np.arange(batch))
        self.batch = cpp.Batch([config_of(p, words, step_s) for p in self.flight_params], initial_state=_host(inputs.initial_state),
                               aero_params=_host(inputs.aero_params), frame_params=_host(inputs.frame_params),
                               max_thrust_n=_host(inputs.max_thrust_n), bypass_ratio=bypass, charts=_host(chart),
                               runways=_host(table), time_limit_s=_host(time_limit_s), start_cycle=start,
                               start_utc_s=start_utc_s,
                               winds=grids, grounds=list(charts.grounds), reserve_s=reserve_s)

    @classmethod
    def _wrapping(cls, batch: "cpp.Batch", like: Executor, inputs: FlightInputs, charts: AirportCharts,
                  flight_params: list[ExecutorParams]) -> Executor:
        out = cls.__new__(cls)
        out.params, out.words, out.inputs, out.charts, out.batch = like.params, like.words, inputs, charts, batch
        out.flight_params = flight_params
        out._step_rows = like._step_rows
        return out

    # ---- what a caller reads (torch tensors on the host)
    @property
    def count(self) -> int:
        """Batch cycles flown."""
        return self.batch.count

    @property
    def cycles(self) -> int:
        """Batch cycles laid out."""
        return self.batch.cycles

    @property
    def done(self) -> torch.Tensor:
        return torch.from_numpy(self.batch.done())

    @property
    def halted(self) -> torch.Tensor:
        return torch.from_numpy(self.batch.halted())

    @property
    def done_cycle(self) -> torch.Tensor:
        """``[B]`` the own cycle at whose end each flight was done (never done: the batch's last cycle minus its start)."""
        return torch.from_numpy(self.batch.done_cycle())

    @property
    def time_limit_s(self) -> torch.Tensor:
        return torch.from_numpy(self.batch.time_limit_s())

    @property
    def state(self) -> torch.Tensor:
        """``[B, 7]`` each flight's geodetic row now."""
        return torch.from_numpy(self.batch.states())

    @property
    def start(self) -> torch.Tensor:
        """``[B]`` long: each flight's start cycle on the batch's clock."""
        return self.count - self.own_cycle()

    @property
    def staggered(self) -> bool:
        """Some flight starts after the batch's cycle 0 (a multi-aircraft batch)."""
        return bool((self.start != 0).any())

    @property
    def step_rows(self) -> int:
        """The cycles of one sentence row."""
        return self._step_rows

    def own_cycle(self) -> torch.Tensor:
        """``[B]`` long: each flight's own cycle about to be flown (negative: it has not started)."""
        return torch.from_numpy(self.batch.own_cycle())

    def now(self) -> Kinematics:
        """The batch's state at the start of the next cycle."""
        return kinematics_of(self.batch.now())

    # ---- flying
    def cycle(self, force: WordsNow, sentence_s: torch.Tensor) -> None:
        """Fly one cycle under the words ``force``, at sentence time ``sentence_s`` (recorded; each flight's own, from
        its start). A flight that has not started takes no part."""
        self.batch.cycle(words_batch(force), _host(sentence_s))

    def fly_row(self, force: WordsNow, cycles: int) -> np.ndarray:
        """Fly ``cycles`` cycles under the same words (one Δ row's), each flight's sentence time its own cycle × the
        cycle (0 before its start): ``[B, cycles, 7]`` the geodetic rows at each cycle's end."""
        return self.batch.fly_cycles(words_batch(force), cycles)

    def rows_of(self, states: np.ndarray) -> Kinematics:
        """``[B, K, 7]`` geodetic rows of this batch's flights read in their airport frames, ``[B, K]`` each."""
        return read_rows(states, self.charts)

    def halt(self, flights: torch.Tensor | np.ndarray) -> None:
        """Hold the flights ``flights`` (``[B]`` bool) from the next cycle on (module docstring)."""
        self.batch.halt(np.asarray(torch.as_tensor(flights).cpu(), dtype=bool))

    def extend_time_limit(self, seconds: torch.Tensor) -> None:
        """Give each flight ``seconds`` (``[B]``, 0 for most) more time — never past the reserve the executor was laid
        out for, and never once a flight is done."""
        self.batch.extend_time_limit(_host(torch.as_tensor(seconds)))

    def take(self, flights: torch.Tensor | np.ndarray | Sequence[int], device: torch.device | None = None) -> Executor:
        """A copy of the flights ``flights`` (``[K]`` long, repeats permitted): everything
        the executor holds of them and nothing of the other flights. Flown on, each copy flies as its original would.
        The cycles flown and their layout are the batch's. ``device`` is not read (module docstring)."""
        given = np.asarray(torch.as_tensor(flights).cpu())
        b = len(self.inputs.initial_state)
        if (given.ndim != 1 or not len(given) or given.dtype.kind not in "iu" or bool((given < 0).any())
                or bool((given >= b).any())):
            raise ValueError(f"a copy takes one or more of the batch's {b} flights, got {given.tolist()}")
        index = given.astype(np.int64)
        return Executor._wrapping(self.batch.take(index), self, _picked(self.inputs, index),
                                  _picked(self.charts, index), [self.flight_params[i] for i in index])

    @staticmethod
    def together(parts: Sequence[tuple[Executor, torch.Tensor, int]], device: torch.device | None = None) -> Executor:
        """Flights of several executors flown on as one multi-aircraft batch: ``parts``
        each an executor, its flights (``[K]`` long, repeats permitted) and the cycles its clock moves later by, so that
        every part is at one cycle. Each flight flies on as its original would. ``device`` is not read."""
        index = [np.asarray(torch.as_tensor(flights).cpu(), dtype=np.int64) for _, flights, _ in parts]
        batch = cpp.Batch.together([(e.batch, i, int(shift)) for (e, _, shift), i in zip(parts, index)])
        first = parts[0][0]
        inputs = [_picked(e.inputs, i) for (e, _, _), i in zip(parts, index)]
        charts = [_picked(e.charts, i) for (e, _, _), i in zip(parts, index)]

        def joined(records: list) -> object:
            def cat(values: list) -> object:
                return sum(values, ()) if isinstance(values[0], tuple) else torch.cat(values)
            return type(records[0])(**{f.name: cat([getattr(r, f.name) for r in records]) for f in fields(records[0])})

        flight_params = [e.flight_params[k] for (e, _, _), i in zip(parts, index) for k in i]
        return Executor._wrapping(batch, first, joined(inputs), joined(charts), flight_params)

    def flown(self) -> Flown:
        """What was flown, each flight's rows from its own cycle 0 (a multi-aircraft batch's later starters end
        earlier: their last row repeats to the batch's length)."""
        return flown_of(self.batch.flown())


def fly(inputs: FlightInputs, sentences: Sentences, runways: Runways, charts: AirportCharts,
        params: ExecutorParams, words: Words, *, time_limit_s: torch.Tensor,
        reserve_s: float, winds: FlightWinds | None = None) -> Flown:
    """Fly every flight's sentence on its own rows (a cycle's sentence time is the time flown, a step's words heard
    on the cycle that starts it), until each is done or its time limit (``reserve_s``: the time its go-arounds may add;
    ``winds``: each flight's wind, exactly under an air-referenced spec; `Executor`)."""
    executor = Executor(inputs, runways, charts, params, words, step_s=sentences.step_s,
                        time_limit_s=time_limit_s, reserve_s=reserve_s, winds=winds)
    device = sentences.rows.device
    for cycle in range(executor.cycles):
        sentence_s = torch.full((len(time_limit_s),), cycle * params.cycle_s, dtype=torch.float64, device=device)
        executor.cycle(sentences.at(sentence_s), sentence_s)
        if bool(executor.done.all()):
            break
    return executor.flown()
