"""The two-tier model's side of the Solve view (`docs/apps/frontend/38-solve-view.md` §2–§3).

A `Line` is one model line of the registry (`models.json`): its artefact, executor spec and base, opened once with the
select days' windows, and its three models. It lists the scenes of an airport, describes one scene, and solves an
edited scene with one of its models.

**A scene** is a real window of the select days widened to a span L by stage D's rule (`traffic_windows.multi.aligned`,
D232; the commanded aircraft the model flies, `campaign.flyable.flown_aligned`):
the anchor, the aircraft that join in [the anchor's row 0, + L), and the aircraft in the air at t0 that are taken over.

**The modes** (U2): `single` flies one aircraft alone (its real window with no other flight in the scene); `multiOne`
flies one aircraft in its real window, every other flight on its record; `multiAll` flies the scene's aircraft
together. Every model flies in every mode (C4).

**An edit** of one aircraft (U5, C2, C3) moves its start (`traffic_windows.motion.Move`), shifts its entry time by whole
Δ and may pin its runway (U8). A trained edit is a turn about the airport reference, a height change and a speed scale.
A free edit gives the new position, heading, height and ground speed; it becomes a turn to the new heading and a shift
to the new position. The anchor is the scene's clock: its entry time does not move. A taken-over aircraft starts on its
record at t0 and takes no edit. A recorded aircraft (mode `multiOne`) takes an entry-time shift only.

This module imports torch; the HTTP side reaches it through a worker process (`worker.py`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import aeroviz_backend.paths  # noqa: F401  (puts the repository root and the lanes on the path)
from optimization.optimization_run_config import DEFAULT_MAX_DURATION_S
from optimization.traffic.layer_window import optimizer_window, runway_targets
from geokit import METRES_PER_DEG_LAT, math_enu_to_compass_deg
from labeller.air import AirportWinds
from traffic_windows.motion import Move, NO_MOVE, turned_about_reference
from aerodynamic_model.coordinate_frames import ENUFrame
from ts_transformer.campaign import multi_draw, multi_round, multi_settings, round_loop
from ts_transformer.campaign.round_settings import INPUT_PATHS, CampaignPaths, open_context
from traffic_windows.kinds import B_HEIGHT_M, B_SPEED_SCALE, B_TURN_DEG, D_SHIFT_S
from ts_transformer.campaign.training_attitude import ATTITUDE_FIELDS, attitude_payload, observed_attitudes
from ts_transformer.campaign.training_sets import candidate_hae_minus_msl_m
from ts_transformer.campaign.window_loop import WindowLoop
from ts_transformer.campaign.window_result import WindowResult
from ts_transformer.campaign.window_training_export import sentence_payload
from ts_transformer.repo_layout import this_checkout
from vocabulary.masks.contracts import Rule
from vocabulary.words import RUNWAY
from ts_transformer.campaign.flyable import flown_aligned
from traffic_windows.multi import SPANS_S, Anchors
from traffic_windows.scene import MovedScene, Scene, Window
from ts_transformer.post.traffic_attention import TrafficConfig
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from traffic_scene.grid import OBSERVATION_S

#: The days the scenes come from (C1).
SPLIT = "select"
#: The modes (U2) and each mode's default model (C4).
MODES = ("single", "multiOne", "multiAll")
MODELS = ("base", "singleControl", "multiControl")
DEFAULT_MODEL = {"single": "base", "multiOne": "singleControl", "multiAll": "multiControl"}
#: The answer's ``solver`` (the optimizer's is `optimizer_job.SOLVER`; the page's `SolveSolver` mirrors both).
SOLVER = "twoTier"
#: The trained range of an edit (C2): window B's move (post-training D123) and window D's shift (D103).
TRAINED_RANGE = {"turnDeg": B_TURN_DEG, "heightM": B_HEIGHT_M, "speedScale": B_SPEED_SCALE,
                 "entryShiftS": max(abs(s) for s in D_SHIFT_S)}
#: A value at a trained range's limit is inside it: a slider's end (×1.1 is 1.1 − 1.0 = 0.10000000000000009 > 0.1).
TRAINED_EPS = 1e-9


def within_trained(turn_deg: float, height_m: float, speed_scale: float, entry_shift_s: float) -> bool:
    """Whether a turn, height change, speed scale and entry shift are inside `TRAINED_RANGE` (C2), its limits included."""
    return (abs(turn_deg) <= TRAINED_RANGE["turnDeg"] + TRAINED_EPS
            and abs(height_m) <= TRAINED_RANGE["heightM"] + TRAINED_EPS
            and abs(speed_scale - 1.0) <= TRAINED_RANGE["speedScale"] + TRAINED_EPS
            and abs(entry_shift_s) <= TRAINED_RANGE["entryShiftS"] + TRAINED_EPS)


#: The roles of a scene's aircraft.
ANCHOR, JOINS, TAKEN_OVER = "anchor", "joins", "takenOver"


class SolveRefused(ValueError):
    """A request the engine refuses, by name."""


def callsign_of(key: str) -> str:
    """The callsign in a flight's key (``<ICAO>:<callsign>_<runway>_<icao24>_<landing>``)."""
    return key.split(":", 1)[1].split("_", 1)[0]


@dataclass(frozen=True)
class Edit:
    """One aircraft's edit (module docstring). ``move`` the start's move; ``entry_shift_s`` a whole number of Δ;
    ``runway`` a candidate's index or None (the model's choice); ``free`` whether the user edited freely."""

    move: Move = NO_MOVE
    entry_shift_s: float = 0.0
    runway: int | None = None
    free: bool = False

    def trained(self) -> bool:
        """Whether the edit is inside the trained range (C2)."""
        m = self.move
        return (abs(m.shift_east_m) < 1e-6 and abs(m.shift_north_m) < 1e-6
                and within_trained(m.turn_deg, m.height_m, m.speed_scale, self.entry_shift_s))


NO_EDIT = Edit()


class Line:
    """One model line, opened (module docstring). ``entry`` is its registry entry. Opening reads the select days'
    signals, sentences and windows and the models (about 2.6 GB); it runs no labeller or executor check (the backend
    runs none at its start, D73, A43 — the user, 2026-11-04: the checks took about 29 of the 39 s)."""

    def __init__(self, entry: Mapping[str, Any], device: torch.device = torch.device("cpu")) -> None:
        self.id, self.label = entry["id"], entry["label"]
        single, multi = entry["singleControl"], entry["multiControl"]
        campaigns = {name: this_checkout(item["campaign"]) for name, item in (("single", single), ("multi", multi))}
        records = {name: json.loads((c / "campaign.json").read_text(encoding="utf-8")) for name, c in campaigns.items()}
        inputs = {name: round_loop.inputs_here(r["inputs"]) for name, r in records.items()}
        paths = CampaignPaths.of(inputs["single"])
        if CampaignPaths.of(inputs["multi"]) != paths:
            raise ValueError(f"line {self.id}: its two campaigns read other inputs ({INPUT_PATHS})")
        c_settings = round_loop.settings_of(records["single"])
        d_settings = multi_settings.multi_settings_of(records["multi"])
        separation = {Rule.SEPARATION, Rule.SEPARATION_AS_JUDGED}
        if set(c_settings.masks.rules) - separation != set(d_settings.masks.rules) - separation:
            raise ValueError(f"line {self.id}: its two campaigns fly under other masks but the separation mask "
                             f"(contracts {c_settings.mask_contract}, {d_settings.mask_contract})")
        self.instructions = paths.instructions
        self.context = open_context(paths, device, formal=False,
                                    masks=d_settings.masks, variation=d_settings.executor_variation,
                                    recorded_losses=d_settings.recorded_losses,
                                    data=False, splits=(SPLIT,))    # no check of the code here (D73, A43)
        context = self.context
        base = round_loop.traffic_model(context, c_settings.seed,
                                           TrafficConfig(c_settings.traffic_hidden, c_settings.traffic_heads))
        self.models = {"base": base.eval(),
                       "singleControl": round_loop.round_model(context, c_settings, campaigns["single"],
                                                                  int(single["round"])),
                       "multiControl": multi_round.round_model(context, d_settings, campaigns["multi"],
                                                               int(multi["round"]))}
        data = context.splits[SPLIT]
        self.data = data
        self.anchors = Anchors(data["windows"])
        self.joinable = Anchors(data["commandable"])
        self.real = {w.commanded.key: w for w in data["windows"]}
        self.refused = multi_draw.takeover_rule(data)
        signals_record = json.loads((self.instructions / "signals.json").read_text(encoding="utf-8"))
        self.cycle_s = float(data["start"].params.cycle_s)
        self.hae_minus_msl_m = {code: candidate_hae_minus_msl_m(signals_record["runway_ends_from"], g)
                                for code, g in context.geometries.items()}
        self._scenes: dict[tuple[str, float], list[dict[str, Any]]] = {}
        #: each flight's observed attitude on its signal rows (`training_attitude.observed_attitudes`), by its key in
        #: the signals (a scene key: the dataset id)
        self._observed_attitude: dict[str, dict[str, np.ndarray | None]] = {}
        #: the speaker's wind fields made calm, for the wind switch off (`_calm_winds`)
        self._calm: AirportWinds | None = None

    # ---- the scenes
    @property
    def airports(self) -> list[str]:
        return sorted(self.anchors.by_airport)

    def window_of(self, anchor: str, span_s: float) -> Window:
        """The scene of ``anchor`` and ``span_s`` (module docstring)."""
        if span_s not in SPANS_S:
            raise SolveRefused(f"a scene's span is one of {SPANS_S} s, not {span_s:g}")
        if anchor not in self.real:
            raise SolveRefused(f"{anchor} anchors no scene of the {SPLIT} days")
        return flown_aligned(self.real[anchor], span_s, self.joinable, self.data["sentences"], self.refused)[0]

    def scenes(self, airport: str, span_s: float) -> list[dict[str, Any]]:
        """The scenes of ``airport`` at ``span_s``, in the order of their row 0: each anchor, its row 0 (UTC s), the
        count of its aircraft and of those taken over, and the runways they landed on."""
        if airport not in self.anchors.by_airport:
            raise SolveRefused(f"{airport} has no scene: the airports are {self.airports}")
        key = (airport, span_s)
        if key not in self._scenes:
            flights = self.data["flights"]
            out = []
            for anchor in self.anchors.by_airport[airport]:
                window = self.window_of(anchor.commanded.key, span_s)
                given = window.given_rows()
                runways = sorted({flights[i]["runway"] for i in window.signal_indices})
                out.append({"anchor": anchor.commanded.key, "callsign": callsign_of(anchor.commanded.key),
                            "type": flights[anchor.signal_index]["typecode"], "row0Utc": window.row0_s,
                            "aircraft": len(window.commanded_all), "takenOver": int((given > 0).sum()),
                            "runways": runways})
            self._scenes[key] = out
        return self._scenes[key]

    def scene(self, anchor: str, span_s: float) -> dict[str, Any]:
        """One scene (module docstring): its airport, clock, candidates, aircraft (each with its start as the
        executor's start rule reads it, its observed rows and its trained range) and its recorded traffic."""
        window = self.window_of(anchor, span_s)
        geometry = window.scene.geometry
        flights, interval = self.data["flights"], window.scene.interval_s
        given = window.given_rows()
        starts = self._starts(window, {i: NO_MOVE for i in window.signal_indices})
        aircraft = []
        for m, (record, index) in enumerate(zip(window.commanded_all, window.signal_indices)):
            role = ANCHOR if m == 0 else TAKEN_OVER if given[m] else JOINS
            aircraft.append({"key": record.key, "callsign": callsign_of(record.key),
                             "type": flights[index]["typecode"], "category": record.category,
                             "runway": flights[index]["runway"], "role": role,
                             "entryOffsetS": record.first_step_s - window.first_step_s,
                             "start": starts[index]["start"], "observed": starts[index]["observed"],
                             "editable": role != TAKEN_OVER})
        commanded = {r.key for r in window.commanded_all}
        end_s = window.first_step_s + span_s
        recorded = [self._recorded_track(f, geometry) for f in window.scene.between(window.step0_s, end_s)
                    if f.key not in commanded]
        return {"airport": geometry.code, "anchor": anchor, "spanS": span_s, "intervalS": interval,
                "row0Utc": window.row0_s, "t0Utc": window.first_step_s, "step0Utc": window.step0_s,
                "observationS": OBSERVATION_S, "candidates": self._candidates(geometry),
                "trainedRange": TRAINED_RANGE, "aircraft": aircraft, "recorded": recorded}

    # ---- the solve
    def solve(self, mode: str, anchor: str, span_s: float, model: str, edits: Mapping[str, Edit], *,
              controlled: str | None = None, seed: int = 0, wind_on: bool) -> dict[str, Any]:
        """Fly the scene of ``anchor`` and ``span_s`` in ``mode`` with ``model`` (module docstring). ``controlled``
        names the aircraft of modes `single` and `multiOne` (the anchor when None); ``edits`` by flight key; ``seed``
        the random numbers' seed; ``wind_on`` the page's wind switch (the user 2026-11-21): off, a line of an
        air-referenced artefact flies in no wind — the executor and the masks given 0 m/s, and the model's wind inputs
        (`prior.inputs.wind_components`) 0 (each field made calm, `WindField.calm`); a ground-referenced line reads no
        wind either way. The answer: each aircraft's flown track and outcome, and the recorded traffic."""
        if mode not in MODES:
            raise SolveRefused(f"a mode is one of {MODES}, not {mode!r}")
        if model not in MODELS:
            raise SolveRefused(f"a model is one of {MODELS}, not {model!r}")
        scene = self.window_of(anchor, span_s)
        members = {r.key: (m, r) for m, r in enumerate(scene.commanded_all)}
        controlled = anchor if controlled is None else controlled
        if mode != "multiAll" and (controlled not in members or scene.given_rows()[members[controlled][0]]):
            raise SolveRefused(f"{controlled} is not an aircraft of the scene that may be controlled")
        window = self._edited_window(scene, mode, controlled, edits)
        indices = window.signal_indices
        keys = [r.key for r in window.commanded_all]
        moves = {i: edits.get(k, NO_EDIT).move for i, k in zip(indices, keys)}
        pinned = {i: edits[k].runway for i, k in zip(indices, keys) if k in edits and edits[k].runway is not None}
        started = time.perf_counter()
        inputs = self.context.loop_inputs(SPLIT)
        if not wind_on and inputs.winds is not None:
            inputs = replace(inputs, winds=self._calm_winds(inputs.winds))
        loop = WindowLoop.started(self.models[model], self._start_loop(window, moves, calm_wind=not wind_on),
                                  [window], inputs, pinned_runways=pinned, **self._options(model, mode))
        numbers = [np.random.default_rng([seed, int(i)]) for i in loop.order]
        results = loop.run(numbers)
        compute_s = round(time.perf_counter() - started, 3)     # the model's work: the drawn tracks below are not
        geometry = window.scene.geometry
        executor = loop.speaking.loop.executor
        executed, aero = executor.flown(), executor.inputs.aero_params.cpu().numpy()
        observed = self._observed_attitudes([r.key for r in window.commanded_all])
        flown = []
        for record, index in zip(window.commanded_all, indices):
            b = loop.order.index(index)       # its place in the loop, the speaker and the executor (one window: fixed)
            block = sentence_payload(loop, b, results[b], self.data["sentences"][index].rows.first_row, executed, aero,
                                     self.data["signals"][record.key], self.context.words)
            flown.append(self._flown(window, record, results[b], block, observed[record.key],
                                     edits.get(record.key, NO_EDIT)))
        commanded = set(keys)
        end_s = max(item["times"][-1] for item in flown)
        recorded = [self._recorded_track(f, geometry) for f in window.scene.between(window.step0_s, end_s)
                    if f.key not in commanded]
        return {"airport": geometry.code, "mode": mode, "solver": SOLVER, "model": model, "line": self.id,
                "anchor": anchor,
                "spanS": span_s, "seed": seed, "windOn": wind_on, "t0Utc": window.first_step_s,
                "step0Utc": window.step0_s, "computeS": compute_s, "aircraft": flown, "recorded": recorded}

    def optimizer_scene(self, mode: str, anchor: str, span_s: float, edits: Mapping[str, Edit], *,
                        controlled: str | None = None) -> dict[str, Any]:
        """The edited scene as the optimizer flies it (design §3.4, `optimizer_job.py`): the same window, edits and
        refusals as `solve`. Each commanded aircraft: its scene key, role, the UTC time it is commanded from, its start
        as the page draws it (the executor's start rule with its move; None for an aircraft taken over at t0: the
        optimizer fits its own start on its record there) and its pinned runway. ``window``: the edited window as the
        optimizer flies it, made by the batch's own code (`traffic.layer_window.optimizer_window`, its JSON form): the
        commanded aircraft's scenarios in the order of ``aircraft``, each built from its record's rows from its start and
        flown to its pinned runway, and the window's recorded traffic as the entry shifts moved it, each flight with its
        runway in force and go-around flag (architecture plan step 4.5e: no roster is read)."""
        if mode not in MODES:
            raise SolveRefused(f"a mode is one of {MODES}, not {mode!r}")
        scene = self.window_of(anchor, span_s)
        members = {r.key: (m, r) for m, r in enumerate(scene.commanded_all)}
        controlled = anchor if controlled is None else controlled
        if mode != "multiAll" and (controlled not in members or scene.given_rows()[members[controlled][0]]):
            raise SolveRefused(f"{controlled} is not an aircraft of the scene that may be controlled")
        window = self._edited_window(scene, mode, controlled, edits)
        indices, given = window.signal_indices, window.given_rows()
        moves = {i: edits.get(r.key, NO_EDIT).move for i, r in zip(indices, window.commanded_all)}
        starts = self._starts(window, moves)
        flown, pins = [], {}
        for m, (record, index) in enumerate(zip(window.commanded_all, indices)):
            # every commanded aircraft of the window is flown: in modes `single` and `multiOne` the window is the
            # controlled aircraft's real window, which commands it alone
            edit = edits.get(record.key, NO_EDIT)
            role = ANCHOR if m == 0 else TAKEN_OVER if given[m] else JOINS
            taken = role == TAKEN_OVER
            pin = None if edit.runway is None else window.scene.geometry.candidates[edit.runway].ident
            if pin is not None:
                pins[record.key] = pin
            flown.append({"key": record.key, "role": role,
                          "startUtc": window.first_step_s if taken else record.first_step_s,
                          "start": None if taken else starts[index]["start"], "runway": pin,
                          "trained": edit.trained(), "free": edit.free})
        built = optimizer_window(window, self.data["signals"], runway_targets(window.scene.geometry),
                                 step_s=self.context.words.spec.step_s, horizon_s=DEFAULT_MAX_DURATION_S, runways=pins)
        return {"airport": window.scene.geometry.code, "mode": mode, "anchor": anchor, "spanS": span_s,
                "t0Utc": window.first_step_s, "step0Utc": window.step0_s, "aircraft": flown,
                "window": built.to_json()}

    # ---- the parts
    def _options(self, model: str, mode: str) -> dict[str, Any]:
        """The window loop's options: the multi-aircraft control model's own window input (D212,
        `multi_draw.loop_options`; version 1 archived 2026-11-04), and stage D's rule of who answers for a loss in mode
        `multiAll` (stage C's otherwise: one commanded aircraft)."""
        stage_d = multi_draw.loop_options(self.context)
        options: dict[str, Any] = {"joint": False}
        if model == "multiControl":
            options = {k: v for k, v in stage_d.items() if k != "answering"}
        if mode == "multiAll":
            options["answering"] = stage_d["answering"]
        return options

    def _edited_window(self, scene: Window, mode: str, controlled: str, edits: Mapping[str, Edit]) -> Window:
        """The window flown: in mode `single` the controlled aircraft's real window with no other flight; in `multiOne`
        its real window with the recorded aircraft's entry shifts; in `multiAll` the scene with the joining aircraft's
        entry shifts. Edits of aircraft the mode does not fly, or a field an aircraft does not take, are refused."""
        interval = scene.scene.interval_s
        roles = {r.key: (ANCHOR if m == 0 else TAKEN_OVER if k else JOINS)
                 for m, (r, k) in enumerate(zip(scene.commanded_all, scene.given_rows()))}
        for key, edit in edits.items():
            if abs(edit.entry_shift_s / interval - round(edit.entry_shift_s / interval)) > 1e-9:
                raise SolveRefused(f"{key}: an entry shift is a whole number of {interval:g} s")
        if mode in ("single", "multiOne"):
            window = self.real[controlled]
            if mode == "single":
                if set(edits) - {controlled} or edits.get(controlled, NO_EDIT).entry_shift_s:
                    raise SolveRefused("a single aircraft flies alone: it takes no entry shift and no other aircraft "
                                       "takes an edit")
                own = window.scene.flight(controlled)
                return replace(window, scene=window.scene.with_flights([own]))
            for key, edit in edits.items():
                if key == controlled:
                    if edit.entry_shift_s:
                        raise SolveRefused(f"{key}: the controlled aircraft is the scene's clock; its entry does not move")
                elif edit.move != NO_MOVE or edit.runway is not None:
                    raise SolveRefused(f"{key}: a recorded aircraft flies its record; only its entry time moves")
            shifted = {k: window.scene.flight(k).shifted(e.entry_shift_s, interval)
                       for k, e in edits.items() if k != controlled and e.entry_shift_s}
            if not shifted:
                return window
            return replace(window, scene=MovedScene(window.scene, replaced=shifted),
                           moved=tuple((k, edits[k].entry_shift_s) for k in shifted))
        for key, edit in edits.items():
            if key not in roles:
                raise SolveRefused(f"{key} is not an aircraft of the scene")
            if roles[key] == TAKEN_OVER and edit != NO_EDIT:
                raise SolveRefused(f"{key} is taken over at t0 on its record: it takes no edit")
            if roles[key] == ANCHOR and edit.entry_shift_s:
                raise SolveRefused(f"{key}: the anchor is the scene's clock; its entry does not move")
        shifts = {k: e.entry_shift_s for k, e in edits.items() if e.entry_shift_s}
        if not shifts:
            return scene
        base = scene.scene
        if not isinstance(base, Scene):            # a real window's scene: no record of it is moved yet
            raise TypeError(f"{scene.commanded.key}: a scene's records are moved already ({type(base).__name__})")
        joined, replaced = [], {}
        for item in scene.joined:
            shift = shifts.get(item.record.key, 0.0)
            if not shift:
                joined.append(item)
                continue
            record = item.record.shifted(shift, interval)
            offset = record.first_step_s - scene.first_step_s
            if not 0.0 <= offset < scene.span_s:
                raise SolveRefused(f"{item.record.key}: an entry {offset:g} s after the anchor's is outside the scene's "
                                   f"[0, {scene.span_s:g}) s")
            replaced[item.record.key] = base.flight(item.record.key).shifted(shift, interval)
            joined.append(replace(item, record=record, shift_s=shift))
        return replace(scene, scene=MovedScene(base, replaced=replaced), joined=tuple(joined))

    def _calm_winds(self, winds: AirportWinds) -> AirportWinds:
        """The speaker's wind fields made calm (`AirportWinds.calm`), made once."""
        if self._calm is None:
            self._calm = winds.calm()
        return self._calm

    def _start_loop(self, window: Window, moves: Mapping[int, Move], *, calm_wind: bool = False):
        """The window's start (`Context.start_loop` with each aircraft's own move); ``calm_wind``: flown in no wind
        (`Start.moved`)."""
        start, sentences = self.data["start"], self.data["sentences"]
        joins = {i: int(step) for i, step in zip(window.signal_indices, window.join_steps())}
        given = {i: int(k) for i, k in zip(window.signal_indices, window.given_rows())}
        several, taken = bool(window.joined), any(given.values())

        def started(flights: Sequence[int]):
            ticks: dict[str, Any] = {"join_ticks": {i: joins[i] for i in flights}} if several else {}
            if taken:
                ticks["given"] = {i: given[i] for i in flights}
            return start.moved({i: sentences[i] for i in flights}, {i: moves[i] for i in flights},
                               most_go_arounds=MOST_GO_AROUNDS, device=self.context.device, calm_wind=calm_wind,
                               variation=self.context.variation, **ticks)

        return started

    def _starts(self, window: Window, moves: Mapping[int, Move]) -> dict[int, dict[str, Any]]:
        """Each aircraft's start (by its place in the signals) as the executor's start rule reads it, and its observed
        rows before its start, as positions."""
        loop, order, observed = self._start_loop(window, moves)(sorted(window.signal_indices))
        geometry = window.scene.geometry
        state = loop.executor.inputs.initial_state.cpu().numpy()
        out = {}
        for b, index in enumerate(order):
            lat, lon, height, speed, psi, gamma, _ = (float(v) for v in state[b])
            rows = observed[index]
            out[index] = {"start": {"latDeg": lat, "lonDeg": lon, "heightMslM": height, "headingDeg": math_enu_to_compass_deg(psi),
                                    "speedMps": speed, "pathAngleDeg": math.degrees(gamma)},
                          "observed": self._positions(rows[:, 0], rows[:, 1], rows[:, 2], geometry)}
        return out

    def _flown(self, window: Window, record: Any, result: WindowResult, block: Mapping[str, Any],
               observed: Mapping[str, np.ndarray | None], edit: Edit) -> dict[str, Any]:
        """One commanded aircraft's answer: its track from its row 0, its attitude at each point, its outcome, its loss
        of separation and its landing. Two parts, each drawn as Learning draws it (`training_attitude`): the rows before
        its start are its observed rows as the start moved them, in the observed flight's attitude
        (`observed_attitude`, the heading turned by the edit's turn; the bank and path angle are the record's); from its
        start on, the flight the executor flew on the 2 s rows (``block``: `window_training_export.sentence_payload`, the
        export's own block) in the executor's attitude."""
        geometry = window.scene.geometry
        row0_s = record.first_step_s - OBSERVATION_S
        step_s = self.context.words.spec.step_s
        said = [int(w) for w in result.words[:, RUNWAY] if w >= 0]
        loss = None
        if result.loss is not None:
            loss = {"utc": window.step_s(result.loss_step), "other": result.other}
        # the flight's own start: its first predicted step, or t0 when it is taken over; the executor's cycles count
        # from there, and the crossing's row is a cycle
        start_utc = record.first_step_s + result.given * window.scene.interval_s
        head = block["flownFromRow"]                     # the observed (and given) rows before the executor's first state
        rows = result.states[:head]
        track, flown_attitude = block["track"], block["attitude"]
        turn = edit.move.turn_deg
        signal_rows = slice(block["firstRow"], block["firstRow"] + head)
        head_attitude = {name: None if observed[name] is None else observed[name][signal_rows] for name in ATTITUDE_FIELDS}
        if len(head_attitude["headingDeg"]) != head:
            raise ValueError(f"{record.key}: {len(head_attitude['headingDeg'])} observed attitude rows for {head} rows")
        head_attitude["headingDeg"] = np.mod(head_attitude["headingDeg"] + turn, 360.0)
        head_out = attitude_payload(head_attitude)
        attitude = {name: (None if head_out[name] is None or flown_attitude[name] is None
                           else head_out[name] + flown_attitude[name]) for name in ATTITUDE_FIELDS}
        positions = self._positions(rows[:, 0], rows[:, 1], rows[:, 2], geometry)
        times = row0_s + step_s * np.arange(head + track["rows"])
        crossing = result.crossing
        return {"key": record.key, "callsign": callsign_of(record.key), "outcome": result.outcome,
                "goArounds": result.go_arounds, "givenRows": result.given, "startUtc": start_utc,
                "saidRunway": geometry.candidates[said[-1]].ident if said else None,
                "landing": None if crossing is None else {
                    "runway": geometry.candidates[int(crossing["runway_index"])].ident,
                    "utc": start_utc + float(crossing["at_row"]) * self.cycle_s},
                "loss": loss, "trained": edit.trained(), "free": edit.free, "times": times.tolist(),
                "latDeg": positions["latDeg"] + [round(v, 7) for v in track["latDeg"]],
                "lonDeg": positions["lonDeg"] + [round(v, 7) for v in track["lonDeg"]],
                "heightMslM": positions["heightMslM"] + [round(v, 2) for v in track["heightMslM"]],
                "attitude": attitude}

    def _observed_attitudes(self, keys: Sequence[str]) -> dict[str, dict[str, np.ndarray | None]]:
        """Each flight's observed attitude on its signal rows (`training_attitude.observed_attitudes`: its series rebuilt
        from the arrivals, about 0.1 s a flight and 1 s a call), kept for the line's life."""
        missing = [self.data["signals"][k] for k in keys if k not in self._observed_attitude]
        if missing:
            self._observed_attitude.update(observed_attitudes(self.instructions, missing))
        return {k: self._observed_attitude[k] for k in keys}

    def _recorded_track(self, flight: Any, geometry: Any) -> dict[str, Any]:
        """A recorded flight's track: its key, its times (UTC s) and positions."""
        times = flight.start_s + flight.step_s * np.arange(len(flight.e_m))
        return {"key": flight.key, "callsign": callsign_of(flight.key), "category": flight.category,
                "runway": geometry.candidates[flight.runway_index].ident, "times": times.tolist(),
                **self._positions(flight.e_m, flight.n_m, flight.height_m, geometry)}

    def _positions(self, e: np.ndarray, n: np.ndarray, height: np.ndarray, geometry: Any) -> dict[str, list[float]]:
        lat, lon = geometry.frame.latlon_from_horizontal(np.asarray(e, dtype=np.float64), np.asarray(n, dtype=np.float64))
        return {"latDeg": np.round(lat, 7).tolist(), "lonDeg": np.round(lon, 7).tolist(),
                "heightMslM": np.round(np.asarray(height, dtype=np.float64), 2).tolist()}

    def _candidates(self, geometry: Any) -> list[dict[str, Any]]:
        out = []
        for index, c in enumerate(geometry.candidates):
            lat, lon = geometry.frame.latlon_from_horizontal(c.threshold_e_m, c.threshold_n_m)
            out.append({"index": index, "ident": c.ident, "latDeg": float(lat), "lonDeg": float(lon),
                        "courseDeg": c.course_deg, "elevationM": c.elevation_m,
                        "haeMinusMslM": self.hae_minus_msl_m[geometry.code][c.ident]})
        return out

    def reference(self, airport: str) -> dict[str, float]:
        """The airport reference (the frame's origin), where a trained turn is about, and the frame's projection: east
        = (lon − lonDeg) · metresPerDegLon, north = (lat − latDeg) · metresPerDegLat. The page draws an edit with it."""
        frame = self.context.geometries[airport].frame
        if not isinstance(frame, ENUFrame):
            raise TypeError(f"{airport}: the airport frame is a {type(frame).__name__}, not an east-north frame")
        return {"latDeg": float(frame.lat0), "lonDeg": float(frame.lon0), "metresPerDegLat": float(METRES_PER_DEG_LAT),
                "metresPerDegLon": float(frame.m_per_deg_lon)}


def edit_of(raw: Mapping[str, Any], start: Mapping[str, float], geometry: Any, candidates: Sequence[str]) -> Edit:
    """An edit as the frontend sends it (module docstring), against the aircraft's recorded ``start`` (`Line.scene`'s
    ``start``). A trained edit: ``{"kind": "trained", "turnDeg", "heightM", "speedScale"}``. A free edit:
    ``{"kind": "free", "latDeg", "lonDeg", "headingDeg", "heightMslM", "speedMps"}``. Both: ``entryShiftS`` and
    ``runway`` (an ident or null)."""
    kind = raw["kind"]
    runway = raw["runway"]
    if runway is not None and runway not in candidates:
        raise SolveRefused(f"runway {runway!r} is not a candidate of the airport: {list(candidates)}")
    pin = None if runway is None else list(candidates).index(runway)
    shift = float(raw["entryShiftS"])
    if kind == "trained":
        turn, height, scale = float(raw["turnDeg"]), float(raw["heightM"]), float(raw["speedScale"])
        if not within_trained(turn, height, scale, shift):
            raise SolveRefused(f"a trained edit stays within {TRAINED_RANGE}: got turn {turn:g}°, height {height:g} m, "
                               f"speed × {scale:g}, entry {shift:g} s")
        return Edit(Move(turn_deg=turn, height_m=height, speed_scale=scale), shift, pin, free=False)
    if kind != "free":
        raise SolveRefused(f"an edit is 'trained' or 'free', not {kind!r}")
    turn = (float(raw["headingDeg"]) - start["headingDeg"] + 180.0) % 360.0 - 180.0
    e0, n0 = geometry.frame.horizontal_from_latlon(start["latDeg"], start["lonDeg"])
    e1, n1 = geometry.frame.horizontal_from_latlon(float(raw["latDeg"]), float(raw["lonDeg"]))
    turned_e, turned_n = turned_about_reference(e0, n0, turn)             # the start's own turn, then the shift
    speed = float(raw["speedMps"])
    if speed <= 0.0:
        raise SolveRefused(f"a ground speed is positive, got {speed:g} m/s")
    move = Move(turn_deg=turn, height_m=float(raw["heightMslM"]) - start["heightMslM"],
                speed_scale=speed / start["speedMps"], shift_east_m=float(e1 - turned_e),
                shift_north_m=float(n1 - turned_n))
    return Edit(move, shift, pin, free=True)
