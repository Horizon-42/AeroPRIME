"""Run the behaviour check of the prior's code on fixed inputs: training losses, drawn words and probabilities.

The check writes, as JSON: the losses of two steps of training on a fixed synthetic set, and the words and
probabilities the speaker draws with fixed numbers — on the CPU, with one thread. With them: the configuration values a
run reads from the code (`TrainConfig`'s and `PriorConfig`'s defaults: `prior_train`'s), the first-step runway readout
of the trained model, the inputs of fixed rows (`inputs.state_inputs`, `inputs.Heard.inputs` after the words and
positions said), the inputs of a fixed instruction sequence (`inputs.sentence_rows`, its flight key of the real format), the step of a
speaker's closed loop (`speaking_loop.SpeakingLoop`) on an executor
that flies straight (`Straight`): its words, states and records; the selection (`selection.left_out`) over every rule,
stored outcome and mark; `prior_select`'s rule on fixed tables of scores (`select_rules`: a score at exactly twice the
seed scale, a seed scale of 0); and the campaign's settings (`prior_plan.settings`: the seeds, the selection, the
variant, the configurations, free generation, the temperature, the bound of 2 go-arounds a flight) as the code on the
disk sets them. `prior_campaign` runs it as its own process at its start and before each step, and stops when the
answer differs: results of different code are compared once the code is shown to behave the same on fixed inputs,
never by an equal commit or a code fingerprint.

The fixed inputs: the artefact's vocabulary spec and its first airport's candidates and finals (the procedure masks
the speaker speaks under), configuration C's shape (`PriorConfig`'s defaults) and training values (`TrainConfig`'s), a
set of instruction sequences drawn from a fixed seed (`fixed_sentences`), the speaker's numbers from a fixed seed. The
answer holds every number as its float's hex, compared exactly.

    python learning/run_ts.py prior_behaviour --instructions <artefact>

Design: prior.md §5, §12 (D40, D68, D108); multi_control.md (D150, D232).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from scenes.day_split import DaySplit
from vocabulary.airport import AirportGeometry
from landing_judge import OUTCOMES
from labeller.artefact import STATE_COLUMNS, SentenceRows as ClosedLoopRows
from labeller.artefact import load_candidates, load_day_split, load_spec
from vocabulary.interval import on_interval_rows
from ts_transformer.campaign.speaking_loop import SpeakingLoop, flight_numbers
from vocabulary.words import COLUMNS, RUNWAY, UNCHANGED, Words
from ts_transformer.prior.batch import (
    CANDIDATE_MOTION_FEATURES, IN_FORCE_WORDS, OWN_FEATURES, OWN_MOTION_FEATURES, POSITION_COLUMNS, SentenceRows,
    collate,
    variant_features,
)
from ts_transformer.prior.inputs import Heard, sentence_rows, state_inputs
from ts_transformer.prior.model import Prior, PriorConfig
from executor.speed import ApproachWindow
from vocabulary.masks.procedure import Final, ProcedureRules
from labeller.procedure import airport_finals
from ts_transformer.prior.runs import Run, RunData
from ts_transformer.prior.selection import RULES, kept, left_out, side
from ts_transformer.prior.speaker import NUMBERS_PER_ROW, Position, Reach, Speaker
from ts_transformer.prior.train import TrainConfig, first_step_runway, train
from data_roots import repo_path
from executor.in_wind import FlightWinds
from traffic_scene.grid import parse_utc
from wind import field as wind_field

#: The fixed set: sentences, rows, the first predicted step's row, the rows said and the seed.
SENTENCES, ROWS, FIRST, SAID, SEED = 4, 24, 6, 12, 1337
#: Under an air-referenced vocabulary, the fixed wind (east, north, m/s) everywhere and the fixed true airspeed (m/s)
#: the check's aircraft fly at (`fixed_wind`; design `docs/wind_air_referenced_words.md` W6)
FIXED_WIND_MPS, FIXED_AIRSPEED_MPS = (5.0, -3.0), 100.0


def fixed_wind(airport: str, around_utc: str) -> wind_field.WindField:
    """`FIXED_WIND_MPS` everywhere on the field's grid, a day either side of ``around_utc`` (ISO text): the wind of the
    check's aircraft under an air-referenced vocabulary."""
    start = (int(parse_utc(around_utc).timestamp()) // 86_400 - 1) * 86_400
    times = np.arange(start, start + 3 * 86_400, wind_field.TIME_STEP_S, dtype=np.int64)
    heights = np.arange(wind_field.HEIGHT_BOTTOM_M, wind_field.HEIGHT_TOP_M + 1.0, wind_field.HEIGHT_STEP_M)
    shape = (len(times), len(heights))
    zeros = np.zeros(shape, dtype=np.int32)
    return wind_field.WindField(airport, times, heights, np.full(shape, FIXED_WIND_MPS[0]),
                                np.full(shape, FIXED_WIND_MPS[1]), zeros, np.zeros(shape, dtype=np.int8), zeros)


def fixed_air(count: int, words: Words) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """`Position.air` of ``count`` aircraft under an air-referenced vocabulary (`FIXED_AIRSPEED_MPS`,
    `FIXED_WIND_MPS`); None under a ground-referenced one."""
    if words.spec.words_frame != "air":
        return None
    return (np.full(count, FIXED_AIRSPEED_MPS), np.full(count, FIXED_WIND_MPS[0]), np.full(count, FIXED_WIND_MPS[1]))


def fixed_sentences(words: Words, candidates: int, word_values: Sequence[int], *, seed: int = SEED
                    ) -> list[SentenceRows]:
    """`SENTENCES` synthetic sentences of ``candidates`` candidates (`batch.SentenceRows`'s contract: row 0 without
    motion, nothing in force to the first predicted step, which says every column), their inputs and words drawn with
    ``seed``; ``word_values`` the model's counts of each word column."""
    rng = np.random.default_rng(seed)
    features = variant_features("full")
    width = len(features)
    out = []
    for k in range(SENTENCES):
        time_s = np.arange(ROWS, dtype=np.float32) * 4.0
        own = rng.normal(size=(ROWS, len(OWN_FEATURES))).astype(np.float32)
        own[:, OWN_FEATURES.index("no_motion")] = 0.0
        own[0, [OWN_FEATURES.index(name) for name in OWN_MOTION_FEATURES]] = 0.0
        own[0, OWN_FEATURES.index("no_motion")] = 1.0
        vectors = rng.normal(size=(ROWS, candidates, width)).astype(np.float32)
        vectors[0][:, [features.index(name) for name in CANDIDATE_MOTION_FEATURES]] = 0.0
        targets = np.full((ROWS, len(COLUMNS)), UNCHANGED, dtype=np.int64)
        targets[FIRST] = [rng.integers(candidates), *(rng.integers(n) for n in word_values)]
        for r in range(FIRST + 1, ROWS):
            column = int(rng.integers(1, len(COLUMNS)))
            if rng.random() < 0.4:
                targets[r, column] = rng.integers(word_values[column - 1])
        runway = np.full(ROWS, -1, dtype=np.int64)
        runway[FIRST + 1:] = targets[FIRST, RUNWAY]
        heading = np.zeros((ROWS, 2), dtype=np.float32)
        heading[FIRST + 1:] = (0.6, 0.8)
        in_force = np.full((ROWS, len(IN_FORCE_WORDS)), -1, dtype=np.int64)
        in_force[FIRST + 1:] = targets[FIRST, 2:]
        since = np.zeros((ROWS, len(COLUMNS)), dtype=np.float32)
        since[FIRST + 1:] = rng.random((ROWS - FIRST - 1, len(COLUMNS))).astype(np.float32)
        # the positions: every class said says one, the altitude every row (lawful under either way); now and then one
        # alone in a class in force
        positions = np.full((ROWS, len(POSITION_COLUMNS)), np.nan, dtype=np.float32)
        positions_in_force = np.zeros((ROWS, len(POSITION_COLUMNS)), dtype=np.float32)
        for r in range(FIRST, ROWS):
            if r > FIRST:
                positions_in_force[r] = np.where(~np.isnan(positions[r - 1]), positions[r - 1],
                                                 positions_in_force[r - 1])
            said = ((targets[r, RUNWAY + 1:] != UNCHANGED) | (rng.random(len(POSITION_COLUMNS)) < 0.1)
                    | (np.array(POSITION_COLUMNS) == "altitude"))
            positions[r, said] = rng.random(int(said.sum()))
        out.append(SentenceRows(flight_key=f"BEHAVIOUR:{k}", airport="BEHAVIOUR", split="train", first_step=FIRST,
                                time_s=time_s, own=own, candidates=vectors, runway_in_force=runway,
                                go_around=np.zeros(ROWS, dtype=bool), heading_in_force=heading,
                                words_in_force=in_force, since=since, positions_in_force=positions_in_force,
                                targets=targets, target_positions=positions))
    return out


def hexed(values: Any) -> list:
    """Numbers as the hex of their floats (exact), nested as given."""
    return np.vectorize(lambda v: float(v).hex(), otypes=[object])(np.asarray(values, dtype=np.float64)).tolist()


def fixed_inputs(geometry: AirportGeometry) -> dict[str, Any]:
    """The inputs of fixed rows of ``geometry``'s airport (module docstring): the states of a descent along its first
    candidate's extended course."""
    at = np.stack([-12_000.0 + 140.0 * np.arange(ROWS), 30.0 * np.sin(np.arange(ROWS)),
                   geometry.elevation_m + 900.0 - 7.0 * np.arange(ROWS)], axis=1)
    before = np.concatenate((at[:1], at[:-1]))
    own, candidates = state_inputs(at, before, np.arange(ROWS) > 0, geometry, "full", 2.0)
    return {"full": {"own": hexed(own), "candidates": hexed(candidates)}}


#: The normal acceleration of the check's reach (m/s²; `prior.speaker.Reach`): a fixed input of the check, the path
#: angle turning at once (the executor's own setting is not read: a prior runner takes from the executor only its
#: interface, D67).
NORMAL_ACCEL_MPS2 = 0.0


class Straight:
    """An executor of a loop (the start's `Loop`, as `SpeakingLoop` reads it) whose flights fly on in a straight line,
    120 m east and 6 m lower each 2 s row, flight b done after ``3 + 2 b`` rows."""

    def __init__(self, starts: np.ndarray, every: int, most_go_arounds: int, winds: FlightWinds | None) -> None:
        self.state, self.every, self.most_go_arounds, self.row_cycles = starts.copy(), every, most_go_arounds, 2
        self.winds = winds          # each flight's wind (`Loop.winds`): exactly under an air-referenced vocabulary
        self.ends = 3 + 2 * np.arange(len(starts))
        self.steps = 0
        self.halted = np.zeros(len(starts), dtype=bool)
        self.join_ticks = np.zeros(len(starts), dtype=np.int64)        # every flight joins at the first tick
        self.given = np.zeros(len(starts), dtype=np.int64)             # no flight taken over
        self.executor = type("Done", (), {"done_cycle": torch.as_tensor(2 * every * self.ends - 1)})()
        # the reach of a step reads the executor's largest normal acceleration (`SpeakingLoop`: ``loop.params``)
        self.params = type("Params", (), {"normal_accel_max_mps2": NORMAL_ACCEL_MPS2})()

    def rows(self) -> np.ndarray:
        return self.state.copy()

    def approach_window(self, flight: int) -> ApproachWindow:
        """Every flight an A320 at 60 t (the speed floor and ceiling read it)."""
        return ApproachWindow.of("A320", 60_000.0)

    def step(self, words_row: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flown = []
        for _ in range(self.every):
            self.state[~self.halted, 0] += 120.0
            self.state[~self.halted, 2] -= 6.0
            flown.append(self.state.copy())
        self.steps += 1
        return np.stack(flown, axis=1), self.steps >= self.ends

    def halt(self, flights: np.ndarray) -> None:
        self.halted |= flights


def speaking(model: Prior, words: Words, finals: Sequence[Final], days: DaySplit) -> dict[str, Any]:
    """Three flights of ``finals``' airport in `SpeakingLoop` on `Straight` at Δ = 4 s (module docstring)."""
    geometry = finals[0].geometry
    count, every, start = 3, 2, 4
    states = np.zeros((count, start * every + 1, 6))
    states[:, :, 0] = -14_000.0 + 120.0 * np.arange(start * every + 1)[None] + 2_000.0 * np.arange(count)[:, None]
    states[:, :, 2] = geometry.elevation_m + 900.0 - 6.0 * np.arange(start * every + 1)[None]
    states[:, :, 4], states[:, :, 5] = 60.0, -3.0                 # 120 m east and 6 m lower each 2 s row
    rows = {b: type("Rows", (), {"rows": type("R", (), {"start": start, "first_row": 0, "states": states[b]})()})()
            for b in range(count)}
    flights = {b: {"airport": geometry.code, "entry_time_utc": f"{days.days['train'][0]}T11:50:00Z",
                   "dataset_id": f"{geometry.code}:L{b}"} for b in range(count)}
    observed = {b: states[b, : start * every] for b in range(count)}
    entry = flights[0]["entry_time_utc"]
    winds = (None if words.spec.words_frame != "air" else      # cycle 0 of each flight: its first predicted row
             FlightWinds([fixed_wind(geometry.code, entry)] * count,
                         np.full(count, parse_utc(entry).timestamp() + start * every * words.spec.step_s)))
    loop = SpeakingLoop(model, Straight(states[:, -1], every, 2, winds), list(range(count)), rows, observed, flights,
                        {geometry.code: geometry}, {geometry.code: finals}, words, interval_s=4.0,
                        variant="full", device=torch.device("cpu"))
    while loop.observing:
        loop.observe()
    numbers = [flight_numbers(SEED, 0, b) for b in range(count)]
    while loop.alive.any():
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) for n in numbers]))
    return {"words": [loop.said(b).tolist() for b in range(count)],
            "positions": [hexed(loop.positions(b)) for b in range(count)],
            "states": [hexed(loop.states(b)) for b in range(count)],
            "probabilities": hexed(np.stack(loop.speaker.drawn_probability))}


#: The fields of a fixed sentence's rows the check does not write: its names, and ``given`` (the given rows of an
#: aircraft taken over at t0, a field of stage D, 0 in every sentence of stage B; a given row would change the training
#: losses, which the check writes). A field of another stage at its default is not written.
NOT_WRITTEN = ("flight_key", "airport", "split", "given")


def fixed_sentence(said: Sequence[Sequence[int]], positions: Sequence[np.ndarray], geometry: AirportGeometry,
                   words: Words, days: DaySplit) -> dict[str, Any]:
    """The inputs and targets of a fixed closed-loop sentence (`inputs.sentence_rows`, the variant ``full``) at Δ = 4 s: the
    words ``said`` and their positions ``positions`` from its first predicted step (`FIRST`) where the speaker said them
    (`behaviour`'s first aircraft: the same heights, so the grammar takes them) and a flight key of the real format
    (``<airport>:<id>_<runway>_<icao24>_<landing time>``)."""
    every, rows = 2, (FIRST + len(said) - 1) * 2 + 1
    states = np.zeros((rows, len(STATE_COLUMNS)))
    states[:, STATE_COLUMNS.index("e_m")] = -15_000.0 + 200.0 * np.arange(rows)
    states[:, STATE_COLUMNS.index("height_m")] = geometry.elevation_m + 900.0 - 5.0 * np.arange(rows)
    day = days.days["train"][0]
    runway = geometry.candidates[-1].ident
    flight = {"airport": geometry.code, "entry_time_utc": f"{day}T11:50:00Z",
              "dataset_id": f"{geometry.code}:BEH123_{runway}_abc123_{day.replace('-', '')}T115031Z"}
    sentence = ClosedLoopRows(first_row=3, start=FIRST, grid=np.array(said, dtype=np.int16),
                              positions=np.array(positions, dtype=np.float64),
                              correction=np.zeros((len(said), len(COLUMNS)), dtype=bool), states=states,
                              on_interval=on_interval_rows(rows, every))
    got = sentence_rows(sentence, flight, geometry, words, interval_s=4.0, split="train", variant="full")
    return {"full": {name: (hexed(value) if np.asarray(value).dtype.kind == "f" else np.asarray(value).tolist())
                     for name, value in vars(got).items() if name not in NOT_WRITTEN}}


def selection_rules() -> dict[str, Any]:
    """For every rule, stored outcome of the judge and mark of a faulty track: why the rule leaves a sentence out
    (`selection.left_out`, None: kept), whether it keeps it (`selection.kept`, what training reads) and its side
    (`selection.side`, what the readouts read)."""
    return {name: {rule: {outcome: {str(faulty): function(rule, outcome, faulty) for faulty in (False, True)}
                          for outcome in OUTCOMES}
                   for rule in RULES}
            for name, function in (("left_out", left_out), ("kept", kept), ("side", side))}


def campaign_plan() -> list[list[Any]]:
    """`prior_plan.plan` of a fixed formal record, the choice made (configuration E): each step's name, runner and
    arguments (the campaign's directory as ``<campaign>``)."""
    import tempfile

    from ts_transformer.campaign.prior_plan import SEEDS, plan

    record = {"instructions": "artefact", "executor": "executor", "row_interval_s": 4.0, "airports": ["KAAA", "KBBB"],
              "seeds": list(SEEDS), "smoke": None}
    with tempfile.TemporaryDirectory() as directory:
        campaign = Path(directory)
        (campaign / "choice_configuration.json").write_text(json.dumps({"chosen": "E"}), encoding="utf-8")
        return [[step.name, step.runner, [str(a).replace(directory, "<campaign>") for a in step.argv]]
                for step in plan(campaign, record, "cuda")]


def free_generation_draw() -> list[int]:
    """`free_generation.draw` on a fixed set: 30 flights of three airports (KBBB's even places without a
    sentence), 4 of each, seed 1337."""
    from ts_transformer.campaign.free_generation import draw

    flights = [{"airport": ("KAAA", "KBBB", "KCCC")[i % 3]} for i in range(30)]
    sentences = {i: None for i in range(30) if not (i % 3 == 1 and i % 2 == 0)}
    return draw(sentences, flights, ["KAAA", "KBBB", "KCCC"], 4, SEED)


def select_rules() -> dict[str, Any]:
    """`prior_select`'s rule on fixed tables of scores, each at an edge: a score at exactly twice the seed
    scale (within), a seed scale of 0 (the best alone)."""
    from ts_transformer.campaign.prior_choice import SECOND_SEED, VARIANT, arm_name, choose_configuration

    seeds = (1, 2)

    def table(scores: dict[str, float], second: float) -> dict[str, dict[str, Any]]:
        """Each configuration's arm (the first seed) and configuration C's at the second seed."""
        parameters = {"C": 100, "E": 300}
        out = {arm_name(c, VARIANT, seeds[0]): {"score": v, "parameters": parameters[c]} for c, v in scores.items()}
        out[arm_name(SECOND_SEED, VARIANT, seeds[1])] = {"score": second, "parameters": parameters[SECOND_SEED]}
        return out

    edge = table({"C": 1.5, "E": 1.0}, 1.75)           # scale 0.25: C at exactly best + 2 · 0.25, within: C chosen
    zero = table({"C": 1.25, "E": 1.0}, 1.25)          # scale 0: E alone
    return {"edge": choose_configuration(edge, seeds), "zero": choose_configuration(zero, seeds)}


def behaviour(words: Words, finals: Sequence[Final], days: DaySplit) -> dict[str, Any]:
    """The answer of the check (module docstring) on one thread of the CPU; ``finals`` one airport's, ``days`` the
    artefact's day split."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu = torch.device("cpu")
        torch.manual_seed(SEED)
        model = Prior(PriorConfig.from_words(words, "full"))
        sentences = fixed_sentences(words, len(finals), model.config.word_values)
        # two steps: two epochs of one batch each (every sentence in one batch), stopped on the same sentences
        config = replace(TrainConfig(), max_epochs=2, seed=SEED, tokens_per_batch=SENTENCES * ROWS)
        data = RunData(Run(("BEHAVIOUR",)), sentences, [replace(s, split="select") for s in sentences])
        result = train(model, data, config, cpu, lambda line: None)
        model.eval()
        rows = collate(sentences, cpu)
        at = [Position(np.full(SENTENCES, -15_000.0 + 400.0 * r) + 3_000.0 * np.arange(SENTENCES),
                       np.zeros(SENTENCES), np.full(SENTENCES, 900.0 - 10.0 * r), np.full(SENTENCES, 100.0),
                       np.full(SENTENCES, 1.5), fixed_air(SENTENCES, words))
              for r in range(FIRST + SAID)]
        numbers = np.random.default_rng(SEED).random((SAID, SENTENCES, NUMBERS_PER_ROW))
        speaker = Speaker(model, words, [finals] * SENTENCES, capacity=8, rules=ProcedureRules(due_s=4.0),
                          reach=Reach(4.0, NORMAL_ACCEL_MPS2, words.spec.flyable_angles_deg()))
        speaker.observe(rows.between(0, FIRST), at[:FIRST])
        said, positions = [], []
        for r in range(FIRST, FIRST + SAID):
            said.append(speaker.speak(rows.between(r, r + 1), at[r], numbers[r - FIRST]).tolist())
            positions.append(speaker.positions_row.copy())
        probabilities = hexed(np.stack(speaker.drawn_probability))
        runway = first_step_runway(model, sentences, config.tokens_per_batch, cpu)
        heard = Heard(finals[0].geometry, words)
        for r, (row, position) in enumerate(zip(said, positions)):
            heard.hear(np.array(row[0]), position[0], (FIRST + r) * 4.0)
        runway_in_force, go_around, heading, levels, since, held = heard.inputs((FIRST + SAID) * 4.0)
        heard_inputs = {"runway": int(runway_in_force), "go_around": bool(go_around), "heading": hexed(heading),
                        "words": levels.tolist(), "since": hexed(since), "positions": hexed(held)}
        inputs = fixed_inputs(finals[0].geometry)
        sentence = fixed_sentence([row[0] for row in said], [position[0] for position in positions],
                                  finals[0].geometry, words, days)
        loop = speaking(model, words, finals, days)
    finally:
        torch.set_num_threads(threads)
    from ts_transformer.campaign.prior_plan import settings

    return {"settings": settings(), "selection": selection_rules(), "select_rules": select_rules(),
            "campaign_plan": campaign_plan(), "free_generation_draw": free_generation_draw(),
            "sentence_rows": sentence,
            "train_config": asdict(TrainConfig()), "model_config": model.config.to_dict(),
            "first_step_runway": runway,
            "heard": heard_inputs,
            "inputs": inputs, "speaking_loop": loop,
            "train_loss": hexed([row["train_loss_per_step"] for row in result.history]),
            "select_loss": hexed([row["select_loss_per_step"] for row in result.history]),
            "words": said, "probabilities": probabilities}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT)
    args = parser.parse_args(argv)
    instructions = repo_path(args.instructions)
    geometries = load_candidates(instructions)
    first = geometries[sorted(geometries)[0]]
    print(json.dumps(behaviour(Words(load_spec(instructions)), airport_finals(first, root=args.procedure_root),
                               load_day_split(instructions))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
