"""Stage B's Training sets for the Training view (pre-training of the prior): an instruction sequence of the prior (a
prior sentence) flown again by the executor, an airport's samples and the model, source and cohort blocks. The
procedure's limits are the airport's file of every set (`campaign.training_procedure`).

Design: prior.md §7 (D127); vocabulary.md (D69, D73, D90); frontend.md (D109); outline.md (D55).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from traffic_scene.grid import interval_rows
from landing_judge import TIMEOUT, FlownWind
from ts_transformer.autopilot.start import start
from ts_transformer.campaign import training_flights
from ts_transformer.campaign.free_generation import FREE_GENERATION_SCHEMA, Stored
from ts_transformer.campaign.training_sets import (
    FORMATS, ChangedFlight, airport_head, events, flown_sentence, split_flights,
)
from labeller import training_files as stage_a_files
from vocabulary.airport import AirportGeometry
from vocabulary.masks.contracts import readout_contract
from labeller.artefact import STATE_COLUMNS, ClosedLoopSentence, load_signals
from vocabulary.grammar import column_words
from vocabulary.signals import FlightSignals
from vocabulary.spec import READING_RULE
from vocabulary.words import COLUMNS, UNCHANGED, Words
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import CHECKPOINT_SCHEMA
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from ts_transformer.repo_layout import repo_relative


#: The state column of the compass track (`STATE_COLUMNS`).
TRACK = STATE_COLUMNS.index("track_deg")


# ---- the prior's sentences, flown again
def blocked_payload(blocked: Mapping[int, np.ndarray], candidates: int, words: Words) -> dict[str, list[list[int]]]:
    """At each row, the words (vocabulary values) the procedure masks blocked, by primitive name."""
    out = {}
    for column, mask in blocked.items():
        classes = column_words(column, words, candidates)
        out[COLUMNS[column]] = [[int(classes[k]) for k in np.flatnonzero(row)] for row in mask]
    return out


def step_words(loop: Any, said: Sequence[np.ndarray], positions: Sequence[np.ndarray]) -> list[list[np.ndarray]]:
    """Each flight of ``loop`` (`autopilot.start.Loop`, from its first predicted step) told its own words ``said`` at
    their positions ``positions`` (each [M, 4], NaN none: `free_generation.Stored.positions`) one instruction step at a
    time, as free generation told them (`prior_free_generation.speak_and_fly`): a done flight is
    halted and told "unchanged" from then on; a flight must be done at its last word row, or it is refused. Each
    flight's flown 2 s rows, from its first predicted step's state, to the end of the row it was done in."""
    count = len(said)
    flown: list[list[np.ndarray]] = [[row] for row in loop.rows()]
    alive, t = np.ones(count, dtype=bool), 0
    while alive.any():
        # a flight still flying has a word for this row: one not done at its last word was refused there (below)
        row = np.stack([said[b][t] if t < len(said[b]) else np.full(len(COLUMNS), UNCHANGED) for b in range(count)])
        at = np.stack([positions[b][t] if t < len(said[b]) else np.full(len(COLUMNS), np.nan) for b in range(count)])
        rows, done = loop.step(row, at)
        for b in np.flatnonzero(alive):
            flown[b] += list(rows[b])
        wrong = [b for b in np.flatnonzero(alive) if done[b] != (t == len(said[b]) - 1)]
        if wrong:
            raise ValueError(f"flight(s) {wrong[:3]} of the loop: done at another row than their last word when flown "
                             f"again (row {t})")
        alive &= ~done
        loop.halt(~alive)
        t += 1
    return flown


#: The bound on a state flown again, m. MIRROR of `autopilot.conformance.STATE_BOUND_M` (the executor conformance's
#: tolerance), which a runner of the prior may not import; `tests/test_prior_training_export.py` pins it there.
STATE_BOUND_M = 1e-6


def apart(states: np.ndarray, stored: np.ndarray) -> float:
    """The largest difference of two state sequences (`STATE_COLUMNS`), the track wrapped (a track near north may read
    0° on one and 360° on the other); infinite when their shapes differ, NaN when either holds a NaN."""
    if states.shape != stored.shape:
        return math.inf
    difference = np.abs(states - stored)
    difference[:, TRACK] = np.abs((states[:, TRACK] - stored[:, TRACK] + 180.0) % 360.0 - 180.0)
    return float(difference.max())


def fly_again(instructions: Path, executor: Path, split: str, interval_s: float,
              sentences: Mapping[int, ClosedLoopSentence], stored: Sequence[Stored], signals: Sequence[FlightSignals],
              words: Words, *, device: torch.device) -> list[dict[str, Any]]:
    """One sample's sentences (``stored``, each of its own flight) flown again through the start with their own words,
    each refused unless it gives its stored states, outcome, timeout and go-arounds (module docstring); their flown
    payloads, in the order of ``stored``: the block of a flown sentence (`training_export.flown_sentence`, with the
    envelopes of its words) and stage B's own fields. ``signals``: the split's observed flights (each one's identity)."""
    loop, order = start(instructions, split, interval_s, {s.index: sentences[s.index] for s in stored}, executor,
                        most_go_arounds=MOST_GO_AROUNDS, device=device)
    by_index = {s.index: s for s in stored}
    every = interval_rows(interval_s, words.spec.step_s)
    first = sentences[order[0]].rows.start
    flown = step_words(loop, [by_index[i].words for i in order], [by_index[i].positions for i in order])
    ended = np.ceil((loop.executor.done_cycle.cpu().numpy() + 1) / loop.row_cycles).astype(int)
    executed = loop.executor.flown()
    aero = loop.executor.inputs.aero_params.cpu().numpy()
    out = {}
    for b, index in enumerate(order):
        item, sentence, geometry = by_index[index], sentences[index], loop.geometries[b]
        states = np.concatenate((sentence.rows.states[: first * every], np.array(flown[b][: ended[b] + 1])))
        distance = apart(states, item.states)
        if not distance <= STATE_BOUND_M:                  # a NaN state is refused too
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again {distance:.3g} from its "
                             f"readout's states")
        outcome = loop.outcome(b)
        timed_out = outcome.outcome == TIMEOUT                      # why it ended: the judge's
        if (outcome.outcome, timed_out, int(loop.go_arounds[b])) != (
                item.row["outcome"], item.row["timed_out"], item.row["go_arounds"]):
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again to {outcome.outcome} "
                             f"(timeout {timed_out}, {int(loop.go_arounds[b])} go-arounds), the readout's "
                             f"{item.row['outcome']} ({item.row['timed_out']}, {item.row['go_arounds']})")
        # the flight to its outcome on the 2 s rows from the first predicted step, as stage A's Training set draws a
        # replay; its track unrounded: the live segment is checked against it within the executor's bound
        block = flown_sentence(executed, b, geometry, signals[index], item.words,
                               item.positions, interval_s, aero[b], words,
                               outcome=outcome.outcome, end_cycle=outcome.end_row,
                               last_cycle=training_flights.last_state_cycle(outcome.outcome, outcome.end_row),
                               crossing=training_flights.crossing_payload(outcome, executed, b, geometry),
                               flown_wind=FlownWind.of(loop.winds, b))
        out[index] = {
            "sample": item.sample, "rows": len(item.words), "words": item.words.astype(int).tolist(),
            "events": events(item.words, None, geometry, words),
            "wordProbability": stage_a_files.word_probabilities(item.word_probability, item.words),
            "firstRow": sentence.rows.first_row, "startRow": first,
            # the row of the readout's states the executor flew from (the first predicted step)
            "flownFromRow": first * every, **block, "timedOut": timed_out, "goArounds": int(loop.go_arounds[b]),
            "goAroundProbability": stage_a_files.rounded(item.go_around_probability, 4),
            "goAroundPermitted": [int(v) for v in item.go_around_permitted],
            "onFinal": [int(v) for v in item.on_final],
            "blocked": blocked_payload(item.blocked, len(geometry.candidates), words)}
    return [out[s.index] for s in stored]


# ---- one airport
def chosen_flights(stored: Sequence[Stored], airport: str, per_airport: int, seed: int) -> list[int]:
    """At most ``per_airport`` of the airport's flights in the readout, drawn at random with ``seed`` (never the
    first in order — the readout's flights are in the order of the signals, by callsign), by their place in the signals,
    in order."""
    pool = sorted({item.index for item in stored if item.row["airport"] == airport})
    order = np.random.default_rng(seed).permutation(len(pool))
    return sorted(pool[k] for k in order[:per_airport])


def build_airport(airport: str, readout: dict[str, Any], stored: Sequence[Stored], params: Any, words: Words, *,
                  per_airport: int, seed: int, device: torch.device
                  ) -> tuple[list[dict[str, Any]], AirportGeometry, list[ChangedFlight]]:
    """The airport's flights (module docstring): each one's payload of stage A's Training set
    (`training_sets.split_flights` at the prior's Δ: the head and the closed-loop sentence flown again) with its
    sentences of every sample; and the drawn flights left out because today's executor flies their closed-loop sentence
    otherwise (D305)."""
    instructions, executor = Path(readout["instructions"]), Path(readout["executor"])
    split, interval = readout["split"], float(readout["row_interval_s"])
    drawn = chosen_flights(stored, airport, per_airport, seed)
    id_of = {s.index: s.row["dataset_id"] for s in stored if s.index in drawn}
    found = split_flights(instructions, split, [id_of[i] for i in drawn], (interval,), params, words, device=device)
    heads, geometry = found.payloads, found.geometry
    kept = set(found.kept([id_of[i] for i in drawn]))
    indices = [i for i in drawn if id_of[i] in kept]
    mine = [s for s in stored if s.index in indices]
    signals = load_signals(instructions, split)                 # each flight's identity, for the judge's reading
    stored_loop = training_flights.stored_closed_loop(instructions, split, interval, words)
    sentences = {i: training_flights.owned_sentence(stored_loop[i]) for i in indices}
    del stored_loop
    said: dict[int, list[dict[str, Any]]] = {i: [] for i in indices}
    for sample in sorted({s.sample for s in mine}):
        one = [s for s in mine if s.sample == sample]
        for s, payload in zip(one, fly_again(instructions, executor, split, interval, sentences, one, signals, words,
                                             device=device)):
            said[s.index].append(payload)
    for head, index in zip(heads, indices, strict=True):
        head["prior"] = said[index]
    return heads, geometry, found.changed


# ---- the set's head
def model_block(readout: dict[str, Any], prior_dir: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Which prior drew the set's sentences and how (the readout's record), and the prior's own settings
    (`prior.checkpoint.trained_settings`)."""
    return {"prior": prior_dir, "run": readout["prior_run"], "checkpointSha256": readout["checkpoint_sha256"],
            "selection": readout["selection"], "rowIntervalS": float(readout["row_interval_s"]),
            "temperature": readout["temperature"], "mostGoArounds": readout["most_go_arounds"],
            "procedureMasks": readout_contract(readout).name, "settings": settings}


def source_block(readout_dir: str, readout: dict[str, Any], words: Words, opened: dict[str, Any], git: dict[str, Any],
                 *, smoke: bool, device: str, claim: dict[str, str] | None) -> dict[str, Any]:
    """What the set was exported from. The artefact and the executor spec are named
    relative to the repository (`repo_relative`): the live executor opens them from its own checkout, never from the
    worktree a readout happened to run in. ``claim``: the claim of the val read the set was exported under (its flights
    are of val), None for every other set."""
    return {"readout": readout_dir, "readoutGit": readout["git"], "readoutSmoke": readout["smoke"],
            "validationClaim": claim,
            "instructions": repo_relative(Path(readout["instructions"])),
            "executor": repo_relative(Path(readout["executor"])), "specSha256": words.spec.sha256,
            "executorSpecSha256": opened["sha256"], "git": git, "smoke": smoke,
            "device": device}


def cohort_block(readout: dict[str, Any], flights: int, per_airport: int, seed: int, readout_flights: int,
                 changed: Sequence[ChangedFlight]) -> dict[str, Any]:
    """Which of the readout's flights the set holds (no silent sample: how many, of how many, drawn how, and the drawn
    flights left out because today's executor flies their closed-loop sentence otherwise, D305)."""
    return {"split": readout["split"], "flights": flights, "perAirport": per_airport, "seed": seed,
            "samples": readout["samples"], "readoutSeed": readout["seed"], "readoutFlights": readout_flights,
            "drawnFrom": "a seeded draw of the airport's flights in the free-generation readout (itself a seeded draw)",
            "changedByExecutor": [c.to_json() for c in changed]}


def sample_of(set_id: str, geometry: AirportGeometry, hae_minus_msl_m: dict[str, float], source: dict[str, Any],
              model: dict[str, Any], cohort: dict[str, Any], words: Words, cycle_s: float, flights: list[dict[str, Any]]
              ) -> dict[str, Any]:
    """A set's sample: its head (formats, source, the model, cohort, vocabulary, the airport frame, the candidates with
    their HAE − MSL) and its flights, each given its runway's HAE − MSL."""
    for flight in flights:
        flight["haeMinusMslM"] = hae_minus_msl_m[flight["runway"]]
    return {"schema": files.SAMPLE_SCHEMA, "setId": set_id, "airport": geometry.code, "readingRule": READING_RULE,
            "formats": {**FORMATS, "freeGeneration": FREE_GENERATION_SCHEMA, "checkpoint": CHECKPOINT_SCHEMA},
            "source": source, "model": model, "cohort": cohort,
            **airport_head(geometry, hae_minus_msl_m, words, cycle_s),
            "flights": flights}


def index_entry(set_id: str, name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """A set as its airport's index lists it, under the ``name`` its exporter gave it."""
    model = sample["model"]
    return {"id": set_id, "name": name, "kind": files.SET_KIND, "readingRule": READING_RULE,
            "title": f"base model ({model['selection']}) · free generation at Δ {model['rowIntervalS']:g} s · "
                     f"{sample['cohort']['split']}",
            "file": f"{set_id}/{files.SAMPLE_FILE}", "flights": len(sample["flights"]),
            "sentences": sum(len(flight["prior"]) for flight in sample["flights"]), "formats": sample["formats"],
            "model": model, "cohort": sample["cohort"], "source": sample["source"]}
