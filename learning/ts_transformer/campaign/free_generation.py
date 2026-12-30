"""Free generation of the prior (Tier-1): the prior draws instructions through the start and the shared closed-loop
step, and the executor flies them. Holds the stored instruction sequences (sentences) of a readout, the readout, and
the draw of flights that a speed readout and a behaviour check take.

Design: prior.md §12 (D64, D68, D72, D96); vocabulary.md (D70, D111); outline.md (D7, D55, D85).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.autopilot.start import Loop
from ts_transformer.campaign.speaking_loop import Generated, SpeakingLoop
from labeller.air import AirportWinds
from vocabulary.airport import AirportGeometry
from labeller.artefact import ClosedLoopSentence
from landing_judge import LANDED, LANDING_FAILED
from vocabulary.interval import in_force
from vocabulary.positions import positions_in_force
from vocabulary.words import ALTITUDE, ANGLE_CLASSES, COLUMNS, HEADING, UNCHANGED, Words
from ts_transformer.prior.model import Prior
from vocabulary.masks.contracts import DEFAULT_CONTRACT, MaskContract
from vocabulary.masks.procedure import Final, ProcedureMasks
from ts_transformer.prior.selection import SIDES
from ts_transformer.prior.speaker import MOST_GO_AROUNDS, NUMBERS_PER_ROW


#: The temperature of free generation: the model's own distribution (the masks applied).
TEMPERATURE = 1.0


#: The format of a readout's files (``config.json``, ``sentences.npz``, ``readout.json``; `read_sentences`): the
#: probability of each drawn word in the distribution it was drawn from (``word_probability``,
#: `Generated.word_probability`); ``readout.json`` by side (`selection.SIDES`: the flights left out for a faulty track
#: apart), the identity without the val counts; "on the final" under the runway in force before the row, the masks of
#: `procedure-masks-v5`; each flight's words drawn with its own random numbers (`flight_numbers`), whatever the batch;
#: the words the procedure masks blocked at each row (``blocked_<column>``). v6: the masks' columns are the heading,
#: altitude and angle columns (``blocked_heading`` added: rules 4 and 5, `vocabulary.masks.procedure.ProcedureRules`), and
#: ``config.json`` records the mask contract (``mask_contract``, `vocabulary.masks.contracts`, since 2026-11-21; before,
#: the mask groups ``masks`` with ``procedure_masks``, read as their contract by `contracts.readout_contract`;
#: ``procedure_rules`` before 2026-11-20, rewritten in place by the user's order). A v5 readout is
#: refused by name (the user, 2026-11-14: its select and val readouts are made again under v6). v7: each word's position
#: in its class's band (``positions``, `Generated.positions`, NaN none; the prior says positions, stage B handover §10);
#: a v6 readout is refused by name. In v7 too: a sentence whose altitude target in force is missed by more than
#: `ALTITUDE_MISS_M` one row on fails as `ALTITUDE_TARGET_MISSED` (its row in ``sentences.jsonl``; ``outcomes`` with it
#: applied, ``judge_outcomes`` the judge's own), and the positions said beside the labels' (`position_readout`). v8
#: (stage B handover §2.6; no angle column): the masks' columns the heading and altitude; the altitude constraint read
#: only at the rows that said an altitude target (`altitude_misses`); each row's mixture mass outside [L, U]
#: (``truncated_mass``, `Speaker.truncated_mass`) and the share of the rows that hold a position (`position_readout`).
#: v9: the altitude says its position every row, so its column has no held share. v10 (level classes, the user
#: 2026-12-06): the altitude classes doubled, continue then level; a level class may hold its target, the altitude's
#: held share counts the rows under a level class only, `altitude_misses` reads a level class's held target at every
#: row too, and ``levels`` reads the level rows beside the labels' (`level_readout`); a level target has no due row,
#: it is read from the first row the flight comes within `ALTITUDE_MISS_M` of it (the executor's capture, the user
#: 2026-12-06).
FREE_GENERATION_SCHEMA = "ts-prior-free-generation-v11"

#: The altitude hard constraint (stage B handover §2.6): a target said at a row is due one row interval on; a flown
#: height off it by more than this many metres fails the flight.
ALTITUDE_MISS_M = 20.0
#: The outcome of a flight that missed an altitude target (the name: the user, 2026-12-05). The row of the first miss
#: comes before the end the judge read, so it takes precedence over the judge's outcome.
ALTITUDE_TARGET_MISSED = "altitude_target_missed"
#: The bins of the positions read (`position_readout`): tenths of the band.
POSITION_BINS = 10


#: The arrays of ``sentences.npz``.
SENTENCES_FIELDS = {"schema", "index", "sample", "offsets", "words", "positions", "word_probability", "truncated_mass",
                    "go_around_probability", "go_around_permitted", "on_final", "state_offsets", "states",
                    *(f"blocked_{COLUMNS[c]}" for c in ProcedureMasks.columns)}


@dataclass(frozen=True)
class Stored:
    """One sentence of a readout as `read_sentences` gives it back: its flight's place in the split's signals, its
    sample, its words, their positions and their probabilities, its states on the 2 s rows from row 0 and its rows'
    probability and permission of "go-around", place on the final and blocked words (`Generated`'s arrays); its row of
    ``sentences.jsonl``."""

    index: int
    sample: int
    words: np.ndarray
    positions: np.ndarray
    word_probability: np.ndarray
    truncated_mass: np.ndarray
    states: np.ndarray
    go_around_probability: np.ndarray
    go_around_permitted: np.ndarray
    on_final: np.ndarray
    blocked: dict[int, np.ndarray]
    row: dict[str, Any]


def read_sentences(out: Path) -> tuple[dict[str, Any], list[Stored]]:
    """A readout's config and its sentences in the order written, refused unless they are this format's."""
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    with np.load(out / "sentences.npz") as arrays:
        data = {name: arrays[name] for name in arrays.files}
    if config["schema"] != FREE_GENERATION_SCHEMA or set(data) != SENTENCES_FIELDS \
            or str(data["schema"]) != FREE_GENERATION_SCHEMA:
        raise ValueError(f"{out} is not a {FREE_GENERATION_SCHEMA} readout")
    rows = [json.loads(line) for line in (out / "sentences.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(data["index"]):
        raise ValueError(f"{out}: sentences.jsonl holds {len(rows)} sentences, sentences.npz {len(data['index'])}")
    stored = []
    for k, row in enumerate(rows):
        said = slice(int(data["offsets"][k]), int(data["offsets"][k + 1]))
        states = slice(int(data["state_offsets"][k]), int(data["state_offsets"][k + 1]))
        if (int(data["index"][k]), int(data["sample"][k])) != (row["index"], row["sample"]):
            raise ValueError(f"{out}: sentence {k} of sentences.npz is not the one of sentences.jsonl")
        stored.append(Stored(int(data["index"][k]), int(data["sample"][k]), data["words"][said],
                             data["positions"][said], data["word_probability"][said], data["truncated_mass"][said],
                             data["states"][states],
                             data["go_around_probability"][said], data["go_around_permitted"][said],
                             data["on_final"][said],
                             {c: data[f"blocked_{COLUMNS[c]}"][said] for c in ProcedureMasks.columns}, row))
    return config, stored


def speak_and_fly(model: Prior, loop: Loop, order: Sequence[int], sentences: Mapping[int, ClosedLoopSentence],
                  observed: Mapping[int, np.ndarray], flights: Mapping[int, Mapping[str, Any]], geometries: Mapping[str, AirportGeometry],
                  finals: Mapping[str, Sequence[Final]], words: Words, *,
                  interval_s: float, variant: str, numbers: Sequence[np.random.Generator],
                  device: torch.device, temperature: float = 1.0, masks: MaskContract = DEFAULT_CONTRACT,
                  winds: AirportWinds | None = None) -> list[Generated]:
    """The closed loop of the flights ``order`` of ``loop`` (`autopilot.start.start_moved`; module docstring):
    ``sentences``, ``observed`` (the start's observed rows) and ``flights`` (their records in the split's signals) by
    their place in the signals; ``numbers`` each flight's source of random numbers, in ``order`` (`flight_numbers`:
    `NUMBERS_PER_ROW` for each instruction step drawn); ``masks``: the mask contract, ``winds``: the wind fields, given exactly when
    ``variant`` reads the wind (`SpeakingLoop`)."""
    if len(numbers) != len(order):
        raise ValueError(f"{len(numbers)} sources of random numbers for {len(order)} flights")
    if loop.most_go_arounds != MOST_GO_AROUNDS:
        raise ValueError(f"the loop was started for {loop.most_go_arounds} go-arounds a flight, the bound is "
                         f"{MOST_GO_AROUNDS} (D68)")
    speaking = SpeakingLoop(model, loop, order, sentences, observed, flights, geometries, finals, words,
                            interval_s=interval_s, variant=variant, device=device, temperature=temperature,
                            masks=masks, winds=winds)
    while speaking.observing:
        speaking.observe()
    while speaking.alive.any():
        speaking.step(np.stack([n.random(NUMBERS_PER_ROW) for n in numbers]))
    return speaking.generated()


def altitude_misses(words: np.ndarray, positions: np.ndarray, states: np.ndarray, vocabulary: Words, start: int,
                    every: int, elevation_m: float) -> np.ndarray:
    """``[M]`` the metres by which the flown height misses the altitude target said at each word row (``words``,
    ``positions`` [M, 4] from the first predicted step, ``states`` the 2 s rows from row 0 in `STATE_COLUMNS`, their
    height MSL; word row m is the Δ row ``start`` + m, ``every`` 2 s rows apart): |height above E (``elevation_m``, the
    airport's) at the next word row − (lower + p · width)|, the altitude bands being above E, p the position in force
    after the row, under a level class only: a level has no due row (the executor captures it, `laws.hpp` THE CAPTURE)
    and is measured from the first row the flight is within `ALTITUDE_MISS_M` of it since it was said, NaN before (the
    labeller's `due_errors_m` reads from the capture: also the vertical rate within `level_off_rate_mps`); NaN under an angle class (flown as said: no target). NaN at the last word row: no
    target is due (no row after it; its states end where the flight ended)."""
    from labeller.artefact import STATE_COLUMNS

    classes = in_force(words)[:, ALTITUDE].astype(np.int64)
    p = positions_in_force(words, positions)[:, ALTITUDE]
    target = np.asarray(vocabulary.lower[ALTITUDE], float)[classes] + p * np.asarray(vocabulary.width[ALTITUDE],
                                                                                    float)[classes]
    due = (start + np.arange(len(words)) + 1) * every
    height = np.full(len(words), np.nan)
    inside = (np.arange(len(words)) < len(words) - 1) & (due < len(states))
    height[inside] = states[due[inside], STATE_COLUMNS.index("height_m")] - elevation_m
    out = np.abs(height - target)
    level = classes >= ANGLE_CLASSES
    out[~level] = np.nan
    reached = False
    for row in np.flatnonzero(level):
        if row == 0 or not level[row - 1] or classes[row] != classes[row - 1] or p[row] != p[row - 1]:
            reached = False                                     # a new level target
        reached = reached or bool(out[row] <= ALTITUDE_MISS_M)
        if not reached:
            out[row] = np.nan
    return out


def first_miss(misses: np.ndarray) -> int | None:
    """The first word row whose altitude target is missed by more than `ALTITUDE_MISS_M` (`altitude_misses`); None:
    none is."""
    missed = np.flatnonzero(misses > ALTITUDE_MISS_M)
    return int(missed[0]) if len(missed) else None


def position_readout(said: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """For each position column, of the sentences ``said`` (each its words and positions [M, 4]): the positions said
    in `POSITION_BINS` bins of the band; how often a new position is said under an unchanged class (the rows after the
    first whose class is unchanged: those that could hold or update one) and the share of those rows that hold — the
    altitude's also by kind, under an angle class and under a level class (stage B handover §2.6)."""
    def holds(updates: int, could: int) -> dict[str, Any]:
        return {"updates_under_unchanged": updates, "unchanged_rows": could,
                "held_share": 1.0 - updates / could if could else None}

    out = {}
    for column in range(HEADING, len(COLUMNS)):          # the columns with positions: every one after the runway
        drawn, updates, could = [], np.zeros(2, int), np.zeros(2, int)    # [angle, level] (one kind outside the altitude)
        for words, positions in said:
            new = ~np.isnan(positions[:, column])
            drawn.append(positions[new, column])
            unchanged = (words[:, column] == UNCHANGED) & (np.arange(len(words)) > 0)
            level = in_force(words)[:, ALTITUDE] >= ANGLE_CLASSES if column == ALTITUDE else np.zeros(len(words), bool)
            for kind in (0, 1):
                updates[kind] += int((new & unchanged & (level == bool(kind))).sum())
                could[kind] += int((unchanged & (level == bool(kind))).sum())
        counts, _ = np.histogram(np.concatenate(drawn), bins=POSITION_BINS, range=(0.0, 1.0))
        out[COLUMNS[column]] = {"said": int(counts.sum()), "bins": counts.tolist(),
                                **holds(int(updates.sum()), int(could.sum()))}
        if column == ALTITUDE:
            out[COLUMNS[column]]["by_kind"] = {"angle": holds(int(updates[0]), int(could[0])),
                                               "level": holds(int(updates[1]), int(could[1]))}
    return out


#: The rows the end readout reads (`end_readout`): the vertical acceleration over the last 2 s rows, the descent over
#: the last Δ rows (stage B handover §2.6, §6.4).
END_ACCEL_ROWS, END_DESCENT_ROWS = 3, 5
#: The rows' spacing, s: a MIRROR of `VocabularySpec.step_s` (the states' 2 s rows; the readout takes no spec).
END_ROW_S = 2.0
#: A flight ending with an upward vertical acceleration above this, g, is counted as pulled up (handover §6.4).
PULLED_UP_G = 0.02
#: Standard gravity, m/s², for the readout's g.
STANDARD_GRAVITY_MPS2 = 9.80665


def end_readout(states: Sequence[np.ndarray], every: int, load_factors: Sequence[float] | None = None
                ) -> dict[str, Any]:
    """How the flights end (stage B handover §2.6, the pull-up of §6.4), of each one's states [rows, 6] on the 2 s rows
    (`STATE_COLUMNS`): the vertical acceleration over its last `END_ACCEL_ROWS` rows, in g; the largest change of the
    descent from one Δ row (``every`` 2 s rows) to the next over its last `END_DESCENT_ROWS` Δ rows, m; with
    ``load_factors`` (the judge's at each crossing, NaN none) their quantiles. A flight with fewer rows is left out and
    counted."""
    from labeller.artefact import STATE_COLUMNS

    height, rate = STATE_COLUMNS.index("height_m"), STATE_COLUMNS.index("vertical_rate_mps")
    accel, change, short = [], [], 0
    for s in states:
        heights = s[::-1, height][:: every][: END_DESCENT_ROWS + 1][::-1]
        if len(s) < END_ACCEL_ROWS or len(heights) < END_DESCENT_ROWS + 1:
            short += 1
            continue
        accel.append((s[-1, rate] - s[-END_ACCEL_ROWS, rate]) / (END_ROW_S * (END_ACCEL_ROWS - 1)) / STANDARD_GRAVITY_MPS2)
        change.append(float(np.abs(np.diff(np.diff(heights))).max()))

    def q(values: Sequence[float]) -> dict[str, float] | None:
        values = np.asarray(values, dtype=np.float64)
        values = values[~np.isnan(values)]
        return dict(zip(("1", "10", "50", "90", "99"), np.percentile(values, (1, 10, 50, 90, 99)).tolist())) \
            if len(values) else None

    out = {"flights": len(accel), "short": short, "vertical_accel_g_q": q(accel),
           "pulled_up": int((np.asarray(accel) > PULLED_UP_G).sum()), "descent_change_m_q": q(change)}
    if load_factors is not None:
        out["crossing_load_factor_q"] = q(load_factors)
    return out


def level_readout(said: Sequence[np.ndarray], misses: Sequence[np.ndarray] | None = None) -> dict[str, Any]:
    """The level rows of the sentences ``said`` (each its words [M, 4]): the rows
    under a level class in force and their share of every row, the runs of such rows (a run: consecutive rows under a
    level class) and the quantiles of their length in rows; with ``misses`` (each sentence's `altitude_misses`) the
    quantiles of the height's distance from the target at the level rows it measures — from the row its target is
    reached — and the count of the level rows it does not measure, ``unmeasured_level_rows`` (the target not reached
    yet, or the flight ended before the row's due row; the last word row, which has no due row, not counted) (stage B
    handover §2.6)."""
    rows, level_rows, runs, off, unmeasured = 0, 0, [], [], 0
    for m, words in enumerate(said):
        level = in_force(words)[:, ALTITUDE] >= ANGLE_CLASSES
        rows += len(words)
        level_rows += int(level.sum())
        edges = np.flatnonzero(np.diff(np.concatenate(([0], level.astype(np.int8), [0]))))
        runs.extend((edges[1::2] - edges[::2]).tolist())
        if misses is not None:
            off.append(misses[m][level & ~np.isnan(misses[m])])
            unmeasured += int((level & np.isnan(misses[m]))[:-1].sum())
    out: dict[str, Any] = {"rows": rows, "level_rows": level_rows, "level_share": level_rows / rows if rows else None,
                           "runs": len(runs),
                           "run_rows_q": dict(zip(("50", "90", "100"), np.percentile(runs, (50, 90, 100)).tolist()))
                           if runs else None, "off_target_m_q": None,
                           "unmeasured_level_rows": unmeasured if misses is not None else None}
    if misses is not None and off and len(np.concatenate(off)):
        out["off_target_m_q"] = dict(zip(("50", "90", "99", "100"),
                                         np.percentile(np.concatenate(off), (50, 90, 99, 100)).tolist()))
    return out


def truncated_readout(mass: np.ndarray) -> dict[str, Any]:
    """The mixture mass outside its way's heights of the altitude positions drawn (``mass`` [rows], NaN where none was drawn):
    the rows and the mean and quantiles (stage B handover §2.6)."""
    drawn = mass[~np.isnan(mass)]
    if not len(drawn):
        return {"rows": 0}
    return {"rows": int(len(drawn)), "mean": float(drawn.mean()),
            "q": dict(zip(("50", "90", "99", "100"), np.percentile(drawn, (50, 90, 99, 100)).tolist())),
            "over_half": int((drawn > 0.5).sum())}


def readout(generated: Sequence[Generated], airports: Mapping[int, str], strata: Mapping[int, str],
            labelled: Mapping[int, ClosedLoopSentence], vocabulary: Words, every: int,
            geometries: Mapping[str, AirportGeometry]) -> dict[str, Any]:
    """The readout of free generation, for each airport and each stratum of the flight (straight-in or vectored, as the
    sentence file stores it): the sentences and their outcomes; the words drawn in each primitive for each sentence,
    beside the labelled closed-loop sentence's (``labelled``: by the flight's place, its words from the first predicted
    step); the go-arounds drawn and the sentences that reached the most go-arounds of a flight (`MOST_GO_AROUNDS`); the
    probability of "go-around" on the rows on the final (inside the region of the runway in force before the row, under
    which the speaker drew the word) where the masks permitted it (not while a go-around is in force, not after the
    most go-arounds), and those rows; the outcomes with the altitude constraint applied (`outcome`; ``judge_outcomes``
    the judge's), each sentence's largest altitude miss, and the positions said beside the labels' (`position_readout`;
    ``labelled`` the flights' closed-loop sentences, a flight's label counted once for each of its sentences, as the
    generated side counts it; ``every`` the 2 s rows of a row interval; ``geometries`` by airport, their elevations).
    No other criterion is applied."""
    groups: dict[tuple[str, str], list[Generated]] = {}
    for g in generated:
        groups.setdefault((airports[g.index], strata[g.index]), []).append(g)
    out: dict[str, Any] = {}
    for (airport, stratum), members in sorted(groups.items()):
        said = np.array([(g.words != UNCHANGED).sum(axis=0) for g in members])
        reference = np.array([(labelled[g.index].rows.grid != UNCHANGED).sum(axis=0) for g in members])
        final = np.concatenate([g.go_around_probability[g.on_final & g.go_around_permitted] for g in members])
        misses = [altitude_misses(g.words, g.positions, g.states, vocabulary, labelled[g.index].rows.start, every,
                                  geometries[airport].elevation_m) for g in members]
        largest = np.array([np.nanmax(m, initial=0.0) for m in misses])
        outcomes = Counter(outcome(g, m) for g, m in zip(members, misses))
        out.setdefault(airport, {})[stratum] = {
            "sentences": len(members), "outcomes": dict(sorted(outcomes.items())),
            "judge_outcomes": dict(sorted(Counter(g.outcome for g in members).items())),
            "altitude_miss_m": {"largest_per_sentence_q": dict(zip(("50", "90", "99", "100"),
                                                                    np.percentile(largest, (50, 90, 99, 100)).tolist())),
                                "over_bound": int((largest > ALTITUDE_MISS_M).sum())},
            "positions": position_readout([(g.words, g.positions) for g in members]),
            "levels": level_readout([g.words for g in members], misses),
            "labelled_levels": level_readout([labelled[g.index].rows.grid for g in members]),
            "truncated_mass": truncated_readout(np.concatenate([g.truncated_mass for g in members])),
            "labelled_positions": position_readout([(labelled[g.index].rows.grid, labelled[g.index].rows.positions)
                                                    for g in members]),
            "end": end_readout([g.states for g in members], every,
                               [crossing_load_factor(g) for g in members]),
            "labelled_end": end_readout([labelled[g.index].rows.states for g in members], every),
            "timed_out": int(sum(g.timed_out for g in members)),
            "words_per_sentence": dict(zip(COLUMNS, said.mean(axis=0).tolist())),
            "labelled_words_per_sentence": dict(zip(COLUMNS, reference.mean(axis=0).tolist())),
            "go_arounds": int(sum(g.go_arounds for g in members)),
            "at_the_bound": int(sum(g.go_arounds >= MOST_GO_AROUNDS for g in members)),
            "go_around_probability_on_final": {"rows": int(len(final)),
                                               "mean": float(final.mean()) if len(final) else None}}
    return out


def crossing_load_factor(g: Generated) -> float:
    """The judge's load factor at a sentence's landing crossing (its ``evaluation``), NaN for an outcome with no
    landing verdict (a timeout, a crossing of another runway, …)."""
    return g.crossing["evaluation"]["load_factor"] if g.outcome in (LANDED, LANDING_FAILED) else math.nan


def outcome(g: Generated, misses: np.ndarray) -> str:
    """A sentence's outcome: `ALTITUDE_TARGET_MISSED` where an altitude target was missed (`first_miss`), else the
    judge's."""
    return g.outcome if first_miss(misses) is None else ALTITUDE_TARGET_MISSED


def draw(sentences: Mapping[int, ClosedLoopSentence], flights: Sequence[Mapping[str, Any]], airports: Sequence[str],
         per_airport: int, seed: int) -> list[int]:
    """At most ``per_airport`` flights of each of ``airports`` with a closed-loop sentence, drawn at random with ``seed``
    (never the first in order), by their place in the split's signals, in order."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for airport in airports:
        pool = np.array(sorted(i for i in sentences if flights[i]["airport"] == airport))
        out += sorted(rng.choice(pool, size=min(per_airport, len(pool)), replace=False).tolist())
    return out


def draw_inside(sentences: Mapping[int, ClosedLoopSentence], sides: Mapping[int, str],
                flights: Sequence[Mapping[str, Any]], airports: Sequence[str], per_airport: int, seed: int) -> list[int]:
    """`draw` over the flights inside the prior's selection only (``sides``: each sentence's `selection.side`): exactly
    ``per_airport`` at each of ``airports`` (the user, 2026-11-15: 1000 test flights drawn from every flight held 986
    inside). An airport with fewer flights inside is refused (ValueError), never drawn short."""
    inside = {i: sentence for i, sentence in sentences.items() if sides[i] == SIDES[0]}
    short = {airport: count for airport in airports
             if (count := sum(flights[i]["airport"] == airport for i in inside)) < per_airport}
    if short:
        raise ValueError(f"airports {short} have fewer than {per_airport} flights inside the selection")
    return draw(inside, flights, airports, per_airport, seed)
