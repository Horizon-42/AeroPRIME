"""Free generation of the prior (Tier-1): the prior draws instructions through the start and the shared closed-loop
step, and the executor flies them. Holds the stored instruction sequences (sentences) of a readout, the readout, and
the draw of flights that a speed readout and a behaviour check take.

Design: prior.md §12 (D64, D68, D72, D96); vocabulary.md (D70, D111); outline.md (D7, D55, D85).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.autopilot.start import Loop
from ts_transformer.campaign.speaking_loop import Generated, SpeakingLoop
from vocabulary.airport import AirportGeometry
from labeller.artefact import ClosedLoopSentence
from vocabulary.words import COLUMNS, UNCHANGED, Words
from ts_transformer.prior.model import Prior
from vocabulary.masks.procedure import Final, ProcedureMasks
from ts_transformer.prior.selection import SIDES
from ts_transformer.prior.speaker import MOST_GO_AROUNDS


#: The temperature of free generation: the model's own distribution (the masks applied).
TEMPERATURE = 1.0


#: The format of a readout's files (``config.json``, ``sentences.npz``, ``readout.json``; `read_sentences`): the
#: probability of each drawn word in the distribution it was drawn from (``word_probability``,
#: `Generated.word_probability`); ``readout.json`` by side (`selection.SIDES`: the flights left out for a faulty track
#: apart), the identity without the val counts; "on the final" under the runway in force before the row, the masks of
#: `procedure-masks-v5`; each flight's words drawn with its own random numbers (`flight_numbers`), whatever the batch;
#: the words the procedure masks blocked at each row (``blocked_<column>``). v6: the masks' columns are the heading,
#: altitude and angle columns (``blocked_heading`` added: rules 4 and 5, `vocabulary.masks.procedure.ProcedureRules`), and
#: ``config.json`` records the rules (``procedure_rules``, `vocabulary.masks.procedure.PROCEDURE_RULES`). A v5 readout is
#: refused by name (the user, 2026-11-14: its select and val readouts are made again under v6).
FREE_GENERATION_SCHEMA = "ts-prior-free-generation-v6"


#: The arrays of ``sentences.npz``.
SENTENCES_FIELDS = {"schema", "index", "sample", "offsets", "words", "word_probability", "go_around_probability",
                    "go_around_permitted",
                    "on_final", "state_offsets", "states", *(f"blocked_{COLUMNS[c]}" for c in ProcedureMasks.columns)}


@dataclass(frozen=True)
class Stored:
    """One sentence of a readout as `read_sentences` gives it back: its flight's place in the split's signals, its
    sample, its words and their probabilities, its states on the 2 s rows from row 0 and its rows' probability and
    permission of "go-around", place on the final and blocked words (`Generated`'s arrays); its row of
    ``sentences.jsonl``."""

    index: int
    sample: int
    words: np.ndarray
    word_probability: np.ndarray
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
                             data["word_probability"][said], data["states"][states],
                             data["go_around_probability"][said], data["go_around_permitted"][said],
                             data["on_final"][said],
                             {c: data[f"blocked_{COLUMNS[c]}"][said] for c in ProcedureMasks.columns}, row))
    return config, stored


def speak_and_fly(model: Prior, loop: Loop, order: Sequence[int], sentences: Mapping[int, ClosedLoopSentence],
                  observed: Mapping[int, np.ndarray], flights: Mapping[int, Mapping[str, Any]], geometries: Mapping[str, AirportGeometry],
                  finals: Mapping[str, Sequence[Final]], words: Words, *,
                  interval_s: float, variant: str, numbers: Sequence[np.random.Generator],
                  device: torch.device, temperature: float = 1.0, procedure_rules: str = "final") -> list[Generated]:
    """The closed loop of the flights ``order`` of ``loop`` (`autopilot.start.start_moved`; module docstring):
    ``sentences``, ``observed`` (the start's observed rows) and ``flights`` (their records in the split's signals) by
    their place in the signals; ``numbers`` each flight's source of random numbers, in ``order`` (`flight_numbers`: five
    for each instruction step drawn); ``procedure_rules``: the procedure masks' rules (`SpeakingLoop`)."""
    if len(numbers) != len(order):
        raise ValueError(f"{len(numbers)} sources of random numbers for {len(order)} flights")
    if loop.most_go_arounds != MOST_GO_AROUNDS:
        raise ValueError(f"the loop was started for {loop.most_go_arounds} go-arounds a flight, the bound is "
                         f"{MOST_GO_AROUNDS} (D68)")
    speaking = SpeakingLoop(model, loop, order, sentences, observed, flights, geometries, finals, words,
                            interval_s=interval_s, variant=variant, device=device, temperature=temperature,
                            procedure_rules=procedure_rules)
    while speaking.observing:
        speaking.observe()
    while speaking.alive.any():
        speaking.step(np.stack([n.random(len(COLUMNS)) for n in numbers]))
    return speaking.generated()


def readout(generated: Sequence[Generated], airports: Mapping[int, str], strata: Mapping[int, str],
            labelled: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """The readout of free generation, for each airport and each stratum of the flight (straight-in or vectored, as the
    sentence file stores it): the sentences and their outcomes; the words drawn in each primitive for each sentence,
    beside the labelled closed-loop sentence's (``labelled``: by the flight's place, its words from the first predicted
    step); the go-arounds drawn and the sentences that reached the most go-arounds of a flight (`MOST_GO_AROUNDS`); the
    probability of "go-around" on the rows on the final (inside the region of the runway in force before the row, under
    which the speaker drew the word) where the masks permitted it (not while a go-around is in force, not after the
    most go-arounds), and those rows. No criterion is applied."""
    groups: dict[tuple[str, str], list[Generated]] = {}
    for g in generated:
        groups.setdefault((airports[g.index], strata[g.index]), []).append(g)
    out: dict[str, Any] = {}
    for (airport, stratum), members in sorted(groups.items()):
        said = np.array([(g.words != UNCHANGED).sum(axis=0) for g in members])
        reference = np.array([(labelled[g.index] != UNCHANGED).sum(axis=0) for g in members])
        final = np.concatenate([g.go_around_probability[g.on_final & g.go_around_permitted] for g in members])
        outcomes = Counter(g.outcome for g in members)
        out.setdefault(airport, {})[stratum] = {
            "sentences": len(members), "outcomes": dict(sorted(outcomes.items())),
            "timed_out": int(sum(g.timed_out for g in members)),
            "words_per_sentence": dict(zip(COLUMNS, said.mean(axis=0).tolist())),
            "labelled_words_per_sentence": dict(zip(COLUMNS, reference.mean(axis=0).tolist())),
            "go_arounds": int(sum(g.go_arounds for g in members)),
            "at_the_bound": int(sum(g.go_arounds >= MOST_GO_AROUNDS for g in members)),
            "go_around_probability_on_final": {"rows": int(len(final)),
                                               "mean": float(final.mean()) if len(final) else None}}
    return out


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
