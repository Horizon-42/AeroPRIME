"""The speed primitive's values (speed words), read from one flight's speed in the words' frame: a speed word says a
value, as the class whose band holds it and its position there (`vocabulary.positions`).

The smoothed speed is fitted against time by straight pieces, and the fitted line is read step by step
(`labeller.steps`, `read_speed`): a row says a word where the class or the position of its fitted speed differs from
the one in force. A change of speed therefore says a word at each new position it reaches, so the time between the words
gives its rate. The words run to the approach's end: on the final too, and through a go-around. There is no
"unspecified" speed (v9, the user 2026-12-01: the model is the controller and the autopilot together, so the 5 NM limit
of 7110.65BB 5-7-1 b.4 on a controller's speeds does not bind it).

A flight with go-arounds has one reading per approach (`read_speed` on each approach's rows: from row 0 or the
go-around row before it to the next go-around row or the end). Each word says the speed at the next step (step
targets): the words are said one step before the rows they are read at here (`records.said_earlier`, in
`read.read_flight`, after every approach is read), and each word's span is judged from where it is due
(`vocabulary.checks.span_checks`).

Design: vocabulary.md §3.6, §4.5 (D4, D26, D43, D228).
"""

from __future__ import annotations

import numpy as np

from vocabulary.records import POSITION, Instruction
from vocabulary.piecewise import fit_pieces
from vocabulary.spec import VocabularySpec
from vocabulary.words import SPEED, Words
from labeller.steps import step_words

def read_speed(time: np.ndarray, speed: np.ndarray, spec: VocabularySpec, words: Words) -> list[Instruction]:
    """One approach's speed words (module docstring), rows from 0, to its end: the speed of the straight pieces fitted
    to ``speed`` against ``time``, read step by step (`labeller.steps`)."""
    fitted = np.empty(len(speed), dtype=np.float64)
    for piece in fit_pieces(time, speed, spec.speed_fit_tolerance_mps):
        fitted[piece.start: piece.stop] = piece.slope * time[piece.start: piece.stop] + piece.intercept
    instructions: list[Instruction] = []
    for row, index, value in step_words(fitted, SPEED, words, "speed target out of range"):
        kind = "initial" if row == 0 else POSITION if index == instructions[-1].value else "step"
        instructions.append(Instruction(SPEED, index, row, kind, {"target_mps": words.speed_mps(index)},
                                        measured=value))
    return instructions
