"""The labeller: a flight's signals → its instruction sequence (its sentence), and the artefact of labelled sentences.

- ``signals``      one flight's per-step signals in the airport frame, built from the data plane (`signals_from_series`)
- ``read``         the entry point (`read_flight`); ``lateral`` / ``vertical`` / ``speed`` / ``go_around`` the reading of
  each primitive (column)
- ``measure``      the vocabulary spec measured on train
- ``artefact``     the instruction artefact on disk (signals, candidates, sentences, closed-loop sentences)
- ``conformance``  the labeller's check by what it labels; ``readout``, ``faults``, ``figures``, ``training_files``
- ``airport``      the airport geometry built from the harvest's runways and the CIFP; ``procedure`` the procedure finals
  from the CIFP and their documents' digests
- ``flights``      a labelled flight's inputs for the executor, rebuilt from the data plane and checked row for row
- ``closed_loop``  the labeller's closed-loop reading: the open-loop words flown by the executor, with corrections

Moved from `ts_transformer/instructions/`, `ts_transformer/prior/procedure.py` and `ts_transformer/autopilot/
{flights,closed_loop}.py` (architecture step 2, 2026-11-11). What a word means, the words and their grammar are the
shared environment's (`simulation/vocabulary/`). Design: vocabulary.md §3, §4, §6.
"""
