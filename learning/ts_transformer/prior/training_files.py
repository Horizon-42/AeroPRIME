"""The files of the frontend's Training view of the pre-training (stage B): the index of an airport's prior sets and a
set's sample, which the export (`experiments/prior_training_export.py`) writes and the backend's live executor
(`apps/aeroviz_backend/autopilot_segment/`) and the frontend read.

Not a runner, and torch-free: its reader and writer (`FILES`) raise `ValueError` (a set that is not listed:
`labeller.training_files.NotListed`, one of them), never `SystemExit` — a server thread would let that escape its
handler and drop the request unanswered.

**Beside the other sets.** A prior set is ``<airport>/training/<set-id>/sample.json`` (`SAMPLE_SCHEMA`), listed in
``<airport>/training/index_prior_v3.json`` (`INDEX_FILE`, `INDEX_SCHEMA`) — an index of its own beside stage A's and
the older ones, which this code never reads or writes. Read and written by the one definition of the three stages
(`labeller.training_files.TrainingFiles`): this module holds only stage B's constants (`FILES`).

Design: prior.md §12 (D127); frontend.md (D109, D135, D136, D238); outline.md §6.
"""

from __future__ import annotations

from labeller.training_files import TrainingFiles

#: MIRROR of the frontend's reader of the prior's sets; the reader refuses anything else by name, so these move
#: together. A name changes with its file's shape, on both sides, in the same change (sample v7, 2026-11-14: no procedure
#: block — the procedure is the airport's file of every set, `campaign.training_procedure`; the readers still read a
#: sample v6 set and leave its block unread, the user's choice). Index v3 / sample v7 hold the
#: flights of one free-generation readout: the observed track, the open-loop instruction sequence, the closed-loop
#: (labelled) instruction sequence at the prior's Δ and the instruction sequences the prior drew, flown again, with the
#: words the procedure masks blocked. A set's source names the claim of the val read it was exported under
#: (``validationClaim``: null for every set but the base model's one validation readout, whose flights are of val); the
#: readers give val to that set alone. Each prior instruction sequence's block is stage A's
#: (`experiments.training_export.flown_sentence`), with the envelopes of its words, and its flown track is written
#: unrounded (the live segment is checked against it within the executor's bound). The vocabulary block holds
#: ``angleLeadS`` and ``speedLeadS``; a tube and a speed span hold their ``firstRow``. A crossing holds its
#: ``evaluation`` (the evaluation's verdict on an approach crossing, `judge.landing_verdict`; outcomes ``landed`` /
#: ``landing_failed``) beside its ``decision`` (the decision-altitude check, a record). Each prior instruction sequence
#: holds its ``wordProbability``, a field only the view draws: absent in a set exported before it, it reads as "not
#: recorded". A set written before its source stopped naming a speed readout keeps an unread ``speed``.
INDEX_SCHEMA = "aeroviz-training-prior-index-v3"
INDEX_FILE = "index_prior_v3.json"
SAMPLE_SCHEMA = "aeroviz-training-prior-sample-v7"
#: The sets written before the procedure file, still read (the user, 2026-11-14): v6 differs only in holding a
#: procedure block, which no reader reads.
EARLIER_SAMPLE_SCHEMAS = ("aeroviz-training-prior-sample-v6",)
SAMPLE_FILE = "sample.json"
SET_KIND = "prior-free-generation"
#: The reader of the val days whose claim a set's ``validationClaim`` names (`checkpoint.claim_validation_read`): the
#: base's one validation free generation. The export writes it, the backend's live service checks it; the frontend's
#: `TRAINING_PRIOR_CLAIM_READER` is its MIRROR.
CLAIM_READER = "prior_free_generation"

#: Stage B's Training files.
FILES = TrainingFiles(index_schema=INDEX_SCHEMA, index_file=INDEX_FILE, sample_schema=SAMPLE_SCHEMA, set_kind=SET_KIND,
                      earlier_sample_schemas=EARLIER_SAMPLE_SCHEMAS)
