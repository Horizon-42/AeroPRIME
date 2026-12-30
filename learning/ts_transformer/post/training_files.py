"""The files of the frontend's Training view of the post-training with one commanded aircraft (stage C): the index of an
airport's traffic window sets and a set's sample, which the export (`campaign/window_training_export.py`, run by
`experiments/campaign_training_export.py`) writes and the backend's live executor (`apps/aeroviz_backend/autopilot_segment/`)
and the frontend read.

Not a runner, and torch-free: its reader and writer (`FILES`) raise `ValueError` (a set that is not listed:
`labeller.training_files.NotListed`, one of them), never `SystemExit` — a server thread would let that escape its
handler and drop the request unanswered.

**Beside the other sets.** A window set is ``<airport>/training/<set-id>/sample.json`` (`SAMPLE_SCHEMA`), listed in
``<airport>/training/index_post_v5.json`` (`INDEX_FILE`, `INDEX_SCHEMA`) — an index of its own beside stage A's and
stage B's, which this code never reads or writes. Read and written by the one definition of the three stages
(`labeller.training_files.TrainingFiles`): this module holds only stage C's constants (`FILES`).

**One window format for stages C and D.** A window holds a list of commanded aircraft — stage C's one, stage D's several
— and the index format is one for both stages: the stage is the index FILE's (stage C's ``index_post_v5.json``, `FILES`;
stage D's ``index_multi_v3.json``, `MULTI_FILES`).

Design: post_training.md §8 (D176); frontend.md §5, §7 (D135, D156, D238); prior.md (D127); outline.md §6.
"""

from __future__ import annotations

from labeller.training_files import TrainingFiles

#: MIRROR of the frontend's reader of the window sets; the reader refuses anything else by name, so these move together.
#: A name changes with its file's shape, on both sides, in the same change (sample v9, 2026-11-14: no procedure block —
#: the procedure is the airport's file of every set, `campaign.training_procedure`; the readers still read a sample v8
#: set and leave its block unread, the user's choice). Index v5 / sample v9 hold windows of
#: recorded traffic: the commanded flight's observed track, its open-loop and closed-loop instruction sequences, and the
#: other aircraft on their records. A window's commanded aircraft are a list (stage C writes one), each with its join
#: offset, its move, its first predicted step and, for each round of a post-training campaign, the instruction sequence
#: its model drew, flown (`experiments.training_export.flown_sentence`, with the envelopes of its words), its reward and
#: the row from which it is silent. The flown track is written unrounded: the live executor's answer is checked against
#: it within the executor's bound. Each round's losses of separation are the window's, each with its two aircraft, the
#: ones responsible for it and whether it costs W. The vocabulary block holds ``angleLeadS`` and ``speedLeadS``; a tube
#: and a speed span hold their ``firstRow``. A crossing holds its ``evaluation`` (the evaluation's verdict on an
#: approach crossing, `judge.landing_verdict`; outcomes ``landed`` / ``landing_failed``) beside its ``decision`` (the
#: decision-altitude check, a record). Each round's instruction sequence holds its ``wordProbability``, a field only the
#: view draws: absent in a set exported before it, it reads as "not recorded". A set's cohort is ``drawn`` or ``listed``
#: (a window list's path, sha256, sentence and count); a ``listed`` cohort names the ``seed`` of the numbers its windows
#: flew with and the airport's listed windows not found among the campaign's select windows (``notFound``). A listed
#: window is found by its identity, not by its place in a selection.
INDEX_SCHEMA = "aeroviz-training-window-index-v5"
INDEX_FILE = "index_post_v5.json"
SAMPLE_SCHEMA = "aeroviz-training-window-sample-v9"
#: The sets written before the procedure file, still read (the user, 2026-11-14): v8 differs only in holding a
#: procedure block, which no reader reads.
EARLIER_SAMPLE_SCHEMAS = ("aeroviz-training-window-sample-v8",)
SAMPLE_FILE = "sample.json"
SET_KIND = "training-windows"

#: Stage D's index: the same format as stage C's, the stage the file's.
MULTI_INDEX_FILE = "index_multi_v3.json"

#: Stage C's Training files.
FILES = TrainingFiles(index_schema=INDEX_SCHEMA, index_file=INDEX_FILE, sample_schema=SAMPLE_SCHEMA, set_kind=SET_KIND,
                      earlier_sample_schemas=EARLIER_SAMPLE_SCHEMAS)
#: Stage D's Training files: stage C's format under stage D's index.
MULTI_FILES = TrainingFiles(index_schema=INDEX_SCHEMA, index_file=MULTI_INDEX_FILE, sample_schema=SAMPLE_SCHEMA,
                            set_kind=SET_KIND, earlier_sample_schemas=EARLIER_SAMPLE_SCHEMAS)
