#!/usr/bin/env python
"""Publish the two-tier line's flown records to the viewer's Experiments picker.

The script is an orchestration layer: it defines no trajectory or evaluation format. A publication takes record
directories a runner already wrote and graded, and calls the comparison-CZML builder
(`apps/frontend/python/build_scenario_comparison_czml.py`) on them. A category that exists is refused, never overwritten.
Four modes:

**The executor's replay (``--executor-replay DIR --executor-campaign CAMPAIGN``).** The two-tier executor's formal
replay (`learning/run_ts.py executor_replay`, ``<spec dir>/replay-<split>/``) writes control-path prediction records, graded
by the evaluation package. They were flown by an executor spec, not predicted by a checkpoint, so
`ExecutorReplay` / `ExecutorPublicationPlan` name each airport's category from the spec (its sha, its parameters as
rows, the run = the spec directory's name), with the replay's own evaluation report (never re-run) and the CZML split
every `EXECUTOR_GROUPS_PER_CZML` flights. Its manifest has its own schema (`EXECUTOR_PUBLICATION_SCHEMA`).

**A free-generation readout's records (``--generation-records DIR --generation-campaign CAMPAIGN``).** The prior's own
sentences, flown again by the executor and graded (`learning/run_ts.py generation_records`, ts runner R97), of any
split — a test readout too: the Evaluate view shows the test days. `GenerationRecords` / `GenerationPublicationPlan`
publish each sentence kind (``sample_<k>``) of each airport as one category, named from the readout (the run = the
readout's name), with the runner's own evaluation report, its landed-runway report (the builder draws a pass on
another runway than the observed flight's in its own colour) and its ``records.json`` numbers as parameter rows; a
smoke run is refused. Its manifest has its own schema (`GENERATION_PUBLICATION_SCHEMA`).

**A rolled readout's records (``--rollout-records DIR --rollout-campaign CAMPAIGN``).** A position-only baseline's
(`baseline_evaluate`) or the optimizer's (`optimizer_evaluate`) records, cut by airport and graded by the evaluation
package of the day (`learning/run_ts.py rollout_records`, ts runner R98). `RolloutRecords` / `RolloutPublicationPlan`
publish each airport as one category, named from the readout (the run = the readout's name), with the runner's own
evaluation report and its ``records.json`` numbers as parameter rows. Its manifest has its own schema
(`ROLLOUT_PUBLICATION_SCHEMA`).

**A Training set's flights (``--set-records DIR --set-campaign CAMPAIGN``).** The flights a published Training set draws
in the Learning view — stage A's closed-loop sentences, B's prior sentences, C's and D's commanded aircraft — flown again
by the live executor's setup and graded (`aeroviz_backend.autopilot_segment.set_records`). `SetRecords` /
`SetPublicationPlan` publish each variant × split × airport as one category; the run is the set (its name the set's
name in the Learning view, one to one), a variant's splits one experiment id (the select days are a split the viewer
names). Its manifest has its own schema (`SET_PUBLICATION_SCHEMA`).

**Every publication states its intent.** A publication whose campaign has no entry in the tracked registry
`INTENT_REGISTRY` (``campaigns[<campaign>]``: title + intent) is BLOCKED before any work; a run's own line
(``runs[<run id>]``) is optional, and a run without one has no intent of its own (the user, 2026-11-15). The
registry's text is not stamped into the category: it is written in Chinese, and the frontend shows no Chinese (the user,
2026-11-09; viewer AV63). Categories published before carry an ``experiment.intent`` block the frontend does not read.

The one-tier checkpoint publication (predict, then publish; ``--checkpoint``, ``--reuse-prediction-dir``,
``--refresh-labels-only``) is archived with the one-tier pipeline (2026-11-06).
Its published categories stay where they are.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
_TS_DIR = REPO_ROOT / "learning" / "ts_transformer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import import_roots  # noqa: E402
import_roots.install()
from data_roots import POOLED, PUBLISHED_AIRPORTS_ROOT  # noqa: E402


#: The split prefix of a category label. The viewer's tests assert this wording (`ControlPanel.test.tsx`); it was
#: `run_naming.SPLIT_DISPLAY` until the one-tier pipeline was archived (2026-11-06).
SPLIT_DISPLAY = {
    "train": "Training split (in-sample)",
    "val": "Validation split (model selection)",
    "test": "Test split (held-out)",
    # the two-tier day split's select days: the Training sets' flights (`--set-records`)
    "select": "Select split (model choice)",
}


def category_display_label(split: str, display_name: str, *, kind: str) -> str:
    """A category's label: the split prefix, the kind and the run's name. An unknown split raises: a label without
    its prefix would read as some other split's."""
    return f"{SPLIT_DISPLAY[split]} — {kind}: {display_name}"


RAW_OUTPUT_ROOT = POOLED / "experiment_predictions"
FRONTEND_AIRPORTS_ROOT = PUBLISHED_AIRPORTS_ROOT
CZML_SCRIPT = REPO_ROOT / "apps" / "frontend" / "python" / "build_scenario_comparison_czml.py"

PUBLICATION_MANIFEST = "publication.json"
DEVELOPMENT_SPLITS = ("train", "val")

#: What each campaign asks and what each run changes — tracked source, written when a campaign
#: is designed and read (never written) here. Read at CALL time, so a test can point it elsewhere.
INTENT_REGISTRY = REPO_ROOT / "docs" / "learning" / "ts_transformer" / "experiments" / "intents.json"
INTENT_REGISTRY_SCHEMA = "ts-experiment-intents-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _safe_stem(value: str, *, limit: int = 56) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return (normalized or "experiment")[:limit]


def _path_for_manifest(path: Path) -> str:
    """A repository-relative path when possible, otherwise an absolute one.

    Tried BEFORE resolving as well as after: in a worktree, `outputs` is a
    symlink into the main tree, so resolving first turns a path that is lexically inside the
    repository into an absolute one outside it, and the manifest stops being portable.
    """
    for candidate, root in ((path, REPO_ROOT), (path.resolve(), REPO_ROOT.resolve())):
        try:
            return str(candidate.relative_to(root))
        except ValueError:
            continue
    return str(path.resolve())


class MissingIntentError(LookupError):
    """An experiment publication whose campaign or run has no entry in the intent registry."""


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_intent_campaigns(path: Path) -> dict[str, dict[str, Any]]:
    """The registry's campaigns, validated once here: ``title`` and ``intent`` required,
    ``design`` optional, ``runs`` / ``variants`` optional maps of non-empty strings (read as
    empty when absent — a record campaign that trained nothing has no runs).

    A variant key is ``<run>@<slug>`` (the variants of the archived checkpoint publication: their entries stay in the
    registry, read as before); the slug part is read case-insensitively (lower-cased here, once). Two keys that
    differ only by the slug's case are refused: they would be one variant with two intents.
    """
    document = _load_object(path)
    if document.get("schemaVersion") != INTENT_REGISTRY_SCHEMA:
        raise ValueError(
            f"{path}: schemaVersion {document.get('schemaVersion')!r} is not "
            f"{INTENT_REGISTRY_SCHEMA!r}"
        )
    campaigns = document.get("campaigns")
    if not isinstance(campaigns, dict):
        raise ValueError(f"{path}: `campaigns` must be an object")
    validated: dict[str, dict[str, Any]] = {}
    for key, entry in campaigns.items():
        where = f"{path}: campaigns[{key!r}]"
        if not isinstance(entry, dict) or not _text(entry.get("title")) or not _text(
            entry.get("intent")
        ):
            raise ValueError(f"{where} needs a non-empty `title` and `intent`")
        if "design" in entry and not _text(entry["design"]):
            raise ValueError(f"{where}.design must be a non-empty string when present")
        maps: dict[str, dict[str, str]] = {}
        for name in ("runs", "variants"):
            value = entry.get(name, {})
            if not isinstance(value, dict) or not all(
                isinstance(k, str) and _text(v) for k, v in value.items()
            ):
                raise ValueError(f"{where}.{name} must map ids to non-empty strings")
            if name == "variants":
                value = _variants_by_lowercase_slug(value, where)
            maps[name] = value
        validated[key] = {**entry, **maps}
    return validated


def _variants_by_lowercase_slug(variants: dict[str, str], where: str) -> dict[str, str]:
    """``<run>@<slug>`` keys with the slug lower-cased; a case-only collision is refused."""
    normalized: dict[str, str] = {}
    for key, text in variants.items():
        run, separator, slug = key.partition("@")
        if not separator or not run or not slug:
            raise ValueError(f"{where}.variants key {key!r} is not <run>@<variant>")
        lowered = f"{run}@{slug.lower()}"
        if lowered in normalized:
            raise ValueError(
                f"{where}.variants has two keys for {lowered!r} differing only by case"
            )
        normalized[lowered] = text
    return normalized


def require_intent(*, campaign: str) -> None:
    """Refuse a publication whose campaign has no entry in `INTENT_REGISTRY` (`MissingIntentError`). A run needs no
    line of its own (the user, 2026-11-15: a campaign's entry, the runs' empty by default)."""
    if campaign not in load_intent_campaigns(INTENT_REGISTRY):
        raise MissingIntentError(
            f"{_path_for_manifest(INTENT_REGISTRY)} has no campaigns[{campaign!r}] (title + intent)"
            " — state what the campaign asks before publishing it"
        )


def _apply_category_refresh(
    manifest_path: Path,
    category_key: str,
    label: str,
    result_source: str,
    experiment_metadata: dict[str, Any] | None,
) -> bool:
    """Patch one category's derived label/metadata in a categories.json; True if found."""
    if not manifest_path.is_file():
        return False
    document = _load_object(manifest_path)
    categories = document.get("categories")
    if not isinstance(categories, list):
        raise ValueError(f"{manifest_path} must contain a categories array")
    changed = False
    found = False
    updated_categories: list[Any] = []
    for value in categories:
        if not isinstance(value, dict) or value.get("key") != category_key:
            updated_categories.append(value)
            continue
        found = True
        updated = dict(value)
        if updated.get("label") != label:
            updated["label"] = label
            changed = True
        if updated.get("resultSource") != result_source:
            updated["resultSource"] = result_source
            changed = True
        if experiment_metadata is not None:
            if updated.get("experiment") != experiment_metadata:
                updated["experiment"] = experiment_metadata
                changed = True
        elif "experiment" in updated:
            del updated["experiment"]
            changed = True
        updated_categories.append(updated)
    if found and changed:
        document["categories"] = updated_categories
        _write_json_atomic(manifest_path, document)
    return found


def _listed_category_keys(frontend_airports_root: Path, airport: str) -> set[str]:
    manifest_path = frontend_airports_root / airport / "comparison" / "categories.json"
    if not manifest_path.is_file():
        return set()
    return {
        value.get("key")
        for value in _load_object(manifest_path).get("categories") or ()
        if isinstance(value, dict)
    }


# ── the executor's replay (two-tier stage 4) ────────────────────────────────────

#: MIRRORS of the replay runner's and the executor spec's names (`experiments.executor_replay.REPLAY_SCHEMA`,
#: `PREDICTOR`, `HORIZON`; `executor.spec.EXECUTOR_SPEC_SCHEMA`) — not imported: those modules pull in torch and
#: the executor, and this orchestrator stays importable without them. `test_the_executor_names_mirror_the_runners`
#: pins them.
EXECUTOR_REPLAY_SCHEMA = "ts-executor-replay-v10"
EXECUTOR_SPEC_SCHEMA = "ts-executor-spec-v11"
EXECUTOR_PREDICTOR = "executor"
EXECUTOR_HORIZON = "sentence"
#: The executor's own publication record (`publication.json` in its raw-output directory).
EXECUTOR_PUBLICATION_SCHEMA = "ts-executor-publication-v1"
#: A replay publishes every flight of its split, thousands per airport: its CZML is split into files of at most this
#: many flight groups (`build_scenario_comparison_czml.py --max-groups-per-czml`, AV17; transparent to the viewer).
EXECUTOR_GROUPS_PER_CZML = 500


@dataclass(frozen=True)
class ExecutorReplay:
    """A formal val (or train) replay of the two-tier executor: ``<spec dir>/replay-<split>/`` holding
    ``replay.json`` and one record directory per airport, beside the spec (``spec.json``) it flew.

    Not a checkpoint. Its records are control-path prediction records (the same contract, graded by the same
    evaluation), but what produced them is an executor spec — a sha and a table of parameters — not a `TSConfig`,
    so it is named from the spec. The run is the spec directory's
    name; the experiment id is ``executor/<run>``.
    """

    directory: Path
    spec: dict[str, Any]
    document: dict[str, Any]

    @classmethod
    def open(cls, directory: Path) -> "ExecutorReplay":
        """Refused unless the replay is of this spec and both files are the schemas this publisher knows. A relative
        ``directory`` is the repository's, kept LEXICAL (not resolved): in a worktree `outputs` is a
        symlink into the main tree, and a resolved path would leave the manifests' repository-relative spelling."""
        directory = directory if directory.is_absolute() else REPO_ROOT / directory
        spec = _load_object(directory.parent / "spec.json")
        document = _load_object(directory / "replay.json")
        if spec["schema"] != EXECUTOR_SPEC_SCHEMA:
            raise ValueError(f"{directory.parent / 'spec.json'} is a {spec['schema']} file, not {EXECUTOR_SPEC_SCHEMA}")
        if document["schema"] != EXECUTOR_REPLAY_SCHEMA:
            raise ValueError(f"{directory / 'replay.json'} is a {document['schema']} file, not {EXECUTOR_REPLAY_SCHEMA}")
        if document["executor_spec_sha256"] != spec["sha256"]:
            raise ValueError(f"{directory} replays spec {document['executor_spec_sha256'][:12]}, not the "
                             f"{spec['sha256'][:12]} beside it")
        if document["split"] not in DEVELOPMENT_SPLITS:
            raise ValueError(f"{directory} is the {document['split']!r} replay; only {DEVELOPMENT_SPLITS} are published")
        return cls(directory, spec, document)

    @property
    def run_id(self) -> str:
        return self.directory.parent.name

    @property
    def experiment_id(self) -> str:
        return f"executor/{self.run_id}"

    @property
    def split(self) -> str:
        return self.document["split"]

    @property
    def token(self) -> str:
        return self.spec["sha256"][:12]

    @property
    def airports(self) -> list[str]:
        return sorted(path.name for path in (self.directory / "records").iterdir() if path.is_dir())

    def parameter_rows(self, airport: str) -> list[dict[str, str]]:
        """The spec and the replay as the picker's named rows: the spec's sha and every parameter as written in
        ``spec.json``, then what this airport's category holds."""
        rows = [{"section": "Executor", "name": "spec", "value": self.token},
                {"section": "Executor", "name": "vocabulary spec", "value": self.document["vocabulary_spec_sha256"][:12]}]
        rows += [{"section": "Executor parameters", "name": name, "value": str(value)}
                 for name, value in self.spec["params"].items()]
        rows += [{"section": "Replay", "name": "split", "value": self.split},
                 {"section": "Replay", "name": "gate share", "value": str(self.document["gate_share"])}]
        rows += [{"section": "Replay", "name": f"flights on {group}", "value": str(count)}
                 for group, count in sorted(self.recorded(airport).items())]
        unrecorded = sum(not row["recorded"] for row in self.document["flights"] if row["airport"] == airport)
        if unrecorded:
            rows.append({"section": "Replay", "name": "flown, no record (failed in the first cycle)",
                         "value": str(unrecorded)})
        return rows

    def recorded(self, airport: str) -> Counter:
        """The airport's flights with a record — the ones its category holds — by dynamics group. A flight whose
        dynamics failed in the first cycle left no state to record (`executor_replay.fly_airport`)."""
        return Counter(row["group"] for row in self.document["flights"] if row["airport"] == airport and row["recorded"])


@dataclass(frozen=True)
class ExecutorPublicationPlan:
    """One airport's records of an executor replay, as one Experiments category."""

    replay: ExecutorReplay
    airport: str
    campaign: str
    raw_output_root: Path = RAW_OUTPUT_ROOT
    frontend_airports_root: Path = FRONTEND_AIRPORTS_ROOT

    @property
    def records_dir(self) -> Path:
        return self.replay.directory / "records" / self.airport

    @property
    def summary(self) -> Path:
        return self.records_dir / "summary.json"

    @property
    def evaluation_report(self) -> Path:
        """The replay runner's own grading of these records — read, never re-run."""
        return self.records_dir / "evaluation_report.json"

    @property
    def category(self) -> str:
        return f"experiment_executor_{_safe_stem(self.replay.run_id, limit=42).lower()}_{self.replay.token}_{self.replay.split}"

    @property
    def comparison_dir(self) -> Path:
        return self.frontend_airports_root / self.airport / "comparison" / self.category

    @property
    def output_dir(self) -> Path:
        return self.raw_output_root / "executor" / self.replay.run_id / self.airport / self.replay.split

    @property
    def publication_manifest(self) -> Path:
        return self.output_dir / PUBLICATION_MANIFEST

    @property
    def checkpoint(self) -> str:
        return _path_for_manifest(self.replay.directory.parent / "spec.json")

    @cached_property
    def display_name(self) -> str:
        flights = " + ".join(f"{count} on {group}" for group, count in sorted(self.replay.recorded(self.airport).items()))
        return (f"executor · spec {self.replay.token} · the truth sentence flown from row 0 ({flights}), "
                f"{self.replay.run_id}")

    @property
    def label(self) -> str:
        return category_display_label(self.replay.split, self.display_name, kind="Experiment")

    @property
    def experiment_metadata(self) -> dict[str, Any]:
        """The category's ``experiment`` block. Raises ``MissingIntentError``: the replay is published only with
        its campaign's question and its run's line in the registry."""
        require_intent(campaign=self.campaign)
        return {
            "id": self.replay.experiment_id,
            "group": self.campaign,
            "checkpoint": self.checkpoint,
            "label": self.display_name,
            "runName": self.replay.run_id,
            "variantLabel": None,
            "parameters": self.replay.parameter_rows(self.airport),
            "model": EXECUTOR_PREDICTOR,
            "predictionOutput": "control",
            "horizonMode": EXECUTOR_HORIZON,
            "seed": None,
        }

    def preflight_error(self) -> str | None:
        """Refuse anything but this replay's own records of this airport, graded, onto a category nobody holds."""
        if not self.summary.is_file() or not self.evaluation_report.is_file():
            return f"{self.records_dir} holds no summary.json and evaluation_report.json"
        summary = _load_object(self.summary)
        config = summary["config"]
        if (config["model"], config["horizon_mode"]) != (EXECUTOR_PREDICTOR, EXECUTOR_HORIZON):
            return f"{self.summary} is not an executor replay's summary (model {config['model']!r})"
        if summary["executor_spec_sha256"] != self.replay.spec["sha256"] or summary["split"] != self.replay.split:
            return (f"{self.summary} holds the {summary['split']!r} records of spec "
                    f"{summary['executor_spec_sha256'][:12]}, not this replay's")
        airports = {str(row["arr_airport"]).upper() for row in summary["results"]}
        if airports != {self.airport}:
            return f"{self.summary} holds flights of {sorted(airports)}, not only {self.airport}"
        recorded = sum(self.replay.recorded(self.airport).values())
        if len(summary["results"]) != recorded:
            return (f"{self.summary} holds {len(summary['results'])} records, replay.json {recorded} recorded flights "
                    f"at {self.airport}: not one replay")
        listed = _listed_category_keys(self.frontend_airports_root, self.airport)
        if self.category in listed or self.comparison_dir.exists() or self.publication_manifest.exists():
            return (f"category {self.category!r} is already published at {self.airport}; a publication is never "
                    "overwritten")
        return None

    def publish_command(self) -> list[str]:
        return [
            sys.executable, str(CZML_SCRIPT),
            "--summary", str(self.summary),
            "--output-dir", str(self.comparison_dir),
            "--airport", self.airport,
            "--category", self.category,
            "--category-label", self.label,
            "--dataset-split", self.replay.split,
            "--evaluation-report", str(self.evaluation_report),
            "--result-source", "experiment",
            "--experiment-id", self.replay.experiment_id,
            "--experiment-group", self.campaign,
            "--experiment-checkpoint", self.checkpoint,
            "--max-groups-per-czml", str(EXECUTOR_GROUPS_PER_CZML),
        ]

    def manifest(self) -> dict[str, Any]:
        report = _load_object(self.evaluation_report)
        return {
            "schemaVersion": EXECUTOR_PUBLICATION_SCHEMA,
            "updatedAtUtc": _utc_now(),
            "status": "completed",
            "experimentId": self.replay.experiment_id,
            "campaign": self.campaign,
            "runId": self.replay.run_id,
            "specSha256": self.replay.spec["sha256"],
            "spec": self.checkpoint,
            "replayDir": _path_for_manifest(self.replay.directory),
            "recordsDir": _path_for_manifest(self.records_dir),
            "airport": self.airport,
            "split": self.replay.split,
            "resultSource": "experiment",
            "category": self.category,
            "frontendDir": _path_for_manifest(self.comparison_dir),
            "groupsPerCzml": EXECUTOR_GROUPS_PER_CZML,
            "accuracy": _load_object(self.summary)["accuracy"],
            "evaluation": {key: value for key, value in report.items() if key not in {"trajectories", "reference"}},
        }


def run_executor_publication(plan: ExecutorPublicationPlan, *, dry_run: bool) -> str:
    """Intent, preflight, the comparison CZML, the category's metadata, the manifest — in that order, and nothing
    written before the first two pass."""
    context = f"{plan.replay.experiment_id} · {plan.airport} · {plan.replay.split}"
    try:
        metadata = plan.experiment_metadata
    except MissingIntentError as error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    error = plan.preflight_error()
    if error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    command = plan.publish_command()
    if dry_run:
        print(f"\n━━ {context}\n  [publish-czml] {' '.join(command)}")
        return "planned"
    print(f"\n=== [{context} · publish-czml] ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True, env=import_roots.child_env())
    if not _apply_category_refresh(plan.comparison_dir.parent / "categories.json", plan.category, plan.label,
                                   "experiment", metadata):
        raise RuntimeError(f"the CZML builder did not register {plan.category} at {plan.airport}")
    _write_json_atomic(plan.publication_manifest, plan.manifest())
    print(f"  ✓ published {context} → {plan.category}")
    return "completed"


# ── a free-generation readout's records (two-tier: the prior speaks, the executor flies) ─────────────────────

#: Why a readout left a flight out of the selection, in words (`prior.selection.SIDES` without the inside).
LEFT_OUT_REASONS = {"outside_fault": "a faulty observed track", "outside_outcome": "the observed flight did not land"}


def left_out_rows(section: str, left_out: dict[str, int]) -> list[dict[str, str]]:
    """The flights a records runner left out of the selection, one row a reason (none when it left none out)."""
    return [{"section": section, "name": f"left out: {LEFT_OUT_REASONS[side]}", "value": str(count)}
            for side, count in left_out.items()]


#: MIRRORS of the records runner's names (`experiments.generation_records.RECORDS_SCHEMA`, `PREDICTOR`, `HORIZON`) —
#: not imported, as the executor's above; pinned by `test_the_generation_names_mirror_the_runner`.
GENERATION_RECORDS_SCHEMA = "ts-generation-records-v3"
GENERATION_PREDICTOR = "prior"
GENERATION_HORIZON = "sentence"
#: Its own publication record, like the executor's. v3 (2026-11-14): records v2 (`generation_records`, a v6 readout of
#: any split, the landed-runway grading inside); v1/v2 were the instruction-v3 runner's records and grading (archived).
GENERATION_PUBLICATION_SCHEMA = "ts-generation-records-publication-v3"


@dataclass(frozen=True)
class GenerationRecords:
    """A whole `learning/run_ts.py generation_records` directory: ``records.json``, ``records/sample_<k>/<ICAO>/`` (a
    free-generation readout's sentences flown again and graded, the prior's k-th sentence of each flight) and
    ``landed_runway/sample_<k>/<ICAO>/`` (the sentences that crossed another runway than the observed flight's, graded
    again there).

    Not a checkpoint: named from the readout (the run is the readout's name, e.g. ``test_free_generation``; the
    experiment id ``generation/<readout campaign>/<readout>/<kind>``), filed under a registry campaign."""

    directory: Path
    document: dict[str, Any]

    @classmethod
    def open(cls, directory: Path) -> "GenerationRecords":
        """Refused unless it is this schema, not a smoke run, and of a split the viewer names (`SPLIT_DISPLAY`). A
        relative ``directory`` is the repository's, kept lexical (`ExecutorReplay.open`)."""
        directory = directory if directory.is_absolute() else REPO_ROOT / directory
        document = _load_object(directory / "records.json")
        if document["schema"] != GENERATION_RECORDS_SCHEMA:
            raise ValueError(f"{directory / 'records.json'} is a {document['schema']} file, not {GENERATION_RECORDS_SCHEMA}")
        if document["smoke"]:
            raise ValueError(f"{directory} is a smoke run: it is not published")
        if document["readout"]["split"] not in SPLIT_DISPLAY:
            raise ValueError(f"{directory} is of the {document['readout']['split']!r} readout; the viewer names only "
                             f"{sorted(SPLIT_DISPLAY)}")
        records = cls(directory, document)
        for kind in records.kinds:     # the landed-runway reports agree with the counts, before any plan runs
            for airport in records.airports(kind):
                records.landed_runway_report(kind, airport)
        return records

    @property
    def readout(self) -> str:
        return Path(self.document["readout"]["directory"]).name

    @property
    def readout_campaign(self) -> str:
        return Path(self.document["readout"]["directory"]).parent.name

    @property
    def split(self) -> str:
        return self.document["readout"]["split"]

    @property
    def token(self) -> str:
        return self.document["executor"]["sha256"][:12]

    @property
    def producer(self) -> str:
        """The prior that said the sentences, as the repository's path (the runner writes it so)."""
        return self.document["readout"]["prior"]

    @property
    def kinds(self) -> list[str]:
        return sorted(path.name for path in (self.directory / "records").iterdir() if path.is_dir())

    def airports(self, kind: str) -> list[str]:
        return sorted(path.name for path in (self.directory / "records" / kind).iterdir() if path.is_dir())

    def block(self, kind: str, airport: str) -> dict[str, Any]:
        return self.document["readouts"][kind][airport]

    def sentences(self, kind: str, airport: str) -> list[dict[str, Any]]:
        return [row for row in self.document["sentences"]
                if f"sample_{row['sample']}" == kind and row["airport"] == airport]

    def landed_runway_report(self, kind: str, airport: str) -> Path | None:
        """The evaluation report of this kind's sentences at ``airport`` graded again on the runway they crossed, or
        None when none was: the runner writes that directory exactly when it graded one."""
        again = self.block(kind, airport)["graded_again"]["sentences"]
        report = self.directory / "landed_runway" / kind / airport / "evaluation_report.json"
        if (again > 0) != report.is_file():
            raise ValueError(f"{self.directory}: {again} {kind} sentences at {airport} graded again, but {report} "
                             f"{'is missing' if again else 'exists'}")
        return report if again else None

    def kind_label(self, kind: str) -> str:
        return f"sample {kind.removeprefix('sample_')}"

    def parameter_rows(self, kind: str, airport: str) -> list[dict[str, str]]:
        """The readout and this category's sentences as the picker's named rows — its own numbers from
        ``records.json``."""
        readout, block = self.document["readout"], self.block(kind, airport)
        again = block["graded_again"]
        rows = [{"section": "Readout", "name": "free generation", "value": f"{self.readout_campaign}/{self.readout}"},
                {"section": "Readout", "name": "prior", "value": self.producer},
                {"section": "Readout", "name": "split", "value": self.split},
                {"section": "Readout", "name": "sentences a flight", "value": str(readout["samples"])},
                {"section": "Readout", "name": "procedure masks",
                 "value": f"{readout['procedure_masks']} ({readout['procedure_rules']})"},
                {"section": "Readout", "name": "executor spec", "value": self.token},
                {"section": "Sentences", "name": "kind", "value": self.kind_label(kind)},
                {"section": "Sentences", "name": "flights (the selection's)", "value": str(block["sentences"])},
                *left_out_rows("Sentences", block["left_out"]),
                {"section": "Sentences", "name": "recorded", "value": str(block["recorded"])},
                {"section": "Sentences", "name": "pass rate on the observed runway",
                 "value": f"{block['pass_rate']:.3f}"},
                {"section": "Sentences", "name": "verdict judges", "value": self.document["verdict"]},
                {"section": "Sentences", "name": "reference", "value": self.document["reference"]}]
        rows += [{"section": "Sentences", "name": f"{name} median (m)", "value": f"{block[key]['median']:.0f}"}
                 for name, key in (("ADE", "ade_m"), ("FDE", "fde_m")) if block[key] is not None]
        rows += [{"section": "Landed runway", "name": "pass rate on the runway it landed on",
                  "value": f"{block['pass_rate_landed_runway']:.3f}"},
                 # the verdict counts are sparse (only the verdicts that occurred): no "pass" is 0 passed
                 {"section": "Landed runway", "name": "crossed another runway, graded there (passed)",
                  "value": f"{again['sentences']} ({again['verdicts'].get('pass', 0)})"},
                 {"section": "Landed runway", "name": "colour",
                  "value": "passed on another runway than the observed flight's: its own colour (see the legend)"}]
        return rows


@dataclass(frozen=True)
class GenerationPublicationPlan:
    """One kind's records of one airport of a generation-records directory, as one Experiments category."""

    records: GenerationRecords
    kind: str
    airport: str
    campaign: str
    raw_output_root: Path = RAW_OUTPUT_ROOT
    frontend_airports_root: Path = FRONTEND_AIRPORTS_ROOT

    @property
    def records_dir(self) -> Path:
        return self.records.directory / "records" / self.kind / self.airport

    @property
    def summary(self) -> Path:
        return self.records_dir / "summary.json"

    @property
    def evaluation_report(self) -> Path:
        """The runner's own grading of these records — read, never re-run."""
        return self.records_dir / "evaluation_report.json"

    @property
    def experiment_id(self) -> str:
        return f"generation/{self.records.readout_campaign}/{self.records.readout}/{self.kind}"

    @property
    def category(self) -> str:
        name = f"{self.records.readout_campaign}_{self.records.readout}"
        return f"experiment_generation_{_safe_stem(name, limit=len(name)).lower()}_{self.kind}_{self.records.split}"

    @property
    def comparison_dir(self) -> Path:
        return self.frontend_airports_root / self.airport / "comparison" / self.category

    @property
    def output_dir(self) -> Path:
        return (self.raw_output_root / "generation" / self.records.readout_campaign / self.records.readout / self.kind
                / self.airport / self.records.split)

    @property
    def publication_manifest(self) -> Path:
        return self.output_dir / PUBLICATION_MANIFEST

    @cached_property
    def display_name(self) -> str:
        block = self.records.block(self.kind, self.airport)
        return (f"{self.records.readout_campaign}/{self.records.readout} · the prior's "
                f"{self.records.kind_label(self.kind)}, executor {self.records.token} ({block['recorded']} flights, "
                f"pass {block['pass_rate']:.1%}, {block['pass_rate_landed_runway']:.1%} on the landed runway)")

    @property
    def label(self) -> str:
        return category_display_label(self.records.split, self.display_name, kind="Experiment")

    @property
    def experiment_metadata(self) -> dict[str, Any]:
        """The category's ``experiment`` block. Raises ``MissingIntentError``: published only with its campaign's
        question and the readout's line in the registry."""
        require_intent(campaign=self.campaign)
        return {
            "id": self.experiment_id,
            "group": self.campaign,
            "checkpoint": self.records.producer,
            "label": self.display_name,
            "runName": self.records.readout,
            "variantLabel": self.records.kind_label(self.kind),
            "parameters": self.records.parameter_rows(self.kind, self.airport),
            "flights": self.records.block(self.kind, self.airport)["sentences"],
            "model": GENERATION_PREDICTOR,
            "predictionOutput": "control",
            "horizonMode": GENERATION_HORIZON,
            "seed": None,
        }

    def preflight_error(self) -> str | None:
        """Refuse anything but this directory's own records of this kind and airport onto a category nobody holds."""
        if not self.summary.is_file() or not self.evaluation_report.is_file():
            return f"{self.records_dir} holds no summary.json and evaluation_report.json"
        summary = _load_object(self.summary)
        config = summary["config"]
        if (config["model"], config["horizon_mode"]) != (GENERATION_PREDICTOR, GENERATION_HORIZON):
            return f"{self.summary} is not a prior's records summary (model {config['model']!r})"
        if (summary["executor_spec_sha256"] != self.records.document["executor"]["sha256"]
                or summary["split"] != self.records.split
                or summary["free_generation"]["readout"] != self.records.document["readout"]["directory"]
                or f"sample_{summary['free_generation']['sample']}" != self.kind):
            return f"{self.summary} holds records of another readout, sample, executor or split than {self.records.directory}'s"
        airports = {str(row["arr_airport"]).upper() for row in summary["results"]}
        if airports != {self.airport}:
            return f"{self.summary} holds flights of {sorted(airports)}, not only {self.airport}"
        recorded = sum(row["recorded"] for row in self.records.sentences(self.kind, self.airport))
        if len(summary["results"]) != recorded:
            return (f"{self.summary} holds {len(summary['results'])} records, records.json {recorded} recorded "
                    f"{self.kind} sentences at {self.airport}: not one run")
        listed = _listed_category_keys(self.frontend_airports_root, self.airport)
        if self.category in listed or self.comparison_dir.exists() or self.publication_manifest.exists():
            return (f"category {self.category!r} is already published at {self.airport}; a publication is never "
                    "overwritten")
        return None

    @cached_property
    def landed_runway_report(self) -> Path | None:
        return self.records.landed_runway_report(self.kind, self.airport)

    def publish_command(self) -> list[str]:
        return [
            sys.executable, str(CZML_SCRIPT),
            "--summary", str(self.summary),
            "--output-dir", str(self.comparison_dir),
            "--airport", self.airport,
            "--category", self.category,
            "--category-label", self.label,
            "--dataset-split", self.records.split,
            "--evaluation-report", str(self.evaluation_report),
            "--result-source", "experiment",
            "--experiment-id", self.experiment_id,
            "--experiment-group", self.campaign,
            "--experiment-checkpoint", self.records.producer,
            "--max-groups-per-czml", str(EXECUTOR_GROUPS_PER_CZML),
            *(["--landed-runway-report", str(self.landed_runway_report)] if self.landed_runway_report else []),
        ]

    def manifest(self) -> dict[str, Any]:
        report = _load_object(self.evaluation_report)
        return {
            "schemaVersion": GENERATION_PUBLICATION_SCHEMA,
            "updatedAtUtc": _utc_now(),
            "status": "completed",
            "experimentId": self.experiment_id,
            "campaign": self.campaign,
            "runId": self.records.readout,
            "kind": self.kind,
            "executorSha256": self.records.document["executor"]["sha256"],
            "producer": self.records.producer,
            "recordsRun": _path_for_manifest(self.records.directory),
            "recordsDir": _path_for_manifest(self.records_dir),
            "airport": self.airport,
            "split": self.records.split,
            "resultSource": "experiment",
            "category": self.category,
            "frontendDir": _path_for_manifest(self.comparison_dir),
            "groupsPerCzml": EXECUTOR_GROUPS_PER_CZML,
            "readout": self.records.block(self.kind, self.airport),
            "landedRunwayReport": None if self.landed_runway_report is None else _path_for_manifest(self.landed_runway_report),
            "evaluation": {key: value for key, value in report.items() if key not in {"trajectories", "reference"}},
        }


def run_generation_publication(plan: GenerationPublicationPlan, *, dry_run: bool) -> str:
    """As `run_executor_publication`: intent, preflight, the comparison CZML, the category's metadata, the manifest."""
    context = f"{plan.experiment_id} · {plan.airport} · {plan.records.split}"
    try:
        metadata = plan.experiment_metadata
    except MissingIntentError as error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    error = plan.preflight_error()
    if error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    command = plan.publish_command()
    if dry_run:
        print(f"\n━━ {context}\n  [publish-czml] {' '.join(command)}")
        return "planned"
    print(f"\n=== [{context} · publish-czml] ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True, env=import_roots.child_env())
    if not _apply_category_refresh(plan.comparison_dir.parent / "categories.json", plan.category, plan.label,
                                   "experiment", metadata):
        raise RuntimeError(f"the CZML builder did not register {plan.category} at {plan.airport}")
    _write_json_atomic(plan.publication_manifest, plan.manifest())
    print(f"  ✓ published {context} → {plan.category}")
    return "completed"


# ── a rolled readout's records (a position-only baseline, or the optimizer), graded airport by airport ─────────────

#: MIRROR of the runner's schema (`experiments.rollout_records.RECORDS_SCHEMA`), pinned by
#: `test_the_rollout_names_mirror_the_runner`.
ROLLOUT_RECORDS_SCHEMA = "ts-rollout-records-v2"
#: Its own publication record.
ROLLOUT_PUBLICATION_SCHEMA = "ts-rollout-records-publication-v1"


@dataclass(frozen=True)
class RolloutRecords:
    """A whole `learning/run_ts.py rollout_records` directory: ``records.json`` and ``records/<ICAO>/`` (a rolled
    baseline's or the optimizer's records, cut by airport and graded by the evaluation package of the day it ran).
    Named from the readout it graded (the run = that readout's name, e.g. ``patchtst_rel``; the experiment id
    ``rollout/<readout campaign>/<readout>``), filed under a registry campaign."""

    directory: Path
    document: dict[str, Any]

    @classmethod
    def open(cls, directory: Path) -> "RolloutRecords":
        """Refused unless it is this schema, not a smoke run, and of a split the viewer names (`SPLIT_DISPLAY`). A
        relative ``directory`` is the repository's, kept lexical (`ExecutorReplay.open`)."""
        directory = directory if directory.is_absolute() else REPO_ROOT / directory
        document = _load_object(directory / "records.json")
        if document["schema"] != ROLLOUT_RECORDS_SCHEMA:
            raise ValueError(f"{directory / 'records.json'} is a {document['schema']} file, not {ROLLOUT_RECORDS_SCHEMA}")
        if document["smoke"]:
            raise ValueError(f"{directory} is a smoke run: it is not published")
        if document["readout"]["split"] not in SPLIT_DISPLAY:
            raise ValueError(f"{directory} is of a {document['readout']['split']!r} readout; the viewer names only "
                             f"{sorted(SPLIT_DISPLAY)}")
        return cls(directory, document)

    @property
    def readout(self) -> str:
        return Path(self.document["readout"]["directory"]).name

    @property
    def readout_campaign(self) -> str:
        return Path(self.document["readout"]["directory"]).parent.name

    @property
    def split(self) -> str:
        return self.document["readout"]["split"]

    @property
    def model(self) -> str:
        return self.document["readout"]["model"]

    @property
    def producer(self) -> str:
        """The checkpoint (a baseline) or the recipe (the optimizer), as the readout recorded it."""
        return self.document["readout"]["producer"]

    @property
    def airports(self) -> list[str]:
        return sorted(self.document["airports"])

    def block(self, airport: str) -> dict[str, Any]:
        return self.document["airports"][airport]

    def parameter_rows(self, airport: str) -> list[dict[str, str]]:
        """The readout and this airport's flights as the picker's named rows — its own numbers from ``records.json``."""
        readout, block = self.document["readout"], self.block(airport)
        rows = [{"section": "Readout", "name": "rollout", "value": f"{self.readout_campaign}/{self.readout}"},
                {"section": "Readout", "name": "model", "value": self.model},
                {"section": "Readout", "name": "checkpoint or recipe", "value": self.producer},
                {"section": "Readout", "name": "split", "value": self.split},
                {"section": "Readout", "name": "flights and starts of", "value": readout["like"]},
                {"section": "Readout", "name": "graded", "value": self.document["graded"]},
                {"section": "Flights", "name": "flights (the selection's)", "value": str(block["flights"])},
                *left_out_rows("Flights", block["left_out"]),
                {"section": "Flights", "name": "recorded", "value": str(block["recorded"])},
                {"section": "Flights", "name": "pass rate (every flight)", "value": f"{block['pass_rate']:.3f}"}]
        rows += [{"section": "Flights", "name": f"{name} median (m)", "value": f"{block[key]['median']:.0f}"}
                 for name, key in (("ADE", "ade_m"), ("FDE", "fde_m")) if block[key] is not None]
        return rows


@dataclass(frozen=True)
class RolloutPublicationPlan:
    """One airport's records of a rollout-records directory, as one Experiments category."""

    records: RolloutRecords
    airport: str
    campaign: str
    raw_output_root: Path = RAW_OUTPUT_ROOT
    frontend_airports_root: Path = FRONTEND_AIRPORTS_ROOT

    @property
    def records_dir(self) -> Path:
        return self.records.directory / "records" / self.airport

    @property
    def summary(self) -> Path:
        return self.records_dir / "summary.json"

    @property
    def evaluation_report(self) -> Path:
        """The runner's own grading of these records — read, never re-run."""
        return self.records_dir / "evaluation_report.json"

    @property
    def experiment_id(self) -> str:
        return f"rollout/{self.records.readout_campaign}/{self.records.readout}"

    @property
    def category(self) -> str:
        name = f"{self.records.readout_campaign}_{self.records.readout}"
        return f"experiment_rollout_{_safe_stem(name, limit=len(name)).lower()}_{self.records.split}"

    @property
    def comparison_dir(self) -> Path:
        return self.frontend_airports_root / self.airport / "comparison" / self.category

    @property
    def output_dir(self) -> Path:
        return (self.raw_output_root / "rollout" / self.records.readout_campaign / self.records.readout / self.airport
                / self.records.split)

    @property
    def publication_manifest(self) -> Path:
        return self.output_dir / PUBLICATION_MANIFEST

    @cached_property
    def display_name(self) -> str:
        block = self.records.block(self.airport)
        return (f"{self.records.model} · {self.records.readout_campaign}/{self.records.readout} "
                f"({block['recorded']} of {block['flights']} flights recorded, pass {block['pass_rate']:.1%})")

    @property
    def label(self) -> str:
        return category_display_label(self.records.split, self.display_name, kind="Experiment")

    @cached_property
    def summary_config(self) -> dict[str, Any]:
        return _load_object(self.summary)["config"]

    @property
    def experiment_metadata(self) -> dict[str, Any]:
        """The category's ``experiment`` block. Raises ``MissingIntentError``: published only with its campaign's
        question and the readout's line in the registry."""
        require_intent(campaign=self.campaign)
        return {
            "id": self.experiment_id,
            "group": self.campaign,
            "checkpoint": self.records.producer,
            "label": self.display_name,
            "runName": self.records.readout,
            "variantLabel": self.records.model,
            "parameters": self.records.parameter_rows(self.airport),
            "flights": self.records.block(self.airport)["flights"],
            "model": self.records.model,
            "predictionOutput": self.summary_config["prediction_output"],
            "horizonMode": self.summary_config["horizon_mode"],
            "seed": None,
        }

    def preflight_error(self) -> str | None:
        """Refuse anything but this directory's own records of this airport onto a category nobody holds."""
        if not self.summary.is_file() or not self.evaluation_report.is_file():
            return f"{self.records_dir} holds no summary.json and evaluation_report.json"
        summary = _load_object(self.summary)
        if summary["config"]["model"] != self.records.model or summary["split"] != self.records.split:
            return f"{self.summary} holds records of another model or split than {self.records.directory}'s"
        airports = {str(row["arr_airport"]).upper() for row in summary["results"]}
        if airports != {self.airport}:
            return f"{self.summary} holds flights of {sorted(airports)}, not only {self.airport}"
        if len(summary["results"]) != self.records.block(self.airport)["recorded"]:
            return (f"{self.summary} holds {len(summary['results'])} records, records.json "
                    f"{self.records.block(self.airport)['recorded']} at {self.airport}: not one run")
        listed = _listed_category_keys(self.frontend_airports_root, self.airport)
        if self.category in listed or self.comparison_dir.exists() or self.publication_manifest.exists():
            return (f"category {self.category!r} is already published at {self.airport}; a publication is never "
                    "overwritten")
        return None

    def publish_command(self) -> list[str]:
        return [
            sys.executable, str(CZML_SCRIPT),
            "--summary", str(self.summary),
            "--output-dir", str(self.comparison_dir),
            "--airport", self.airport,
            "--category", self.category,
            "--category-label", self.label,
            "--dataset-split", self.records.split,
            "--evaluation-report", str(self.evaluation_report),
            "--result-source", "experiment",
            "--experiment-id", self.experiment_id,
            "--experiment-group", self.campaign,
            "--experiment-checkpoint", self.records.producer,
            "--max-groups-per-czml", str(EXECUTOR_GROUPS_PER_CZML),
        ]

    def manifest(self) -> dict[str, Any]:
        report = _load_object(self.evaluation_report)
        return {
            "schemaVersion": ROLLOUT_PUBLICATION_SCHEMA,
            "updatedAtUtc": _utc_now(),
            "status": "completed",
            "experimentId": self.experiment_id,
            "campaign": self.campaign,
            "runId": self.records.readout,
            "model": self.records.model,
            "producer": self.records.producer,
            "recordsRun": _path_for_manifest(self.records.directory),
            "recordsDir": _path_for_manifest(self.records_dir),
            "airport": self.airport,
            "split": self.records.split,
            "resultSource": "experiment",
            "category": self.category,
            "frontendDir": _path_for_manifest(self.comparison_dir),
            "groupsPerCzml": EXECUTOR_GROUPS_PER_CZML,
            "readout": self.records.block(self.airport),
            "evaluation": {key: value for key, value in report.items() if key not in {"trajectories", "reference"}},
        }


def run_rollout_publication(plan: RolloutPublicationPlan, *, dry_run: bool) -> str:
    """As `run_executor_publication`: intent, preflight, the comparison CZML, the category's metadata, the manifest."""
    context = f"{plan.experiment_id} · {plan.airport} · {plan.records.split}"
    try:
        metadata = plan.experiment_metadata
    except MissingIntentError as error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    error = plan.preflight_error()
    if error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    command = plan.publish_command()
    if dry_run:
        print(f"\n━━ {context}\n  [publish-czml] {' '.join(command)}")
        return "planned"
    print(f"\n=== [{context} · publish-czml] ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True, env=import_roots.child_env())
    if not _apply_category_refresh(plan.comparison_dir.parent / "categories.json", plan.category, plan.label,
                                   "experiment", metadata):
        raise RuntimeError(f"the CZML builder did not register {plan.category} at {plan.airport}")
    _write_json_atomic(plan.publication_manifest, plan.manifest())
    print(f"  ✓ published {context} → {plan.category}")
    return "completed"


# ── a published Training set's flights, flown again and graded (the Learning view's sets in Evaluate) ──────────────

#: MIRROR of the runner's schema (`aeroviz_backend.autopilot_segment.set_records.RECORDS_SCHEMA`), pinned by
#: `test_the_set_names_mirror_the_runner`.
SET_RECORDS_SCHEMA = "ts-learning-set-records-v3"
#: MIRROR of the runner's `LOST_SEPARATION_FILE`, beside each category's records, pinned with the schema.
SET_LOST_SEPARATION_FILE = "lost_separation.json"
#: MIRROR of the runner's `RECORDED_LOST_SEPARATION_FILE`: beside the records of a run given ``recorded_losses``.
SET_RECORDED_LOST_SEPARATION_FILE = "recorded_lost_separation.json"
#: Its own publication record.
SET_PUBLICATION_SCHEMA = "ts-learning-set-records-publication-v1"


@dataclass(frozen=True)
class SetRecords:
    """A whole `aeroviz_backend.autopilot_segment.set_records` directory: ``records.json`` and
    ``records/<variant>/<split>/<ICAO>/`` (a published Training set's flights flown again and graded), with
    ``landed_runway/…`` where a flight was graded again on the runway it crossed. Its run is the set (the run id the
    set's id, the run's name the set's name in the Learning view), each variant × split × airport one category."""

    directory: Path
    document: dict[str, Any]

    @classmethod
    def open(cls, directory: Path) -> "SetRecords":
        """Refused unless it is this schema, not a smoke run, and every split one the viewer names (`SPLIT_DISPLAY`). A
        relative ``directory`` is the repository's, kept lexical (`ExecutorReplay.open`)."""
        directory = directory if directory.is_absolute() else REPO_ROOT / directory
        document = _load_object(directory / "records.json")
        if document["schema"] != SET_RECORDS_SCHEMA:
            raise ValueError(f"{directory / 'records.json'} is a {document['schema']} file, not {SET_RECORDS_SCHEMA}")
        if document["smoke"]:
            raise ValueError(f"{directory} is a smoke run: it is not published")
        splits = {split for airport in document["airports"].values() for variant in airport["variants"].values()
                  for split in variant["splits"]}
        if not splits <= set(SPLIT_DISPLAY):
            raise ValueError(f"{directory} holds flights of {sorted(splits - set(SPLIT_DISPLAY))}; the viewer names only "
                             f"{sorted(SPLIT_DISPLAY)}")
        return cls(directory, document)

    @property
    def set_id(self) -> str:
        return self.document["set"]["id"]

    @property
    def has_recorded_losses(self) -> bool:
        """Whether the run put each record's loss of separation on its record (``--recorded-losses``)."""
        return self.document["recorded_losses"] is not None

    @property
    def stage(self) -> str:
        return self.document["set"]["stage"]

    @property
    def airports(self) -> list[str]:
        return sorted(self.document["airports"])

    def name(self, airport: str) -> str:
        """The set's name in the airport's Training index: the run's name, one to one with the Learning view's."""
        return self.document["airports"][airport]["name"]

    def categories(self, airport: str) -> list[tuple[str, str]]:
        """Each (variant, split) of the airport's flights."""
        return [(variant, split) for variant, block in sorted(self.document["airports"][airport]["variants"].items())
                for split in sorted(block["splits"])]

    def label(self, airport: str, variant: str) -> str:
        return self.document["airports"][airport]["variants"][variant]["label"]

    def block(self, airport: str, variant: str, split: str) -> dict[str, Any]:
        return self.document["airports"][airport]["variants"][variant]["splits"][split]

    def producer(self, airport: str) -> str:
        """What flew the set's sentences: stage A's executor spec (its sentences are the labeller's), stage B's prior,
        stage C's and D's campaign — as the set's sample names it."""
        held = self.document["airports"][airport]
        if self.stage == "A":
            return held["source"]["executor"]
        return held["model"]["prior"] if self.stage == "B" else held["model"]["campaign"]

    def recorded(self, airport: str, variant: str, split: str) -> int:
        return sum(row["recorded"] for row in self.document["rows"]
                   if (row["airport"], row["variant"], row["split"]) == (airport, variant, split))

    def landed_runway_report(self, airport: str, variant: str, split: str) -> Path | None:
        """The evaluation report of these flights graded again on the runway they crossed, or None when none was: the
        runner writes that directory exactly when it graded one."""
        again = self.block(airport, variant, split)["graded_again"]["items"]
        report = self.directory / "landed_runway" / variant / split / airport / "evaluation_report.json"
        if (again > 0) != report.is_file():
            raise ValueError(f"{self.directory}: {again} {variant} {split} flights at {airport} graded again, but "
                             f"{report} {'is missing' if again else 'exists'}")
        return report if again else None

    def parameter_rows(self, airport: str, variant: str, split: str) -> list[dict[str, str]]:
        """The set and this category's flights as the picker's named rows — its own numbers from ``records.json``."""
        block, again = self.block(airport, variant, split), self.block(airport, variant, split)["graded_again"]
        rows = [{"section": "Learning set", "name": "set", "value": self.name(airport)},
                {"section": "Learning set", "name": "set id", "value": self.set_id},
                {"section": "Learning set", "name": "stage", "value": self.stage},
                {"section": "Learning set", "name": "flown by", "value": self.producer(airport)},
                {"section": "Learning set", "name": "variant", "value": self.label(airport, variant)},
                {"section": "Learning set", "name": "split", "value": split},
                {"section": "Learning set", "name": "graded", "value": self.document["graded"]},
                {"section": "Flights", "name": "flights", "value": str(block["items"])},
                {"section": "Flights", "name": "recorded", "value": str(block["recorded"])},
                {"section": "Flights", "name": "pass rate on the observed runway", "value": f"{block['pass_rate']:.3f}"},
                {"section": "Landed runway", "name": "pass rate on the runway it landed on",
                 "value": f"{block['pass_rate_landed_runway']:.3f}"},
                {"section": "Landed runway", "name": "crossed another runway, graded there (passed)",
                 "value": f"{again['items']} ({Counter(again['verdicts'])['pass']})"}]
        rows += [{"section": "Flights", "name": f"{name} median (m)", "value": f"{block[key]['median']:.0f}"}
                 for name, key in (("ADE", "ade_m"), ("FDE", "fde_m")) if block[key] is not None]
        return rows


@dataclass(frozen=True)
class SetPublicationPlan:
    """One variant × split × airport of a set-records directory, as one Experiments category."""

    records: SetRecords
    airport: str
    variant: str
    split: str
    campaign: str
    raw_output_root: Path = RAW_OUTPUT_ROOT
    frontend_airports_root: Path = FRONTEND_AIRPORTS_ROOT

    @property
    def records_dir(self) -> Path:
        return self.records.directory / "records" / self.variant / self.split / self.airport

    @property
    def summary(self) -> Path:
        return self.records_dir / "summary.json"

    @property
    def evaluation_report(self) -> Path:
        """The runner's own grading of these records — read, never re-run."""
        return self.records_dir / "evaluation_report.json"

    @property
    def experiment_id(self) -> str:
        """One id a variant: its splits' categories are one run's (the view's Dataset split switches between them)."""
        return f"learning/{self.records.set_id}/{self.variant}"

    @property
    def category(self) -> str:
        name = f"{self.records.set_id}_{self.variant}"
        return f"experiment_learning_{_safe_stem(name, limit=len(name)).lower()}_{self.split}"

    @property
    def comparison_dir(self) -> Path:
        return self.frontend_airports_root / self.airport / "comparison" / self.category

    @property
    def output_dir(self) -> Path:
        return (self.raw_output_root / "learning" / self.records.set_id / self.variant / self.airport / self.split)

    @property
    def publication_manifest(self) -> Path:
        return self.output_dir / PUBLICATION_MANIFEST

    @cached_property
    def display_name(self) -> str:
        block = self.records.block(self.airport, self.variant, self.split)
        return (f"{self.records.name(self.airport)} · {self.records.label(self.airport, self.variant)} "
                f"({block['recorded']} of {block['items']} flights recorded, pass {block['pass_rate']:.1%}, "
                f"{block['pass_rate_landed_runway']:.1%} on the landed runway)")

    @property
    def label(self) -> str:
        return category_display_label(self.split, self.display_name, kind="Experiment")

    @cached_property
    def summary_config(self) -> dict[str, Any]:
        return _load_object(self.summary)["config"]

    @property
    def experiment_metadata(self) -> dict[str, Any]:
        """The category's ``experiment`` block. Raises ``MissingIntentError``: published only with its campaign's
        question and the set's line in the registry."""
        require_intent(campaign=self.campaign)
        return {
            "id": self.experiment_id,
            "group": self.campaign,
            "checkpoint": self.records.producer(self.airport),
            "label": self.display_name,
            "runName": self.records.name(self.airport),
            "variantLabel": self.records.label(self.airport, self.variant),
            "parameters": self.records.parameter_rows(self.airport, self.variant, self.split),
            "model": self.summary_config["model"],
            "predictionOutput": self.summary_config["prediction_output"],
            "horizonMode": self.summary_config["horizon_mode"],
            "seed": None,
        }

    def preflight_error(self) -> str | None:
        """Refuse anything but this directory's own records of this variant, split and airport onto a category nobody
        holds."""
        if not self.summary.is_file() or not self.evaluation_report.is_file():
            return f"{self.records_dir} holds no summary.json and evaluation_report.json"
        summary = _load_object(self.summary)
        if (summary["config"]["model"] != self.records.document["predictor"] or summary["split"] != self.split
                or summary["learning_set"] != {"stage": self.records.stage, "set_id": self.records.set_id,
                                               "variant": self.variant}):
            return f"{self.summary} holds records of another set, variant, model or split than {self.records.directory}'s"
        airports = {str(row["arr_airport"]).upper() for row in summary["results"]}
        if airports != {self.airport}:
            return f"{self.summary} holds flights of {sorted(airports)}, not only {self.airport}"
        recorded = self.records.recorded(self.airport, self.variant, self.split)
        if len(summary["results"]) != recorded:
            return (f"{self.summary} holds {len(summary['results'])} records, records.json {recorded} recorded "
                    f"{self.variant} {self.split} flights at {self.airport}: not one run")
        listed = _listed_category_keys(self.frontend_airports_root, self.airport)
        if self.category in listed or self.comparison_dir.exists() or self.publication_manifest.exists():
            return (f"category {self.category!r} is already published at {self.airport}; a publication is never "
                    "overwritten")
        return None

    @cached_property
    def landed_runway_report(self) -> Path | None:
        return self.records.landed_runway_report(self.airport, self.variant, self.split)

    def publish_command(self) -> list[str]:
        return [
            sys.executable, str(CZML_SCRIPT),
            "--summary", str(self.summary),
            "--output-dir", str(self.comparison_dir),
            "--airport", self.airport,
            "--category", self.category,
            "--category-label", self.label,
            "--dataset-split", self.split,
            "--evaluation-report", str(self.evaluation_report),
            "--result-source", "experiment",
            "--experiment-id", self.experiment_id,
            "--experiment-group", self.campaign,
            "--experiment-checkpoint", self.records.producer(self.airport),
            "--max-groups-per-czml", str(EXECUTOR_GROUPS_PER_CZML),
            *(["--landed-runway-report", str(self.landed_runway_report)] if self.landed_runway_report else []),
            "--lost-separation", str(self.records_dir / SET_LOST_SEPARATION_FILE),
            *(["--recorded-lost-separation", str(self.records_dir / SET_RECORDED_LOST_SEPARATION_FILE)]
              if self.records.has_recorded_losses else []),
        ]

    def manifest(self) -> dict[str, Any]:
        report = _load_object(self.evaluation_report)
        return {
            "schemaVersion": SET_PUBLICATION_SCHEMA,
            "updatedAtUtc": _utc_now(),
            "status": "completed",
            "experimentId": self.experiment_id,
            "campaign": self.campaign,
            "runId": self.records.set_id,
            "setName": self.records.name(self.airport),
            "stage": self.records.stage,
            "variant": self.variant,
            "producer": self.records.producer(self.airport),
            "recordsRun": _path_for_manifest(self.records.directory),
            "recordsDir": _path_for_manifest(self.records_dir),
            "landedRunwayReport": (None if self.landed_runway_report is None
                                   else _path_for_manifest(self.landed_runway_report)),
            "airport": self.airport,
            "split": self.split,
            "resultSource": "experiment",
            "category": self.category,
            "frontendDir": _path_for_manifest(self.comparison_dir),
            "groupsPerCzml": EXECUTOR_GROUPS_PER_CZML,
            "flights": self.records.block(self.airport, self.variant, self.split),
            "evaluation": {key: value for key, value in report.items() if key not in {"trajectories", "reference"}},
        }


def run_set_publication(plan: SetPublicationPlan, *, dry_run: bool) -> str:
    """As `run_executor_publication`: intent, preflight, the comparison CZML, the category's metadata, the manifest."""
    context = f"{plan.experiment_id} · {plan.airport} · {plan.split}"
    try:
        metadata = plan.experiment_metadata
    except MissingIntentError as error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    error = plan.preflight_error()
    if error:
        print(f"  ⚠ blocked {context}: {error}")
        return "blocked"
    command = plan.publish_command()
    if dry_run:
        print(f"\n━━ {context}\n  [publish-czml] {' '.join(command)}")
        return "planned"
    print(f"\n=== [{context} · publish-czml] ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True, env=import_roots.child_env())
    if not _apply_category_refresh(plan.comparison_dir.parent / "categories.json", plan.category, plan.label,
                                   "experiment", metadata):
        raise RuntimeError(f"the CZML builder did not register {plan.category} at {plan.airport}")
    _write_json_atomic(plan.publication_manifest, plan.manifest())
    print(f"  ✓ published {context} → {plan.category}")
    return "completed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--output-root", type=Path, default=RAW_OUTPUT_ROOT)
    parser.add_argument("--frontend-airports-root", type=Path, default=FRONTEND_AIRPORTS_ROOT)
    parser.add_argument("--airport", action="append", default=None, help="publish these airports only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--executor-replay",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "publish an executor replay: DIR is `<executor spec dir>/replay-<split>` (`learning/run_ts.py executor_replay "
            "--out`), one Experiments category per airport of its records, under --executor-campaign's registry "
            "entry; its own grading is published, never re-run"
        ),
    )
    parser.add_argument(
        "--executor-campaign",
        default=None,
        metavar="CAMPAIGN",
        help="the intent registry's campaign an --executor-replay is filed under (its run: the spec directory's name)",
    )
    parser.add_argument(
        "--generation-records",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "publish a free-generation readout's records: DIR is a `learning/run_ts.py generation_records --out` "
            "directory, one Experiments category per sentence kind (sample_<k>) and airport, "
            "under --generation-campaign's registry entry (its run: the readout's name); its own grading is "
            "published, never re-run"
        ),
    )
    parser.add_argument(
        "--generation-campaign",
        default=None,
        metavar="CAMPAIGN",
        help="the intent registry's campaign --generation-records are filed under",
    )
    parser.add_argument(
        "--rollout-records",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "publish a rolled readout's records graded airport by airport: DIR is a `learning/run_ts.py "
            "rollout_records --out` directory (a position-only baseline's or the optimizer's), one Experiments "
            "category per airport, under --rollout-campaign's registry entry (its run: the readout's name)"
        ),
    )
    parser.add_argument(
        "--rollout-campaign",
        default=None,
        metavar="CAMPAIGN",
        help="the intent registry's campaign --rollout-records are filed under",
    )
    parser.add_argument(
        "--set-records",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "publish a Training set's flights flown again and graded: DIR is an `aeroviz_backend.autopilot_segment."
            "set_records --out` directory, one Experiments category per variant, split and airport, under "
            "--set-campaign's registry entry (its run: the set's id; its name: the set's name in the Learning view)"
        ),
    )
    parser.add_argument(
        "--set-campaign",
        default=None,
        metavar="CAMPAIGN",
        help="the intent registry's campaign --set-records are filed under",
    )
    parser.add_argument(
        "--kind",
        action="append",
        default=None,
        help="with --generation-records: the sentence kinds to publish (sample_<k>; default every one)",
    )
    args = parser.parse_args(argv)

    if args.executor_replay is None and args.executor_campaign:
        parser.error("--executor-campaign files an --executor-replay; give one")
    if args.generation_records is None and (args.generation_campaign or args.kind):
        parser.error("--generation-campaign and --kind belong to --generation-records; give one")
    if args.rollout_records is None and args.rollout_campaign:
        parser.error("--rollout-campaign files --rollout-records; give one")
    if args.set_records is None and args.set_campaign:
        parser.error("--set-campaign files --set-records; give one")
    modes = [flag for flag, value in (("--executor-replay", args.executor_replay),
                                      ("--generation-records", args.generation_records),
                                      ("--rollout-records", args.rollout_records),
                                      ("--set-records", args.set_records)) if value is not None]
    if not modes:
        parser.error("give --executor-replay, --generation-records, --rollout-records or --set-records (the one-tier "
                     "checkpoint publication is archived, not in this repository)")
    if len(modes) > 1:
        parser.error(f"{' and '.join(modes)} are publications of their own: run them apart")

    if args.set_records is not None:
        if not args.set_campaign:
            parser.error("--set-records needs --set-campaign: the registry entry its categories are filed under")
        try:
            sets = SetRecords.open(args.set_records)
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"--set-records {args.set_records}: {error}")
        airports = sets.airports
        if args.airport:
            requested = {value.strip().upper() for value in args.airport}
            unknown = requested - set(airports)
            if unknown:
                parser.error(f"--set-records {sets.directory} holds no records of {sorted(unknown)}")
            airports = [airport for airport in airports if airport in requested]
        counts: dict[str, int] = {}
        for airport in airports:       # the roots LEXICAL, as the executor mode's
            for variant, split in sets.categories(airport):
                plan = SetPublicationPlan(sets, airport, variant, split, args.set_campaign,
                                          raw_output_root=args.output_root.absolute(),
                                          frontend_airports_root=args.frontend_airports_root.absolute())
                status = run_set_publication(plan, dry_run=args.dry_run)
                counts[status] = counts.get(status, 0) + 1
        print(f"\n✓ set publication finished: {counts}")
        return 1 if counts.get("blocked", 0) else 0

    if args.rollout_records is not None:
        if not args.rollout_campaign:
            parser.error("--rollout-records needs --rollout-campaign: the registry entry its categories are filed under")
        try:
            records = RolloutRecords.open(args.rollout_records)
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"--rollout-records {args.rollout_records}: {error}")
        airports = records.airports
        if args.airport:
            requested = {value.strip().upper() for value in args.airport}
            unknown = requested - set(airports)
            if unknown:
                parser.error(f"--rollout-records {records.directory} holds no records of {sorted(unknown)}")
            airports = [airport for airport in airports if airport in requested]
        counts: dict[str, int] = {}
        for airport in airports:       # the roots LEXICAL, as the executor mode's
            plan = RolloutPublicationPlan(records, airport, args.rollout_campaign,
                                          raw_output_root=args.output_root.absolute(),
                                          frontend_airports_root=args.frontend_airports_root.absolute())
            status = run_rollout_publication(plan, dry_run=args.dry_run)
            counts[status] = counts.get(status, 0) + 1
        print(f"\n✓ rollout publication finished: {counts}")
        return 1 if counts.get("blocked", 0) else 0

    if args.generation_records is not None:
        if not args.generation_campaign:
            parser.error("--generation-records needs --generation-campaign: the registry entry its categories are "
                         "filed under")
        try:
            records = GenerationRecords.open(args.generation_records)
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"--generation-records {args.generation_records}: {error}")
        kinds = records.kinds
        if args.kind:
            unknown = set(args.kind) - set(kinds)
            if unknown:
                parser.error(f"--generation-records {records.directory} holds no {sorted(unknown)} (it holds {kinds})")
            kinds = [kind for kind in kinds if kind in args.kind]
        requested = {value.strip().upper() for value in args.airport} if args.airport else None
        plans = []
        for kind in kinds:           # every plan checked before any is published
            airports = records.airports(kind)
            if requested is not None:
                unknown = requested - set(airports)
                if unknown:
                    parser.error(f"--generation-records {records.directory} holds no {kind} records of {sorted(unknown)}")
                airports = [airport for airport in airports if airport in requested]
            # the roots LEXICAL, as the executor mode's
            plans += [GenerationPublicationPlan(records, kind, airport, args.generation_campaign,
                                                raw_output_root=args.output_root.absolute(),
                                                frontend_airports_root=args.frontend_airports_root.absolute())
                      for airport in airports]
        counts = {}
        for plan in plans:
            status = run_generation_publication(plan, dry_run=args.dry_run)
            counts[status] = counts.get(status, 0) + 1
        print(f"\n✓ generation publication finished: {counts}")
        return 1 if counts.get("blocked", 0) else 0

    # the executor mode: --executor-replay is given
    if not args.executor_campaign:
        parser.error("--executor-replay needs --executor-campaign: the registry entry its categories are filed under")
    try:
        replay = ExecutorReplay.open(args.executor_replay)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"--executor-replay {args.executor_replay}: {error}")
    airports = replay.airports
    if args.airport:
        requested = {value.strip().upper() for value in args.airport}
        unknown = requested - set(airports)
        if unknown:
            parser.error(f"--executor-replay {replay.directory} holds no records of {sorted(unknown)}")
        airports = [airport for airport in airports if airport in requested]
    counts: dict[str, int] = {}
    for airport in airports:
        # the roots LEXICAL (absolute, not resolved), so the manifest's paths stay repository-relative from a
        # worktree whose data trees are symlinks into the main checkout (`ExecutorReplay.open`)
        plan = ExecutorPublicationPlan(
            replay, airport, args.executor_campaign,
            raw_output_root=args.output_root.absolute(),
            frontend_airports_root=args.frontend_airports_root.absolute(),
        )
        status = run_executor_publication(plan, dry_run=args.dry_run)
        counts[status] = counts.get(status, 0) + 1
    print(f"\n✓ executor publication finished: {counts}")
    return 1 if counts.get("blocked", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
