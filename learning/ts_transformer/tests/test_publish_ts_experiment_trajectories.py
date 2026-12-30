import json
from pathlib import Path

import pytest

import publish_ts_experiment_trajectories as publisher


#: The live trees, resolved at import (before any test patches the module): in a worktree they are
#: symlinks into the main tree's data, so a "local" write there is a live one.
_LIVE_TREES = tuple(
    path.resolve() for path in (publisher.FRONTEND_AIRPORTS_ROOT, publisher.REPO_ROOT / "outputs")
)


def _refuse_live(path: Path) -> None:
    resolved = Path(path).resolve()
    if any(resolved.is_relative_to(tree) for tree in _LIVE_TREES):
        raise AssertionError(f"a test tried to write the live tree: {resolved}")


def _write_json(path: Path, value: object) -> None:
    _refuse_live(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


_INTENTS = {
    "schemaVersion": publisher.INTENT_REGISTRY_SCHEMA,
    "campaigns": {
        "campaign": {
            "title": "Test campaign",
            "intent": "What the test campaign asks.",
            "runs": {"stage_run_seed1337": "What the test run changes."},
        },
    },
}


#: The tracked registry, read at import: the autouse fixture below points `publisher.INTENT_REGISTRY` at a test copy.
TRACKED_INTENT_REGISTRY = publisher.INTENT_REGISTRY


@pytest.fixture(autouse=True)
def intent_registry(tmp_path, monkeypatch) -> Path:
    """Every experiment publication needs a registered intent; a test edits this copy."""
    path = tmp_path / "intents.json"
    _write_json(path, _INTENTS)
    monkeypatch.setattr(publisher, "INTENT_REGISTRY", path)
    return path


@pytest.fixture(autouse=True)
def live_trees_out_of_reach(tmp_path, monkeypatch) -> None:
    """No test writes the live trees. `main()` reads its default roots from these globals at call time, so they
    point into tmp; and every JSON the publisher writes (manifests, category patches) and every one a test writes
    (`_write_json`) is refused inside the live trees."""
    monkeypatch.setattr(publisher, "RAW_OUTPUT_ROOT", tmp_path / "default-roots" / "published")
    monkeypatch.setattr(publisher, "FRONTEND_AIRPORTS_ROOT", tmp_path / "default-roots" / "frontend")
    write = publisher._write_json_atomic

    def guarded(path: Path, value: dict) -> None:
        _refuse_live(path)
        write(path, value)

    monkeypatch.setattr(publisher, "_write_json_atomic", guarded)


# ── intent + structured parameters: what the Experiments picker shows ─────────────────────


def test_a_variant_key_is_read_by_its_lower_cased_slug_and_a_case_collision_is_refused(tmp_path):
    """The registry names protocols as the plan does (``@lockstep-A``) while the category
    variant slug is lower-cased into the key: the lookup meets in the middle, once, at the
    registry read (the first manoeuvre lockstep was published without its variant intent
    because of this, 2026-09-18)."""
    path = tmp_path / "intents.json"
    campaign = {"title": "t", "intent": "x", "variants": {"run@lockstep-A": "protocol A"}}
    _write_json(path, {"schemaVersion": publisher.INTENT_REGISTRY_SCHEMA, "campaigns": {"c": campaign}})
    assert publisher.load_intent_campaigns(path)["c"]["variants"] == {"run@lockstep-a": "protocol A"}
    campaign["variants"]["run@lockstep-a"] = "the same variant, twice"
    _write_json(path, {"schemaVersion": publisher.INTENT_REGISTRY_SCHEMA, "campaigns": {"c": campaign}})
    with pytest.raises(ValueError, match="differing only by case"):
        publisher.load_intent_campaigns(path)
    campaign["variants"] = {"no-at-sign": "x"}
    _write_json(path, {"schemaVersion": publisher.INTENT_REGISTRY_SCHEMA, "campaigns": {"c": campaign}})
    with pytest.raises(ValueError, match="not <run>@<variant>"):
        publisher.load_intent_campaigns(path)


@pytest.mark.parametrize("entry, message", [
    ({"title": "", "intent": "x"}, "non-empty `title` and `intent`"),
    ({"title": "t"}, "non-empty `title` and `intent`"),
    ({"title": "t", "intent": "x", "runs": {"r": ""}}, "runs must map"),
    ({"title": "t", "intent": "x", "variants": ["r@v"]}, "variants must map"),
    ({"title": "t", "intent": "x", "design": ""}, "design must be"),
])
def test_the_registry_refuses_a_malformed_entry(tmp_path, entry, message):
    path = tmp_path / "bad.json"
    _write_json(path, {"schemaVersion": publisher.INTENT_REGISTRY_SCHEMA,
                       "campaigns": {"c": entry}})
    with pytest.raises(ValueError, match=message):
        publisher.load_intent_campaigns(path)


def test_the_repository_intent_registry_is_well_formed():
    """The tracked registry itself: a malformed entry would block every publication."""
    campaigns = publisher.load_intent_campaigns(TRACKED_INTENT_REGISTRY)
    assert TRACKED_INTENT_REGISTRY.is_relative_to(publisher.REPO_ROOT / "docs")
    assert campaigns


# ── the executor's replay ───────────────────────────────────────────────────────

_EXECUTOR_SHA = "a" * 64


def _executor_replay(tmp_path: Path, intent_registry: Path, *, recorded: tuple[bool, ...] = (True, True, False)) -> Path:
    """A replay directory beside its spec, as `executor_replay` writes them: KXXX's records hold the recorded
    flights; the registry gains the campaign it is published under."""
    spec_dir = tmp_path / "outputs" / "executor" / "v2_test"
    _write_json(spec_dir / "spec.json", {
        "schema": publisher.EXECUTOR_SPEC_SCHEMA, "sha256": _EXECUTOR_SHA,
        "params": {"cycle_s": 1.0, "bank_rate_deg_s": 8.0},
        "vocabulary_spec_sha256": "b" * 64, "source": {},
    })
    groups = ("own dynamics", "stand-in dynamics", "stand-in dynamics")
    replay = spec_dir / "replay-val"
    _write_json(replay / "replay.json", {
        "schema": publisher.EXECUTOR_REPLAY_SCHEMA, "executor_spec_sha256": _EXECUTOR_SHA, "split": "val",
        "vocabulary_spec_sha256": "b" * 64, "gate_share": 0.95,
        "flights": [{"airport": "KXXX", "group": group, "recorded": flag} for group, flag in zip(groups, recorded)],
    })
    records = replay / "records" / "KXXX"
    _write_json(records / "summary.json", {
        "config": {"model": "executor", "horizon_mode": "sentence", "prediction_output": "control"},
        "executor_spec_sha256": _EXECUTOR_SHA, "split": "val", "accuracy": {"ade_m": {"mean": 700.0}},
        "results": [{"arr_airport": "KXXX"}, {"arr_airport": "KXXX"}],
    })
    _write_json(records / "evaluation_report.json", {"schema_version": "v9", "trajectories": [], "passRate": 0.97})
    registry = json.loads(intent_registry.read_text())
    registry["campaigns"]["executor_campaign"] = {
        "title": "The executor", "intent": "Can the vocabulary be flown?", "runs": {"v2_test": "The spec flown over val."},
    }
    _write_json(intent_registry, registry)
    return replay


def _builder(calls: list[list[str]]):
    """The comparison builder as `run_executor_publication` runs it: it registers the category it wrote, stamping
    the experiment block from the records' own config (so `horizonMode` is the executor's)."""
    def run(command, **_kwargs):
        calls.append(command)
        value = {flag: command[command.index(flag) + 1] for flag in ("--output-dir", "--category", "--category-label",
                                                                      "--experiment-id", "--experiment-group",
                                                                      "--experiment-checkpoint")}
        out = Path(value["--output-dir"])
        _write_json(out / "comparison_index.json", {"groups": []})
        manifest = out.parent / "categories.json"
        categories = json.loads(manifest.read_text())["categories"] if manifest.exists() else []
        # the builder upserts: a category built again replaces its entry (`_upsert_category`)
        categories = [category for category in categories if category["key"] != value["--category"]]
        categories.append({"key": value["--category"], "label": value["--category-label"], "dir": out.name, "groups": 2,
                           "constrained": False, "datasetSplit": "val", "resultSource": "experiment",
                           "experiment": {"id": value["--experiment-id"], "group": value["--experiment-group"],
                                          "checkpoint": value["--experiment-checkpoint"], "model": "executor",
                                          "predictionOutput": "control", "horizonMode": "sentence", "seed": None},
                           "accuracy": {"adeM": {"mean": 700.0, "p95": 1500.0}}})
        _write_json(manifest, {"categories": categories})
    return run


def test_the_executor_names_mirror_the_runners():
    from executor.spec import EXECUTOR_SPEC_SCHEMA
    from ts_transformer.experiments.executor_replay import HORIZON, PREDICTOR, REPLAY_SCHEMA

    assert (publisher.EXECUTOR_REPLAY_SCHEMA, publisher.EXECUTOR_SPEC_SCHEMA) == (REPLAY_SCHEMA, EXECUTOR_SPEC_SCHEMA)
    assert (publisher.EXECUTOR_PREDICTOR, publisher.EXECUTOR_HORIZON) == (PREDICTOR, HORIZON)


def test_an_executor_replay_publishes_one_experiment_category_per_airport(monkeypatch, tmp_path, intent_registry):
    replay = _executor_replay(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    frontend, published = tmp_path / "frontend", tmp_path / "published"
    code = publisher.main(["--executor-replay", str(replay), "--executor-campaign", "executor_campaign",
                           "--output-root", str(published), "--frontend-airports-root", str(frontend)])
    assert code == 0 and len(calls) == 1
    command = calls[0]
    # the replay's own grading, never a re-run evaluation; the CZML split for thousands of flights
    assert command[command.index("--evaluation-report") + 1] == str(replay / "records" / "KXXX" / "evaluation_report.json")
    assert command[command.index("--max-groups-per-czml") + 1] == str(publisher.EXECUTOR_GROUPS_PER_CZML)
    (category,) = json.loads((frontend / "KXXX" / "comparison" / "categories.json").read_text())["categories"]
    assert category["key"] == "experiment_executor_v2_test_aaaaaaaaaaaa_val"
    experiment = category["experiment"]
    assert (experiment["id"], experiment["group"], experiment["runName"]) == ("executor/v2_test", "executor_campaign", "v2_test")
    assert (experiment["model"], experiment["predictionOutput"], experiment["horizonMode"]) == ("executor", "control", "sentence")
    assert "intent" not in experiment          # the registry's text is not stamped (viewer AV63)
    rows = {(row["section"], row["name"]): row["value"] for row in experiment["parameters"]}
    assert rows[("Executor", "spec")] == "aaaaaaaaaaaa" and rows[("Executor parameters", "bank_rate_deg_s")] == "8.0"
    assert rows[("Replay", "flights on stand-in dynamics")] == "1"
    assert rows[("Replay", "flown, no record (failed in the first cycle)")] == "1"
    assert "1 on own dynamics + 1 on stand-in dynamics" in category["label"]
    manifest = json.loads((published / "executor" / "v2_test" / "KXXX" / "val" / "publication.json").read_text())
    assert manifest["schemaVersion"] == publisher.EXECUTOR_PUBLICATION_SCHEMA and manifest["specSha256"] == _EXECUTOR_SHA
    # never overwritten
    assert publisher.main(["--executor-replay", str(replay), "--executor-campaign", "executor_campaign",
                           "--output-root", str(published), "--frontend-airports-root", str(frontend)]) == 1
    assert len(calls) == 1


def test_a_run_without_a_line_of_its_own_publishes_under_its_campaigns_intent(monkeypatch, tmp_path, intent_registry):
    """The user, 2026-11-15: an intent a campaign, none a round — a registered campaign with no ``runs`` publishes."""
    replay = _executor_replay(tmp_path, intent_registry)
    registry = json.loads(intent_registry.read_text())
    del registry["campaigns"]["executor_campaign"]["runs"]
    _write_json(intent_registry, registry)
    monkeypatch.setattr(publisher.subprocess, "run", _builder([]))
    assert publisher.main(["--executor-replay", str(replay), "--executor-campaign", "executor_campaign",
                           "--output-root", str(tmp_path / "published"),
                           "--frontend-airports-root", str(tmp_path / "frontend")]) == 0


def test_an_executor_replay_without_its_intent_or_with_records_of_another_count_is_blocked(
    monkeypatch, tmp_path, intent_registry,
):
    replay = _executor_replay(tmp_path, intent_registry, recorded=(True, True, True))
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    roots = ["--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    assert publisher.main(["--executor-replay", str(replay), "--executor-campaign", "unregistered", *roots]) == 1
    # three recorded flights in replay.json, two records: not one replay
    assert publisher.main(["--executor-replay", str(replay), "--executor-campaign", "executor_campaign", *roots]) == 1
    assert calls == []


def test_the_executor_mode_needs_its_campaign_and_a_mode_is_required(tmp_path, intent_registry, capsys):
    replay = _executor_replay(tmp_path, intent_registry)
    with pytest.raises(SystemExit):
        publisher.main(["--executor-replay", str(replay)])
    assert "needs --executor-campaign" in capsys.readouterr().err
    with pytest.raises(SystemExit):   # the one-tier checkpoint publication is archived: its flags are unknown
        publisher.main(["--executor-replay", str(replay), "--executor-campaign", "executor_campaign", "--checkpoint", "x"])
    assert "unrecognized arguments: --checkpoint x" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        publisher.main(["--airport", "KXXX"])
    assert "give --executor-replay, --generation-records, --rollout-records or --set-records" in capsys.readouterr().err


# ── a free-generation readout's records ─────────────────────────────────────────

def test_the_generation_names_mirror_the_runner():
    from ts_transformer.experiments.generation_records import HORIZON, PREDICTOR, RECORDS_SCHEMA

    assert (publisher.GENERATION_RECORDS_SCHEMA, publisher.GENERATION_PREDICTOR, publisher.GENERATION_HORIZON) == (
        RECORDS_SCHEMA, PREDICTOR, HORIZON)


_READOUT = "outputs/learning/POOLED/prior/base_sets/test_free_generation"


def _generation_records(tmp_path: Path, intent_registry: Path, *, split="test", smoke=False) -> Path:
    """A `generation_records` directory as the runner writes it: KXXX's sample_0 and sample_1 records (two sentences
    each, one of sample_1's with no record; one of sample_0's graded again on the runway it crossed); the registry
    gains the campaign it is published under."""
    run = tmp_path / "outputs" / "prior" / "base_sets" / "records_test"
    sentences, readouts = [], {}
    for sample in (0, 1):
        kind = f"sample_{sample}"
        recorded = (True, sample == 0)
        again = 1 if sample == 0 else 0
        sentences += [{"sample": sample, "airport": "KXXX", "recorded": flag} for flag in recorded]
        readouts[kind] = {"KXXX": {"sentences": 2, "recorded": sum(recorded), "pass_rate": 0.5,
                                   "left_out": {"outside_fault": 1} if sample == 0 else {},
                                   "pass_rate_landed_runway": 1.0 if sample == 0 else 0.5,
                                   "graded_again": {"sentences": again, "verdicts": {"pass": again} if again else {}},
                                   "ade_m": {"median": 480.0}, "fde_m": {"median": 60.0}}}
        records = run / "records" / kind / "KXXX"
        _write_json(records / "summary.json", {
            "config": {"model": "prior", "horizon_mode": "sentence", "prediction_output": "control"},
            "executor_spec_sha256": _EXECUTOR_SHA, "split": split,
            "free_generation": {"readout": _READOUT, "sample": sample},
            "accuracy": {}, "results": [{"arr_airport": "KXXX"}] * sum(recorded)})
        _write_json(records / "evaluation_report.json", {"schema_version": "v9", "trajectories": []})
    _write_json(run / "landed_runway" / "sample_0" / "KXXX" / "evaluation_report.json",
                {"schema_version": "v9", "trajectories": []})
    _write_json(run / "records.json", {
        "schema": publisher.GENERATION_RECORDS_SCHEMA, "smoke": smoke,
        "readout": {"directory": _READOUT, "split": split, "samples": 2, "procedure_masks": "procedure-masks-v6",
                    "procedure_rules": "final", "prior": "outputs/learning/POOLED/prior/base"},
        "executor": {"directory": "outputs/learning/POOLED/executor/v31", "sha256": _EXECUTOR_SHA},
        "verdict": "the observed flight's runway", "reference": "the observed flight",
        "readouts": readouts, "sentences": sentences})
    registry = json.loads(intent_registry.read_text())
    registry["campaigns"]["generation_campaign"] = {
        "title": "The prior's own sentences", "intent": "How well do they fly on the test days?",
        "runs": {"test_free_generation": "base on test, 2 sentences a flight."}}
    _write_json(intent_registry, registry)
    return run


def test_generation_records_publish_one_category_per_kind_and_airport_of_the_test_split(
    monkeypatch, tmp_path, intent_registry,
):
    run = _generation_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    frontend, published = tmp_path / "frontend", tmp_path / "published"
    roots = ["--output-root", str(published), "--frontend-airports-root", str(frontend)]
    code = publisher.main(["--generation-records", str(run), "--generation-campaign", "generation_campaign", *roots])
    assert code == 0 and len(calls) == 2
    # the runner's own grading, never re-run; the producer the prior
    assert calls[0][calls[0].index("--evaluation-report") + 1] == str(run / "records" / "sample_0" / "KXXX" / "evaluation_report.json")
    assert calls[0][calls[0].index("--experiment-checkpoint") + 1] == "outputs/learning/POOLED/prior/base"
    assert calls[0][calls[0].index("--dataset-split") + 1] == "test"
    # the landed-runway verdicts go to the builder where the runner graded a sentence again, nowhere else
    assert calls[0][calls[0].index("--landed-runway-report") + 1] == str(
        run / "landed_runway" / "sample_0" / "KXXX" / "evaluation_report.json")
    assert "--landed-runway-report" not in calls[1]
    categories = {c["key"]: c for c in json.loads((frontend / "KXXX" / "comparison" / "categories.json").read_text())["categories"]}
    key = "experiment_generation_base_sets_test_free_generation_sample_0_test"
    assert set(categories) == {key, key.replace("sample_0", "sample_1")}
    assert categories[key]["label"].startswith(publisher.SPLIT_DISPLAY["test"])
    assert "100.0% on the landed runway" in categories[key]["label"]
    experiment = categories[key]["experiment"]
    assert (experiment["id"], experiment["runName"]) == ("generation/base_sets/test_free_generation/sample_0",
                                                         "test_free_generation")
    assert (experiment["model"], experiment["horizonMode"], experiment["variantLabel"]) == ("prior", "sentence", "sample 0")
    assert "intent" not in experiment          # the registry's text is not stamped (viewer AV63)
    rows = {(row["section"], row["name"]): row["value"] for row in experiment["parameters"]}
    assert rows[("Sentences", "pass rate on the observed runway")] == "0.500" and rows[("Sentences", "ADE median (m)")] == "480"
    assert rows[("Landed runway", "pass rate on the runway it landed on")] == "1.000"
    assert rows[("Landed runway", "crossed another runway, graded there (passed)")] == "1 (1)"
    assert rows[("Readout", "procedure masks")] == "procedure-masks-v6 (final)"
    # the selection's flights: the denominator the viewer reads, and the flights the runner left out, in words
    assert experiment["flights"] == 2 and rows[("Sentences", "flights (the selection's)")] == "2"
    assert rows[("Sentences", "left out: a faulty observed track")] == "1"
    manifest = json.loads((published / "generation" / "base_sets" / "test_free_generation" / "sample_0" / "KXXX" / "test"
                           / "publication.json").read_text())
    assert manifest["schemaVersion"] == publisher.GENERATION_PUBLICATION_SCHEMA and manifest["kind"] == "sample_0"
    # never overwritten
    assert publisher.main(["--generation-records", str(run), "--generation-campaign", "generation_campaign", *roots]) == 1
    assert len(calls) == 2


def test_generation_records_of_another_count_unregistered_smoke_or_unnamed_split_are_refused(
    monkeypatch, tmp_path, intent_registry, capsys,
):
    run = _generation_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    roots = ["--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    assert publisher.main(["--generation-records", str(run), "--generation-campaign", "unregistered", *roots]) == 1
    document = json.loads((run / "records.json").read_text())
    document["sentences"][3]["recorded"] = True          # sample_1: two recorded in records.json, one record
    _write_json(run / "records.json", document)
    assert publisher.main(["--generation-records", str(run), "--generation-campaign", "generation_campaign",
                           "--kind", "sample_1", *roots]) == 1
    assert calls == []
    for name, options, message in (("smoke", {"smoke": True}, "a smoke run"),
                                   ("dayval", {"split": "dayval"}, "the 'dayval' readout")):
        other = _generation_records(tmp_path / name, intent_registry, **options)
        with pytest.raises(SystemExit):
            publisher.main(["--generation-records", str(other), "--generation-campaign", "generation_campaign", *roots])
        assert message in capsys.readouterr().err


def test_the_generation_mode_refuses_the_other_mode_and_an_unknown_kind(tmp_path, intent_registry, capsys):
    run = _generation_records(tmp_path, intent_registry)
    base = ["--generation-records", str(run), "--generation-campaign", "generation_campaign"]
    for extra, message in ((["--executor-replay", str(run)], "are publications of their own"),
                           (["--kind", "sample_9"], "holds no ['sample_9']")):
        with pytest.raises(SystemExit):
            publisher.main([*base, *extra])
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        publisher.main(["--generation-records", str(run)])
    assert "needs --generation-campaign" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        publisher.main(["--kind", "sample_0"])
    assert "belong to --generation-records" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        publisher.main(["--executor-campaign", "executor_campaign"])
    assert "files an --executor-replay" in capsys.readouterr().err


def test_a_landed_runway_report_that_does_not_match_its_count_is_refused(tmp_path, intent_registry, capsys):
    run = _generation_records(tmp_path, intent_registry)
    base = ["--generation-records", str(run), "--generation-campaign", "generation_campaign", "--dry-run",
            "--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    report = run / "landed_runway" / "sample_0" / "KXXX" / "evaluation_report.json"
    # sentences graded again, no report
    report.rename(tmp_path / "moved.json")
    with pytest.raises(SystemExit):
        publisher.main(base)
    assert "is missing" in capsys.readouterr().err
    # a report where nothing was graded again
    (tmp_path / "moved.json").rename(report)
    _write_json(run / "landed_runway" / "sample_1" / "KXXX" / "evaluation_report.json", {"trajectories": []})
    with pytest.raises(SystemExit):
        publisher.main(base)
    assert "exists" in capsys.readouterr().err


# ── a rolled readout's records (a position-only baseline, or the optimizer) ───────────────────────────

def test_the_rollout_names_mirror_the_runner():
    from ts_transformer.experiments.rollout_records import RECORDS_SCHEMA

    assert publisher.ROLLOUT_RECORDS_SCHEMA == RECORDS_SCHEMA


def _rollout_records(tmp_path: Path, intent_registry: Path, *, split="test", smoke=False) -> Path:
    """A `rollout_records` directory as the runner writes it, of a PatchTST readout: KXXX (3 flights, 2 recorded) and
    KYYY (1 flight, 1 recorded); the registry gains the campaign it is published under."""
    run = tmp_path / "outputs" / "baselines" / "records_patchtst_rel"
    airports = {}
    for airport, flights, recorded in (("KXXX", 3, 2), ("KYYY", 1, 1)):
        airports[airport] = {"flights": flights, "recorded": recorded, "outcomes": {"landed": recorded},
                             "left_out": {"outside_outcome": 1} if airport == "KXXX" else {},
                             "verdicts": {"pass": recorded}, "pass_rate": recorded / flights,
                             "ade_m": {"median": 1200.0}, "fde_m": {"median": 90.0}}
        records = run / "records" / airport
        _write_json(records / "summary.json", {
            "config": {"model": "patchtst", "horizon_mode": "rollout", "prediction_output": "position"},
            "split": split, "accuracy": {}, "results": [{"arr_airport": airport}] * recorded})
        _write_json(records / "evaluation_report.json", {"schema_version": "v9", "trajectories": []})
    _write_json(run / "records.json", {
        "schema": publisher.ROLLOUT_RECORDS_SCHEMA, "smoke": smoke,
        "readout": {"directory": "outputs/learning/POOLED/baselines/test_20261107/patchtst_rel",
                    "schema": "ts-baseline-rollout-v2", "model": "patchtst", "split": split,
                    "producer": "outputs/learning/POOLED/baselines/patchtst_rel/checkpoint.pt",
                    "like": "outputs/learning/POOLED/baselines/test_20261107/b22_base", "flights": 4},
        "graded": "today", "airports": airports})
    registry = json.loads(intent_registry.read_text())
    registry["campaigns"]["rollout_campaign"] = {
        "title": "The baselines on the test days", "intent": "How do they fly?",
        "runs": {"patchtst_rel": "PatchTST, relative frame."}}
    _write_json(intent_registry, registry)
    return run


def test_rollout_records_publish_one_category_per_airport(monkeypatch, tmp_path, intent_registry):
    run = _rollout_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    frontend, published = tmp_path / "frontend", tmp_path / "published"
    roots = ["--output-root", str(published), "--frontend-airports-root", str(frontend)]
    assert publisher.main(["--rollout-records", str(run), "--rollout-campaign", "rollout_campaign", *roots]) == 0
    assert len(calls) == 2
    # the runner's own grading, never re-run; the producer the checkpoint; the test split
    assert calls[0][calls[0].index("--evaluation-report") + 1] == str(run / "records" / "KXXX" / "evaluation_report.json")
    assert calls[0][calls[0].index("--experiment-checkpoint") + 1] == "outputs/learning/POOLED/baselines/patchtst_rel/checkpoint.pt"
    assert calls[0][calls[0].index("--dataset-split") + 1] == "test"
    (category,) = json.loads((frontend / "KXXX" / "comparison" / "categories.json").read_text())["categories"]
    assert category["key"] == "experiment_rollout_test_20261107_patchtst_rel_test"
    assert category["label"].startswith(publisher.SPLIT_DISPLAY["test"]) and "2 of 3 flights recorded" in category["label"]
    experiment = category["experiment"]
    assert (experiment["id"], experiment["group"], experiment["runName"]) == (
        "rollout/test_20261107/patchtst_rel", "rollout_campaign", "patchtst_rel")
    # the records' own prediction output and horizon, the values the frontend lists
    assert (experiment["model"], experiment["predictionOutput"], experiment["horizonMode"]) == (
        "patchtst", "position", "rollout")
    assert "intent" not in experiment
    rows = {(row["section"], row["name"]): row["value"] for row in experiment["parameters"]}
    assert rows[("Flights", "pass rate (every flight)")] == "0.667" and rows[("Flights", "ADE median (m)")] == "1200"
    assert experiment["flights"] == 3 and rows[("Flights", "left out: the observed flight did not land")] == "1"
    manifest = json.loads((published / "rollout" / "test_20261107" / "patchtst_rel" / "KXXX" / "test"
                           / "publication.json").read_text())
    assert manifest["schemaVersion"] == publisher.ROLLOUT_PUBLICATION_SCHEMA and manifest["readout"]["recorded"] == 2
    # never overwritten
    assert publisher.main(["--rollout-records", str(run), "--rollout-campaign", "rollout_campaign", *roots]) == 1
    assert len(calls) == 2


def test_rollout_records_of_another_count_unregistered_smoke_or_unnamed_split_are_refused(
    monkeypatch, tmp_path, intent_registry, capsys,
):
    run = _rollout_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    roots = ["--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    assert publisher.main(["--rollout-records", str(run), "--rollout-campaign", "unregistered", *roots]) == 1
    document = json.loads((run / "records.json").read_text())
    document["airports"]["KYYY"]["recorded"] = 2          # two recorded in records.json, one record
    _write_json(run / "records.json", document)
    assert publisher.main(["--rollout-records", str(run), "--rollout-campaign", "rollout_campaign",
                           "--airport", "KYYY", *roots]) == 1
    assert calls == []
    with pytest.raises(SystemExit):
        publisher.main(["--rollout-records", str(run), "--rollout-campaign", "rollout_campaign", "--airport", "KZZZ"])
    assert "holds no records of ['KZZZ']" in capsys.readouterr().err
    for name, options, message in (("smoke", {"smoke": True}, "a smoke run"),
                                   ("dayval", {"split": "dayval"}, "a 'dayval' readout")):
        other = _rollout_records(tmp_path / name, intent_registry, **options)
        with pytest.raises(SystemExit):
            publisher.main(["--rollout-records", str(other), "--rollout-campaign", "rollout_campaign", *roots])
        assert message in capsys.readouterr().err
    for argv, message in ((["--rollout-records", str(run)], "needs --rollout-campaign"),
                          (["--rollout-campaign", "rollout_campaign"], "files --rollout-records"),
                          (["--rollout-records", str(run), "--rollout-campaign", "rollout_campaign",
                            "--executor-replay", str(run)], "are publications of their own")):
        with pytest.raises(SystemExit):
            publisher.main(argv)
        assert message in capsys.readouterr().err


# ── a Training set's flights, flown again and graded ────────────────────────────────────────────────────────────

def test_the_set_names_mirror_the_runner():
    from aeroviz_backend.autopilot_segment.set_records import RECORDS_SCHEMA

    from aeroviz_backend.autopilot_segment.set_records import LOST_SEPARATION_FILE, RECORDED_LOST_SEPARATION_FILE

    assert publisher.SET_RECORDS_SCHEMA == RECORDS_SCHEMA
    assert publisher.SET_LOST_SEPARATION_FILE == LOST_SEPARATION_FILE
    assert publisher.SET_RECORDED_LOST_SEPARATION_FILE == RECORDED_LOST_SEPARATION_FILE


def test_the_recorded_losses_schema_mirrors_the_picker():
    from aeroviz_backend.autopilot_segment.set_records import RECORDED_LOSSES_SCHEMA
    from ts_transformer.experiments.qualitative_cases import RECORDED_LOSSES_SCHEMA as PICKER

    assert RECORDED_LOSSES_SCHEMA == PICKER


_SET = "windows_d306_r1_20261114"


def _set_records(tmp_path: Path, intent_registry: Path, *, smoke=False, split="select", recorded_losses=None) -> Path:
    """A `set_records` directory of a stage D set at KXXX: variant ``round_1_real`` (3 flights, 2 recorded, one graded
    again on the runway it crossed) and ``round_start_real`` (1 flight); the registry gains the campaign."""
    run = tmp_path / "outputs" / "learning_sets" / _SET
    variants, rows = {}, []
    for variant, items, recorded, again in (("round_1_real", 3, 2, 1), ("round_start_real", 1, 1, 0)):
        variants[variant] = {"label": variant.replace("_", " "), "splits": {split: {
            "items": items, "recorded": recorded, "pass_rate": 0.5, "pass_rate_landed_runway": 0.75,
            "graded_again": {"items": again, "verdicts": {"pass": again} if again else {}},
            "ade_m": {"median": 900.0}, "fde_m": {"median": 40.0}}}}
        rows += [{"airport": "KXXX", "variant": variant, "split": split, "recorded": k < recorded} for k in range(items)]
        records = run / "records" / variant / split / "KXXX"
        _write_json(records / "summary.json", {
            "config": {"model": "campaign-d", "horizon_mode": "sentence", "prediction_output": "control"},
            "split": split, "learning_set": {"stage": "D", "set_id": _SET, "variant": variant},
            "accuracy": {}, "results": [{"arr_airport": "KXXX"}] * recorded})
        _write_json(records / "evaluation_report.json", {"schema_version": "v9", "trajectories": []})
        _write_json(records / publisher.SET_LOST_SEPARATION_FILE, {})
        if again:
            _write_json(run / "landed_runway" / variant / split / "KXXX" / "evaluation_report.json",
                        {"schema_version": "v9", "trajectories": []})
    _write_json(run / "records.json", {
        "schema": publisher.SET_RECORDS_SCHEMA, "smoke": smoke, "set": {"stage": "D", "id": _SET},
        "recorded_losses": recorded_losses, "predictor": "campaign-d", "graded": "without wind",
        "airports": {"KXXX": {"name": "Current campaign, round 1", "source": {"executor": "executor/v31"},
                              "model": {"campaign": "multi/multi_d306"}, "variants": variants}},
        "rows": rows})
    registry = json.loads(intent_registry.read_text())
    registry["campaigns"]["set_campaign"] = {"title": "The Learning sets", "intent": "Their tracks in Evaluate.",
                                             "runs": {_SET: "Stage D, round 1."}}
    _write_json(intent_registry, registry)
    return run


def test_set_records_publish_one_category_per_variant_split_and_airport(monkeypatch, tmp_path, intent_registry):
    run = _set_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    frontend, published = tmp_path / "frontend", tmp_path / "published"
    roots = ["--output-root", str(published), "--frontend-airports-root", str(frontend)]
    assert publisher.main(["--set-records", str(run), "--set-campaign", "set_campaign", *roots]) == 0
    assert len(calls) == 2
    first = calls[0]
    assert first[first.index("--evaluation-report") + 1] == str(
        run / "records" / "round_1_real" / "select" / "KXXX" / "evaluation_report.json")
    assert first[first.index("--dataset-split") + 1] == "select"
    assert first[first.index("--experiment-checkpoint") + 1] == "multi/multi_d306"
    assert first[first.index("--landed-runway-report") + 1] == str(
        run / "landed_runway" / "round_1_real" / "select" / "KXXX" / "evaluation_report.json")
    assert "--landed-runway-report" not in calls[1]
    assert first[first.index("--lost-separation") + 1] == str(
        run / "records" / "round_1_real" / "select" / "KXXX" / publisher.SET_LOST_SEPARATION_FILE)
    assert "--recorded-lost-separation" not in first              # the run was given no recorded losses
    categories = {c["key"]: c for c in json.loads((frontend / "KXXX" / "comparison" / "categories.json").read_text())["categories"]}
    key = "experiment_learning_windows_d306_r1_20261114_round_1_real_select"
    assert set(categories) == {key, key.replace("round_1", "round_start")}
    category = categories[key]
    assert category["label"].startswith(publisher.SPLIT_DISPLAY["select"])
    experiment = category["experiment"]
    # the run's name is the set's name in the Learning view, one to one
    assert (experiment["id"], experiment["runName"], experiment["variantLabel"]) == (
        f"learning/{_SET}/round_1_real", "Current campaign, round 1", "round 1 real")
    assert (experiment["model"], experiment["predictionOutput"], experiment["horizonMode"]) == (
        "campaign-d", "control", "sentence")
    rows = {(row["section"], row["name"]): row["value"] for row in experiment["parameters"]}
    assert rows[("Learning set", "set")] == "Current campaign, round 1" and rows[("Flights", "recorded")] == "2"
    assert rows[("Landed runway", "crossed another runway, graded there (passed)")] == "1 (1)"
    manifest = json.loads((published / "learning" / _SET / "round_1_real" / "KXXX" / "select" / "publication.json")
                          .read_text())
    assert manifest["schemaVersion"] == publisher.SET_PUBLICATION_SCHEMA and manifest["setName"] == "Current campaign, round 1"
    # never overwritten
    assert publisher.main(["--set-records", str(run), "--set-campaign", "set_campaign", *roots]) == 1
    assert len(calls) == 2


def test_set_records_given_recorded_losses_pass_the_losses_on_the_records(monkeypatch, tmp_path, intent_registry):
    run = _set_records(tmp_path, intent_registry, recorded_losses="outputs/cases/recorded_losses.json")
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    roots = ["--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    assert publisher.main(["--set-records", str(run), "--set-campaign", "set_campaign", *roots]) == 0
    first = calls[0]
    assert first[first.index("--recorded-lost-separation") + 1] == str(
        run / "records" / "round_1_real" / "select" / "KXXX" / publisher.SET_RECORDED_LOST_SEPARATION_FILE)


def test_set_records_of_another_count_unregistered_smoke_or_unnamed_split_are_refused(
    monkeypatch, tmp_path, intent_registry, capsys,
):
    run = _set_records(tmp_path, intent_registry)
    calls: list[list[str]] = []
    monkeypatch.setattr(publisher.subprocess, "run", _builder(calls))
    roots = ["--output-root", str(tmp_path / "published"), "--frontend-airports-root", str(tmp_path / "frontend")]
    assert publisher.main(["--set-records", str(run), "--set-campaign", "unregistered", *roots]) == 1
    document = json.loads((run / "records.json").read_text())
    document["rows"][2]["recorded"] = True          # three recorded in records.json, two records
    _write_json(run / "records.json", document)
    assert publisher.main(["--set-records", str(run), "--set-campaign", "set_campaign", *roots]) == 1
    assert calls[-1:] != [] and len(calls) == 1      # only round_start_real went through
    for name, options, message in (("smoke", {"smoke": True}, "a smoke run"),
                                   ("dayval", {"split": "dayval"}, "holds flights of ['dayval']")):
        other = _set_records(tmp_path / name, intent_registry, **options)
        with pytest.raises(SystemExit):
            publisher.main(["--set-records", str(other), "--set-campaign", "set_campaign", *roots])
        assert message in capsys.readouterr().err
    for argv, message in ((["--set-records", str(run)], "needs --set-campaign"),
                          (["--set-campaign", "set_campaign"], "files --set-records"),
                          (["--set-records", str(run), "--set-campaign", "set_campaign", "--rollout-records", str(run)],
                           "are publications of their own")):
        with pytest.raises(SystemExit):
            publisher.main(argv)
        assert message in capsys.readouterr().err
